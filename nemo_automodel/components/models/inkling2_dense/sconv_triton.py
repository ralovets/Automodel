# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Triton kernels for the short convolution with one static tap per channel and lag.

The compiled PyTorch version pads the input into a new tensor and its autograd backward
runs one pass per lag for the input gradient and one reduction per lag for the tap
gradient. Here the forward is one pass that reads the preceding positions in place, and
the backward is one pass that writes the input gradient and per-tile partial sums of the
tap gradient.
"""

import torch
import triton
import triton.language as tl

_ROWS, _CHANNELS = 32, 128


@triton.jit
def _forward_kernel(
    X, TAPS, LAG_VALID, OUT, stride_x, ROWS_TOTAL, SEQUENCE,
    CHANNELS: tl.constexpr, WIDTH: tl.constexpr, HAS_LAG_VALID: tl.constexpr, SCALE: tl.constexpr,
    BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
):  # fmt: skip
    rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    row_ok, col_ok = rows < ROWS_TOTAL, cols < CHANNELS
    position = rows % SEQUENCE
    inside = row_ok[:, None] & col_ok[None, :]
    x = tl.load(X + rows[:, None] * stride_x + cols[None, :], mask=inside, other=0.0).to(tl.float32)
    taps = TAPS + cols * WIDTH
    result = x * (1 + tl.load(taps + (WIDTH - 1), mask=col_ok, other=0.0).to(tl.float32))[None, :]
    for lag in tl.static_range(1, WIDTH):
        earlier = (position >= lag) & row_ok
        shifted = tl.load(
            X + (rows - lag)[:, None] * stride_x + cols[None, :], mask=earlier[:, None] & col_ok[None, :], other=0.0
        ).to(tl.float32)
        if HAS_LAG_VALID:
            valid = tl.load(LAG_VALID + rows * (WIDTH - 1) + (lag - 1), mask=row_ok, other=0.0).to(tl.float32)
            shifted = shifted * valid[:, None]
        result += shifted * tl.load(taps + (WIDTH - 1 - lag), mask=col_ok, other=0.0).to(tl.float32)[None, :]
    tl.store(OUT + rows[:, None] * CHANNELS + cols[None, :], (result * SCALE).to(OUT.dtype.element_ty), mask=inside)


@triton.jit
def _backward_kernel(
    X, DY, TAPS, LAG_VALID, DX, DTAPS, stride_x, ROWS_TOTAL, SEQUENCE,
    CHANNELS: tl.constexpr, WIDTH: tl.constexpr, HAS_LAG_VALID: tl.constexpr, SCALE: tl.constexpr,
    BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
):  # fmt: skip
    tile = tl.program_id(0).to(tl.int64)
    rows = tile * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    row_ok, col_ok = rows < ROWS_TOTAL, cols < CHANNELS
    position = rows % SEQUENCE
    inside = row_ok[:, None] & col_ok[None, :]
    dy = tl.load(DY + rows[:, None] * CHANNELS + cols[None, :], mask=inside, other=0.0).to(tl.float32)
    x = tl.load(X + rows[:, None] * stride_x + cols[None, :], mask=inside, other=0.0).to(tl.float32)
    taps = TAPS + cols * WIDTH
    partial = DTAPS + (tile * CHANNELS + cols) * WIDTH
    dx = dy * (1 + tl.load(taps + (WIDTH - 1), mask=col_ok, other=0.0).to(tl.float32))[None, :]
    tl.store(partial + (WIDTH - 1), tl.sum(dy * x, 0) * SCALE, mask=col_ok)
    for lag in tl.static_range(1, WIDTH):
        # The input gradient at a position collects the output gradients of the following positions.
        later = (position + lag < SEQUENCE) & row_ok
        following = tl.load(
            DY + (rows + lag)[:, None] * CHANNELS + cols[None, :], mask=later[:, None] & col_ok[None, :], other=0.0
        ).to(tl.float32)
        earlier = (position >= lag) & row_ok
        shifted = tl.load(
            X + (rows - lag)[:, None] * stride_x + cols[None, :], mask=earlier[:, None] & col_ok[None, :], other=0.0
        ).to(tl.float32)
        if HAS_LAG_VALID:
            valid_later = tl.load(LAG_VALID + (rows + lag) * (WIDTH - 1) + (lag - 1), mask=later, other=0.0)
            following = following * valid_later.to(tl.float32)[:, None]
            valid = tl.load(LAG_VALID + rows * (WIDTH - 1) + (lag - 1), mask=row_ok, other=0.0).to(tl.float32)
            shifted = shifted * valid[:, None]
        dx += following * tl.load(taps + (WIDTH - 1 - lag), mask=col_ok, other=0.0).to(tl.float32)[None, :]
        tl.store(partial + (WIDTH - 1 - lag), tl.sum(dy * shifted, 0) * SCALE, mask=col_ok)
    tl.store(DX + rows[:, None] * CHANNELS + cols[None, :], (dx * SCALE).to(DX.dtype.element_ty), mask=inside)


def _launch(x: torch.Tensor, taps: torch.Tensor, lag_valid: torch.Tensor | None) -> tuple[tuple[int, int], dict]:
    """Return the launch grid and the constants shared by both kernels.

    Args:
        x: Tensor of shape [batch, sequence, channels].
        taps: Tensor of shape [channels, width].
        lag_valid: Tensor of shape [batch, sequence, width - 1], or None.

    Returns:
        The (row tiles, channel tiles) grid and the keyword constants.
    """
    batch, sequence, channels = x.shape
    width = taps.shape[1]
    grid = (triton.cdiv(batch * sequence, _ROWS), triton.cdiv(channels, _CHANNELS))
    constants = {
        "CHANNELS": channels,
        "WIDTH": width,
        "HAS_LAG_VALID": lag_valid is not None,
        "SCALE": (width + 1) ** -0.5,
        "BLOCK_R": _ROWS,
        "BLOCK_C": _CHANNELS,
    }
    return grid, constants


class _StaticTaps(torch.autograd.Function):
    """Autograd node of ``static_taps``."""

    @staticmethod
    def forward(ctx, x, taps, lag_valid):  # noqa: D102
        batch, sequence, channels = x.shape
        out = torch.empty(batch, sequence, channels, dtype=x.dtype, device=x.device)
        grid, constants = _launch(x, taps, lag_valid)
        # The kernel does not read the validity pointer without a validity tensor.
        validity = x if lag_valid is None else lag_valid
        _forward_kernel[grid](x, taps, validity, out, x.stride(1), batch * sequence, sequence, **constants)
        ctx.save_for_backward(x, taps, lag_valid)
        return out

    @staticmethod
    def backward(ctx, dy):  # noqa: D102
        x, taps, lag_valid = ctx.saved_tensors
        batch, sequence, channels = x.shape
        dy = dy.contiguous()
        dx = torch.empty_like(dy)
        grid, constants = _launch(x, taps, lag_valid)
        partial = torch.empty(grid[0], channels, taps.shape[1], dtype=torch.float32, device=x.device)
        validity = x if lag_valid is None else lag_valid
        _backward_kernel[grid](x, dy, taps, validity, dx, partial, x.stride(1), batch * sequence, sequence, **constants)
        return dx, partial.sum(0).to(taps.dtype), None


def static_taps(x: torch.Tensor, taps: torch.Tensor, lag_valid: torch.Tensor | None) -> torch.Tensor:
    """Add weighted preceding positions with one tap per channel and lag.

    Args:
        x: CUDA tensor of shape [batch, sequence, channels], zero at padding. Rows may be strided:
            the channels of a position are contiguous and positions are evenly spaced.
        taps: Contiguous tensor of shape [channels, width] in conv1d order: oldest lag first,
            current position last.
        lag_valid: Contiguous tensor of shape [batch, sequence, width - 1], or None; see ``TokenLayout``.

    Returns:
        Tensor of shape [batch, sequence, channels] in x's dtype: (x + taps applied to x) scaled by
        (width + 1) ** -0.5, evaluated in FP32. Differentiable in x and taps.
    """
    return _StaticTaps.apply(x, taps, lag_valid)
