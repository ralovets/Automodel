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

"""Layer primitives of the dense Inkling2 model.

These compute what the Inkling2 reference modules compute, arranged for training
throughput: activations stay in the model dtype with FP32 only inside reductions,
completed depth blocks are normalized once, and the short convolution is a few
shifted multiply-adds.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import ParamSpec, TypeVar

import torch
from torch import nn
from torch.nn import functional as F

from nemo_automodel.components.models.common import BackendConfig, initialize_linear_module

from .config import Inkling2DenseConfig


@dataclass(frozen=True)
class TokenLayout:
    """Token validity and document layout of one forward call, shared by every layer.

    Attributes:
        positions: Integer tensor of shape [batch, sequence]: position within the token's
            document, restarting at zero where a new document begins.
        valid: Tensor of shape [batch, sequence, 1] in the model dtype, one for real
            tokens and zero for padding; None when every token is real.
        lag_valid: Tensor of shape [batch, sequence, lags] in the model dtype; entry
            ``lag - 1`` is one where the token ``lag`` positions back belongs to the same
            document. None when every row is a single unpadded document, where a shift
            past the row start reads zeros.
    """

    positions: torch.Tensor
    valid: torch.Tensor | None
    lag_valid: torch.Tensor | None


@dataclass(frozen=True)
class DepthState:
    """Residual state between layers.

    Attributes:
        blocks: Completed depth blocks, each of shape [batch, sequence, hidden] and already
            RMS-normalized over hidden; empty before the first block completes.
        partial: Current incomplete block of shape [batch, sequence, hidden], not normalized.
    """

    blocks: tuple[torch.Tensor, ...]
    partial: torch.Tensor


_Arguments = ParamSpec("_Arguments")
_Result = TypeVar("_Result")

# Each compiled function below is specialized by shape and by its number of depth blocks. PyTorch runs a function
# uncompiled, without saying so, once it has more variants than this limit (8 by default); a deep model without
# a loop exceeds that in the depth mixing.
torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)


def _fused(function: Callable[_Arguments, _Result]) -> Callable[_Arguments, _Result]:
    """Compile an elementwise chain into one forward and one backward kernel on CUDA.

    The compiled function is shared by every layer, so it compiles once per distinct
    input shape. CPU calls run the plain function.
    """
    compiled = torch.compile(function, dynamic=False)

    def dispatch(*args: _Arguments.args, **kwargs: _Arguments.kwargs) -> _Result:
        first = args[0]
        return (compiled if isinstance(first, torch.Tensor) and first.is_cuda else function)(*args, **kwargs)

    return dispatch


class _Recomputed(torch.autograd.Function):
    """Autograd node of ``recomputed``."""

    @staticmethod
    def forward(ctx, run, *tensors):  # noqa: D102
        ctx.run = run
        ctx.save_for_backward(*tensors)
        return run(*tensors)

    @staticmethod
    def backward(ctx, *grads):  # noqa: D102
        # Parameters are used as they are; the other inputs become leaves of the repeated evaluation.
        inputs = tuple(tensor if tensor.is_leaf else tensor.detach().requires_grad_() for tensor in ctx.saved_tensors)
        with torch.enable_grad():
            outputs = ctx.run(*inputs)
        outputs = (outputs,) if isinstance(outputs, torch.Tensor) else outputs
        used = [(output, grad) for output, grad in zip(outputs, grads) if grad is not None]
        gradients = torch.autograd.grad(
            [output for output, _ in used], inputs, [grad for _, grad in used], allow_unused=True
        )
        return (None, *gradients)


def recomputed(
    run: Callable[..., torch.Tensor | tuple[torch.Tensor, ...]], *tensors: torch.Tensor
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Evaluate ``run(*tensors)`` without keeping its intermediate tensors for the backward pass.

    The backward pass evaluates ``run`` a second time to get the gradients, which trades that
    time for the memory of the intermediates. ``torch.utils.checkpoint`` cannot do this here:
    it repeats the evaluation with compilation disabled, and the uncompiled code saves
    different tensors than the compiled code.

    Args:
        run: Function of the given tensors that returns new tensors, none of them an input.
            Every tensor it differentiates through must be among ``tensors``, parameters included.
        *tensors: Floating-point inputs and parameters of ``run``.

    Returns:
        What ``run`` returns, differentiable in ``tensors`` as if evaluated directly.
    """
    if not torch.is_grad_enabled():
        return run(*tensors)
    return _Recomputed.apply(run, *tensors)


@_fused
def rms_scale(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Divide by the root mean square over the last axis, reduced in FP32.

    Args:
        x: Tensor of shape [..., features], with arbitrary leading dimensions.
        eps: Added to the mean square.

    Returns:
        Tensor of x's shape and dtype.
    """
    mean_square = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32).square() / x.shape[-1]
    return x * torch.rsqrt(mean_square + eps).to(x.dtype)


@_fused
def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Scale x of shape [..., features] to unit root mean square, then by weight of shape [features]."""
    mean_square = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32).square() / x.shape[-1]
    return x * torch.rsqrt(mean_square + eps).to(x.dtype) * weight


@_fused
def l2_clip(x: torch.Tensor, scale: torch.Tensor | None, threshold: float) -> torch.Tensor:
    """Scale each vector, then shrink it to at most ``threshold`` in L2 norm, reduced in FP32.

    Args:
        x: Tensor of shape [batch, sequence, heads, width].
        scale: Tensor of shape [heads, width] applied before clipping, or None.
        threshold: Largest L2 norm over the last axis after clipping.

    Returns:
        Tensor of x's shape and dtype.
    """
    value = x if scale is None else x * scale.to(x.dtype)
    norm = torch.linalg.vector_norm(value, dim=-1, keepdim=True, dtype=torch.float32)
    return value * (threshold / (norm + 1e-6)).clamp(max=1).to(x.dtype)


def mix_depth(
    blocks: tuple[torch.Tensor, ...], partial: torch.Tensor, queries: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Mix depth sources independently at each token, once per query.

    Args:
        blocks: RMS-normalized completed blocks, each of shape [batch, sequence, hidden]; may be empty.
        partial: RMS-normalized current block of shape [batch, sequence, hidden].
        queries: FP32 tensor of shape [queries, hidden].

    Returns:
        One tensor of shape [batch, sequence, hidden] per query, in partial's dtype: the
        softmax-weighted sum of the blocks and the partial block, weighted by each
        source's scaled dot product with the query. The softmax and the weighted sum
        run in FP32.
    """
    if not blocks:
        # A softmax over one source is one.
        return (partial,) * queries.shape[0]
    return _mix_blocks(partial, blocks, queries.to(partial.dtype))


@_fused
def _mix_blocks(
    partial: torch.Tensor, blocks: tuple[torch.Tensor, ...], queries: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Mix the completed blocks and the partial block, one fused weighted sum per query.

    Args:
        partial: RMS-normalized current block of shape [batch, sequence, hidden].
        blocks: RMS-normalized completed blocks, each of shape [batch, sequence, hidden].
        queries: Tensor of shape [queries, hidden] in partial's dtype.

    Returns:
        One tensor of shape [batch, sequence, hidden] per query, in partial's dtype. No
        source is stacked or copied: each output reads every source once.
    """
    scores = torch.stack([source @ queries.t() for source in (*blocks, partial)], dim=2)
    weights = (scores.float() * queries.shape[-1] ** -0.5).softmax(2)
    mixed = []
    for query in range(queries.shape[0]):
        total = partial.float() * weights[:, :, len(blocks), query : query + 1]
        for index, block in enumerate(blocks):
            total = total + block.float() * weights[:, :, index, query : query + 1]
        mixed.append(total.to(partial.dtype))
    return tuple(mixed)


@_fused
def message_gate(
    stream: torch.Tensor,
    message: torch.Tensor,
    down_weight: torch.Tensor,
    gain_weight: torch.Tensor,
    forget_weight: torch.Tensor,
) -> torch.Tensor:
    """Mix a message from the previous loop pass into a layer input with a low-rank gate.

    Computes what ``MessageController.forward`` computes, without FP32 copies of its inputs.

    Args:
        stream: Layer input of shape [batch, sequence, hidden].
        message: Message of shape [batch, sequence, hidden], in stream's dtype.
        down_weight: Tensor of shape [rank, 2 * hidden]: the stream columns, then the message columns.
        gain_weight: Tensor of shape [hidden, rank].
        forget_weight: Tensor of shape [hidden, rank].

    Returns:
        Tensor of shape [batch, sequence, hidden] in stream's dtype:
        (1 - forget) * stream + gain * message. The three projections run in stream's dtype;
        the normalization scales, the tanh and the mix run in FP32.
    """
    dtype, hidden_size = stream.dtype, stream.shape[-1]
    down = down_weight.to(dtype)
    hidden = None
    for value, columns in ((stream, down[:, :hidden_size]), (message, down[:, hidden_size:])):
        # RMS-normalizing an input scales its projection, so the rank-sized projection is scaled instead.
        scale = torch.rsqrt(value.float().square().mean(-1, keepdim=True) + 1e-6)
        projected = F.linear(value, columns).float() * scale
        hidden = projected if hidden is None else hidden + projected
    hidden = hidden.to(dtype)
    gain = torch.tanh(F.linear(hidden, gain_weight.to(dtype)).float())
    forget = torch.tanh(F.linear(hidden, forget_weight.to(dtype)).float())
    return ((1 - forget) * stream.float() + gain * message.float()).to(dtype)


@_fused
def gated_context(attended: torch.Tensor, lse: torch.Tensor, sink: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Apply the sink and the output gate to FlexAttention's output and merge the heads.

    Args:
        attended: Kernel output of shape [batch, heads, sequence, head_dim].
        lse: FP32 log-sum-exp of the attention scores, of shape [batch, heads, sequence].
        sink: Sink logits of shape [batch, sequence, heads].
        gate: Output-gate logits of shape [batch, sequence, heads * head_dim].

    Returns:
        Tensor of shape [batch, sequence, heads * head_dim] in gate's dtype. A softmax over
        the real keys and a zero-valued sink equals softmax(scores) scaled by
        sigmoid(logsumexp(scores) - sink); that factor is applied in FP32.
    """
    factor = torch.sigmoid(lse - sink.float().transpose(1, 2))
    context = (attended.float() * factor.unsqueeze(-1)).transpose(1, 2)
    return context.flatten(2).to(gate.dtype) * torch.sigmoid(gate)


@_fused
def gated_values(attended: torch.Tensor, lse: torch.Tensor, sink: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Apply the sink and the output gate to attended values laid out by token and merge the heads.

    Args:
        attended: Attended values of shape [batch, sequence, heads, head_dim].
        lse: FP32 log-sum-exp of the attention scores, of shape [batch, sequence, heads].
        sink: Sink logits of shape [batch, sequence, heads].
        gate: Output-gate logits of shape [batch, sequence, heads * head_dim].

    Returns:
        What ``gated_context`` returns for the same values laid out by head.
    """
    factor = torch.sigmoid(lse - sink.float())
    return (attended.float() * factor.unsqueeze(-1)).flatten(2).to(gate.dtype) * torch.sigmoid(gate)


class RMSNorm(nn.Module):
    """RMS normalization with a learned scale; the reduction runs in FP32."""

    def __init__(self, features: int, *, eps: float, dtype: torch.dtype) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(features, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize over the last axis.

        Args:
            x: Tensor of shape [..., features], with arbitrary leading dimensions.

        Returns:
            Tensor of x's shape and dtype.
        """
        return _rms_norm(x, self.weight, self.eps)


class L2Clip(nn.Module):
    """Per-head L2 clipping, optionally preceded by learned FP32 per-channel scales."""

    def __init__(self, heads: int, width: int, threshold: float, *, learned_scale: bool) -> None:
        super().__init__()
        self.threshold = threshold
        self.scale = nn.Parameter(torch.ones(heads, width, dtype=torch.float32)) if learned_scale else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Clip head vectors.

        Args:
            x: Tensor of shape [batch, sequence, heads, width].

        Returns:
            Tensor of x's shape and dtype.
        """
        return l2_clip(x, self.scale, self.threshold)


@_fused
def _capped_swiglu(gate_up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
    """Compute ``capped_swiglu``; see there."""
    gate, up = gate_up.chunk(2, dim=-1)
    capped = torch.tanh(gate / gate_softcap) * torch.sigmoid(gate) * torch.tanh(up / up_softcap)
    return capped * (gate_softcap * up_softcap)


class _CappedSwiGLU(torch.autograd.Function):
    """``capped_swiglu`` on CUDA with a single-pass Triton backward."""

    @staticmethod
    def forward(ctx, gate_up, gate_softcap, up_softcap):  # noqa: D102
        ctx.save_for_backward(gate_up)
        ctx.caps = (gate_softcap, up_softcap)
        return _capped_swiglu(gate_up, gate_softcap, up_softcap)

    @staticmethod
    def backward(ctx, grad):  # noqa: D102
        from .swiglu_triton import capped_swiglu_backward

        return capped_swiglu_backward(ctx.saved_tensors[0], grad, *ctx.caps), None, None


def capped_swiglu(gate_up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
    """Apply Inkling2's softcapped SwiGLU to a fused gate/up projection.

    Args:
        gate_up: Tensor of shape [..., 2 * intermediate]: gate rows, then up rows.
        gate_softcap: Positive tanh cap of the gate's linear factor; the sigmoid sees the raw gate.
        up_softcap: Positive tanh cap of the up branch.

    Returns:
        Tensor of shape [..., intermediate], in gate_up's dtype.
    """
    if gate_up.is_cuda and gate_up.requires_grad and gate_up.is_contiguous():
        return _CappedSwiGLU.apply(gate_up, gate_softcap, up_softcap)
    return _capped_swiglu(gate_up, gate_softcap, up_softcap)


def _static_taps(x: torch.Tensor, taps: torch.Tensor, lag_valid: torch.Tensor | None) -> torch.Tensor:
    """Add weighted preceding positions with one tap per channel and lag; arguments as ``_static_taps_fused``.

    On CUDA, input whose positions are evenly spaced in memory takes the Triton kernels.
    """
    if x.is_cuda and x.stride(2) == 1 and x.stride(0) == x.shape[1] * x.stride(1):
        from .sconv_triton import static_taps

        return static_taps(x, taps.contiguous(), lag_valid)
    return _static_taps_fused(x, taps, lag_valid)


@_fused
def _static_taps_fused(x: torch.Tensor, taps: torch.Tensor, lag_valid: torch.Tensor | None) -> torch.Tensor:
    """Add weighted preceding positions with one tap per channel and lag.

    Args:
        x: Tensor of shape [batch, sequence, channels], zero at padding.
        taps: Tensor of shape [channels, width] in conv1d order: oldest lag first, current position last.
        lag_valid: Tensor of shape [batch, sequence, width - 1], or None; see ``TokenLayout``.

    Returns:
        Tensor of shape [batch, sequence, channels]: (x + taps applied to x) scaled by (width + 1) ** -0.5.
    """
    width, sequence = taps.shape[1], x.shape[1]
    history = F.pad(x, (0, 0, width - 1, 0))
    result = x * (1 + taps[:, width - 1])
    for lag in range(1, width):
        shifted = history[:, width - 1 - lag : width - 1 - lag + sequence]
        if lag_valid is not None:
            shifted = shifted * lag_valid[..., lag - 1 : lag]
        result = result + shifted * taps[:, width - 1 - lag]
    return result * (width + 1) ** -0.5


@_fused
def _dynamic_taps(
    x: torch.Tensor, generated: torch.Tensor, static: torch.Tensor, lag_valid: torch.Tensor | None
) -> torch.Tensor:
    """Add weighted preceding positions with static per-channel plus generated per-head taps.

    Args:
        x: Tensor of shape [batch, sequence, channels], zero at padding.
        generated: Tensor of shape [batch, sequence, heads, width], lag-indexed with the current position first.
        static: Tensor of shape [width, heads, channels / heads], lag-indexed.
        lag_valid: Tensor of shape [batch, sequence, width - 1], or None; see ``TokenLayout``.

    Returns:
        Tensor of shape [batch, sequence, channels]: (x + taps applied to x) scaled by (2 * width + 1) ** -0.5.
    """
    batch, sequence, channels = x.shape
    width, heads = static.shape[0], static.shape[1]
    history = F.pad(x, (0, 0, width - 1, 0))
    result = x.view(batch, sequence, heads, -1) * (1 + static[0] + generated[..., 0, None])
    for lag in range(1, width):
        shifted = history[:, width - 1 - lag : width - 1 - lag + sequence]
        if lag_valid is not None:
            shifted = shifted * lag_valid[..., lag - 1 : lag]
        result = result + shifted.view(batch, sequence, heads, -1) * (static[lag] + generated[..., lag, None])
    return result.reshape(batch, sequence, channels) * (2 * width + 1) ** -0.5


class CappedSwiGLU(nn.Module):
    """Dense feed-forward with Inkling2's softcapped SwiGLU activation.

    Both projections come from the configured linear backend, so a Transformer Engine
    low-precision recipe (``backend.te_fp8`` or ``backend.te_nvfp4``) applies to them.
    """

    def __init__(self, config: Inkling2DenseConfig, backend: BackendConfig, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.gate_softcap = config.mlp_gate_softcap
        self.up_softcap = config.mlp_up_softcap
        # One projection yields the gate rows followed by the up rows.
        self.gate_up = initialize_linear_module(
            backend.linear, config.hidden_size, 2 * config.intermediate_size, bias=False, dtype=dtype
        )
        self.down = initialize_linear_module(
            backend.linear, config.intermediate_size, config.hidden_size, bias=False, dtype=dtype
        )

    @torch.no_grad()
    def reset_parameters(self, init_std: float) -> None:
        """Initialize both projections without checkpoint data."""
        nn.init.normal_(self.gate_up.weight, std=init_std)
        nn.init.normal_(self.down.weight, std=init_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the feed-forward.

        Args:
            x: Tensor of shape [batch, sequence, hidden].

        Returns:
            Tensor of shape [batch, sequence, hidden], in x's dtype.
        """
        return self.down(capped_swiglu(self.gate_up(x), self.gate_softcap, self.up_softcap))


class ShortConvolution(nn.Module):
    """Causal width-W depthwise convolution with static or token-generated per-head taps.

    Parameter names and layouts follow the Inkling2 reference module.
    """

    def __init__(
        self,
        channels: int,
        width: int,
        *,
        dtype: torch.dtype,
        dynamic_input_size: int = 0,
        heads: int = 1,
    ) -> None:
        super().__init__()
        if channels % heads:
            raise ValueError("Short convolution heads must divide channels")
        self.channels, self.width, self.heads = channels, width, heads
        if dynamic_input_size:
            self.weight = None
            # Lag-indexed taps, current position first: [width, channels].
            self.static_w = nn.Parameter(torch.zeros(width, channels, dtype=dtype))
            self.weight_proj = nn.Linear(dynamic_input_size, heads * width, bias=False, dtype=dtype)
        else:
            # conv1d order, oldest tap first and current position last: [channels, 1, width].
            self.weight = nn.Parameter(torch.zeros(channels, 1, width, dtype=dtype))
            self.static_w = None
            self.weight_proj = None

    @torch.no_grad()
    def reset_parameters(self, init_std: float) -> None:
        """Initialize every static and dynamic coefficient without checkpoint data."""
        if self.weight is not None:
            nn.init.normal_(self.weight, std=init_std)
        else:
            assert self.static_w is not None and self.weight_proj is not None
            nn.init.normal_(self.static_w, std=init_std)
            nn.init.normal_(self.weight_proj.weight, std=init_std)

    def forward(
        self, x: torch.Tensor, layout: TokenLayout, *, dynamic_input: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Add the weighted current and preceding positions of the same document.

        Args:
            x: Tensor of shape [batch, sequence, channels].
            layout: Token validity and document layout of this forward call.
            dynamic_input: Tensor of shape [batch, sequence, dynamic_input_size] that
                generates the per-head taps; required exactly when the taps are dynamic.

        Returns:
            Tensor of shape [batch, sequence, channels], in x's dtype; padding is zero.
        """
        if (dynamic_input is None) != (self.weight_proj is None):
            raise ValueError("dynamic_input is required exactly for a convolution with dynamic taps")
        if layout.valid is not None:
            x = x * layout.valid
        if self.weight is not None:
            result = _static_taps(x, self.weight[:, 0], layout.lag_valid)
        else:
            assert self.static_w is not None and self.weight_proj is not None and dynamic_input is not None
            generated = self.weight_proj(dynamic_input).view(*x.shape[:2], self.heads, self.width)
            static = self.static_w.view(self.width, self.heads, -1)
            result = _dynamic_taps(x, generated, static, layout.lag_valid)
        return result if layout.valid is None else result * layout.valid
