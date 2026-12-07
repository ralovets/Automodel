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

"""Triton kernels for the dense Inkling2 attention: relative logits over contiguous key ranges.

FlexAttention evaluates this attention through a score function and a block mask: one
gathered relative logit and one scattered gradient per (query, key) pair, including pairs
farther than the relative table reaches. These kernels use what the model guarantees:

* Window and document boundaries give each query one contiguous key range, so the mask is
  one index per query (its first visible key) and one per key (the last query that sees
  it), and the kernels loop over a range of key or query blocks.
* The relative logits are stored reversed, entry ``extent - 1 - distance``, so a tile reads
  contiguous rows; tiles whose keys are all farther than the extent skip them.
* Each (query, distance) entry belongs to exactly one key, so the gradient of the relative
  logits is written with plain stores.

The forward kernel is the usual online softmax over key blocks. The backward runs two
passes that recompute the probabilities: one per key block for the key and value
gradients, one per query block for the query and relative-logit gradients.

Tensors are [batch, sequence, heads, width]. Every token is real: padding is not supported.
"""

import torch
import triton
import triton.language as tl

# Tile shapes measured on B300 at head width 128: rows are queries, columns keys.
_FORWARD_TILE = (128, 128, 1)
_QUERY_TILE = (64, 64, 2)
_KEY_TILE = (64, 128, 2)
_NUM_WARPS = 8


@triton.jit
def _forward_kernel(
    Q,
    K,
    V,
    BIAS,
    START,
    OUT,
    LSE,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_bb,
    stride_bs,
    stride_bh,
    SEQUENCE,
    SCALE: tl.constexpr,
    HEADS: tl.constexpr,
    GROUPS: tl.constexpr,
    HEAD: tl.constexpr,
    EXTENT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PRECISION: tl.constexpr,
):
    block, batch, head = tl.program_id(0), tl.program_id(1).to(tl.int64), tl.program_id(2)
    q0 = block * BLOCK_M
    offs_m = q0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD)
    q = tl.load(Q + batch * stride_qb + head * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :])
    start = tl.load(START + batch * SEQUENCE + offs_m)
    first = tl.load(START + batch * SEQUENCE + q0)
    latest = tl.load(START + batch * SEQUENCE + q0 + BLOCK_M - 1)
    k_base = K + batch * stride_kb + (head // GROUPS) * stride_kh
    v_base = V + batch * stride_kb + (head // GROUPS) * stride_kh
    bias_base = BIAS + batch * stride_bb + head * stride_bh

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD], tl.float32)
    for key_block in range(first // BLOCK_N, (q0 + BLOCK_M + BLOCK_N - 1) // BLOCK_N):
        k0 = key_block * BLOCK_N
        offs_n = k0 + tl.arange(0, BLOCK_N)
        k = tl.load(k_base + offs_n[:, None] * stride_ks + offs_d[None, :])
        v = tl.load(v_base + offs_n[:, None] * stride_ks + offs_d[None, :])
        scores = tl.dot(q, tl.trans(k), input_precision=PRECISION) * SCALE
        nearest = q0 - k0 - (BLOCK_N - 1)
        if nearest < EXTENT:
            entry = (EXTENT - 1) - offs_m[:, None] + offs_n[None, :]
            pointers = bias_base + offs_m[:, None] * stride_bs + entry
            if (nearest >= 0) & (q0 - k0 + BLOCK_M - 1 < EXTENT):
                scores += tl.load(pointers).to(tl.float32)
            else:
                scores += tl.load(pointers, mask=(entry >= 0) & (entry < EXTENT), other=0.0).to(tl.float32)
        if (k0 < latest) | (k0 + BLOCK_N - 1 > q0):
            # Not every query of the tile sees every key of it.
            allowed = (offs_n[None, :] >= start[:, None]) & (offs_n[None, :] <= offs_m[:, None])
            scores = tl.where(allowed, scores, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, 1))
        # A row may have no visible key in this block yet.
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(scores - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=PRECISION)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(
        OUT + batch * stride_qb + head * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :], out.to(q.dtype)
    )
    tl.store(LSE + (batch * SEQUENCE + offs_m) * HEADS + head, m_i + tl.log(l_i))


@triton.jit
def _backward_query_kernel(
    Q,
    K,
    V,
    BIAS,
    START,
    LSE,
    DELTA,
    DOUT,
    DQ,
    DBIAS,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_bb,
    stride_bs,
    stride_bh,
    SEQUENCE,
    SCALE: tl.constexpr,
    HEADS: tl.constexpr,
    GROUPS: tl.constexpr,
    HEAD: tl.constexpr,
    EXTENT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PRECISION: tl.constexpr,
):
    block, batch, head = tl.program_id(0), tl.program_id(1).to(tl.int64), tl.program_id(2)
    q0 = block * BLOCK_M
    offs_m = q0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD)
    q_offsets = batch * stride_qb + head * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :]
    q = tl.load(Q + q_offsets)
    dout = tl.load(DOUT + q_offsets)
    lse = tl.load(LSE + (batch * SEQUENCE + offs_m) * HEADS + head)
    delta = tl.load(DELTA + (batch * SEQUENCE + offs_m) * HEADS + head)
    start = tl.load(START + batch * SEQUENCE + offs_m)
    first = tl.load(START + batch * SEQUENCE + q0)
    k_base = K + batch * stride_kb + (head // GROUPS) * stride_kh
    v_base = V + batch * stride_kb + (head // GROUPS) * stride_kh
    bias_offset = batch * stride_bb + head * stride_bh

    dq = tl.zeros([BLOCK_M, HEAD], tl.float32)
    for key_block in range(first // BLOCK_N, (q0 + BLOCK_M + BLOCK_N - 1) // BLOCK_N):
        k0 = key_block * BLOCK_N
        offs_n = k0 + tl.arange(0, BLOCK_N)
        k = tl.load(k_base + offs_n[:, None] * stride_ks + offs_d[None, :])
        v = tl.load(v_base + offs_n[:, None] * stride_ks + offs_d[None, :])
        scores = tl.dot(q, tl.trans(k), input_precision=PRECISION) * SCALE
        nearest = q0 - k0 - (BLOCK_N - 1)
        entry = (EXTENT - 1) - offs_m[:, None] + offs_n[None, :]
        offsets = bias_offset + offs_m[:, None] * stride_bs + entry
        inside = (nearest >= 0) & (q0 - k0 + BLOCK_M - 1 < EXTENT)
        if nearest < EXTENT:
            if inside:
                scores += tl.load(BIAS + offsets).to(tl.float32)
            else:
                scores += tl.load(BIAS + offsets, mask=(entry >= 0) & (entry < EXTENT), other=0.0).to(tl.float32)
        allowed = (offs_n[None, :] >= start[:, None]) & (offs_n[None, :] <= offs_m[:, None])
        p = tl.where(allowed, tl.exp(scores - lse[:, None]), 0.0)
        dp = tl.dot(dout, tl.trans(v), input_precision=PRECISION)
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(k.dtype), k, input_precision=PRECISION)
        if nearest < EXTENT:
            # One key per (query, distance) entry: plain stores, no accumulation.
            if inside:
                tl.store(DBIAS + offsets, ds.to(k.dtype))
            else:
                tl.store(DBIAS + offsets, ds.to(k.dtype), mask=(entry >= 0) & (entry < EXTENT))
    tl.store(DQ + q_offsets, (dq * SCALE).to(q.dtype))


@triton.jit
def _backward_key_kernel(
    Q,
    K,
    V,
    BIAS,
    START,
    STOP,
    LSE,
    DELTA,
    DOUT,
    DK,
    DV,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_bb,
    stride_bs,
    stride_bh,
    SEQUENCE,
    SCALE: tl.constexpr,
    HEADS: tl.constexpr,
    GROUPS: tl.constexpr,
    HEAD: tl.constexpr,
    EXTENT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PRECISION: tl.constexpr,
):
    block, batch, kv_head = tl.program_id(0), tl.program_id(1).to(tl.int64), tl.program_id(2)
    k0 = block * BLOCK_N
    offs_n = k0 + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD)
    k_offsets = batch * stride_kb + kv_head * stride_kh + offs_n[:, None] * stride_ks + offs_d[None, :]
    k = tl.load(K + k_offsets)
    v = tl.load(V + k_offsets)
    last = tl.load(STOP + batch * SEQUENCE + k0 + BLOCK_N - 1)

    dk = tl.zeros([BLOCK_N, HEAD], tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD], tl.float32)
    for group in tl.static_range(GROUPS):
        head = kv_head * GROUPS + group
        for query_block in range(k0 // BLOCK_M, last // BLOCK_M + 1):
            q0 = query_block * BLOCK_M
            offs_m = q0 + tl.arange(0, BLOCK_M)
            q_offsets = batch * stride_qb + head * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :]
            q = tl.load(Q + q_offsets)
            dout = tl.load(DOUT + q_offsets)
            lse = tl.load(LSE + (batch * SEQUENCE + offs_m) * HEADS + head)
            delta = tl.load(DELTA + (batch * SEQUENCE + offs_m) * HEADS + head)
            start = tl.load(START + batch * SEQUENCE + offs_m)
            scores = tl.dot(k, tl.trans(q), input_precision=PRECISION) * SCALE
            nearest = q0 - k0 - (BLOCK_N - 1)
            if nearest < EXTENT:
                entry = (EXTENT - 1) - offs_m[:, None] + offs_n[None, :]
                pointers = BIAS + batch * stride_bb + head * stride_bh + offs_m[:, None] * stride_bs + entry
                if (nearest >= 0) & (q0 - k0 + BLOCK_M - 1 < EXTENT):
                    scores += tl.trans(tl.load(pointers).to(tl.float32))
                else:
                    scores += tl.trans(
                        tl.load(pointers, mask=(entry >= 0) & (entry < EXTENT), other=0.0).to(tl.float32)
                    )
            allowed = (offs_n[:, None] >= start[None, :]) & (offs_n[:, None] <= offs_m[None, :])
            p = tl.where(allowed, tl.exp(scores - lse[None, :]), 0.0)
            dv += tl.dot(p.to(dout.dtype), dout, input_precision=PRECISION)
            dp = tl.dot(v, tl.trans(dout), input_precision=PRECISION)
            ds = p * (dp - delta[None, :])
            dk += tl.dot(ds.to(q.dtype), q, input_precision=PRECISION)
    tl.store(DK + k_offsets, (dk * SCALE).to(k.dtype))
    tl.store(DV + k_offsets, dv.to(k.dtype))


def _launch(
    q: torch.Tensor, k: torch.Tensor, bias: torch.Tensor, scale: float, tile: tuple[int, int, int]
) -> tuple[tuple, dict]:
    """Return the stride arguments and compile-time constants shared by the three kernels.

    Args:
        q: Queries of shape [batch, sequence, heads, head].
        k: Keys of shape [batch, sequence, kv_heads, head].
        bias: Relative logits of shape [batch, sequence, heads, extent].
        scale: Factor of the query-key dot product.
        tile: Preferred query rows, key columns and pipeline stages of the kernel's tile.

    Returns:
        The positional stride arguments and the keyword constants. The tile shrinks to the
        largest power of two that divides the sequence, and for FP32 input or a GPU before Hopper.
    """
    sequence, heads, head = q.shape[1:]
    fit = min(sequence & -sequence, 128)
    if q.dtype == torch.float32 or torch.cuda.get_device_capability(q.device)[0] < 9:
        # FP32 tiles take twice the shared memory of the BF16 tiles the shapes were chosen for, and GPUs before
        # Hopper cannot hold the BF16 tiles either (an A100 has 163 KiB per block, the forward tile needs 256 KiB).
        fit, tile = min(fit, 64), (*tile[:2], 1)
    strides = (*q.stride()[:3], *k.stride()[:3], *bias.stride()[:3], sequence)
    constants = {
        "SCALE": scale,
        "HEADS": heads,
        "GROUPS": heads // k.shape[2],
        "HEAD": head,
        "EXTENT": bias.shape[-1],
        "BLOCK_M": min(tile[0], fit),
        "BLOCK_N": min(tile[1], fit),
        "PRECISION": "ieee" if q.dtype == torch.float32 else "tf32",
        "num_warps": _NUM_WARPS,
        "num_stages": tile[2],
    }
    return strides, constants


class _RelativeAttention(torch.autograd.Function):
    """Autograd node of ``relative_attention``."""

    @staticmethod
    def forward(ctx, q, k, v, r, table, start, stop, scale, keep_logits):  # noqa: D102
        batch, sequence, heads, _ = q.shape
        bias = r @ table
        out = torch.empty_like(q)
        lse = torch.empty(batch, sequence, heads, dtype=torch.float32, device=q.device)
        strides, constants = _launch(q, k, bias, scale, _FORWARD_TILE)
        grid = (sequence // constants["BLOCK_M"], batch, heads)
        _forward_kernel[grid](q, k, v, bias, start, out, lse, *strides, **constants)
        ctx.save_for_backward(q, k, v, r, table, start, stop, out, lse)
        ctx.scale = scale
        ctx.bias = bias if keep_logits else None
        return out, lse

    @staticmethod
    def backward(ctx, dout, dlse):  # noqa: D102
        q, k, v, r, table, start, stop, out, lse = ctx.saved_tensors
        batch, sequence, heads, _ = q.shape
        bias = r @ table if ctx.bias is None else ctx.bias
        dout = dout.contiguous()
        # d loss / d score = probability * (dout . value - delta); the log-sum-exp adds its gradient times
        # the probability.
        delta = _delta(dout, out) if dlse is None else _delta(dout, out) - dlse
        dq, dk, dv, dbias = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v), torch.zeros_like(bias)
        strides, constants = _launch(q, k, bias, ctx.scale, _KEY_TILE)
        grid = (sequence // constants["BLOCK_N"], batch, k.shape[2])
        _backward_key_kernel[grid](q, k, v, bias, start, stop, lse, delta, dout, dk, dv, *strides, **constants)
        strides, constants = _launch(q, k, bias, ctx.scale, _QUERY_TILE)
        grid = (sequence // constants["BLOCK_M"], batch, heads)
        _backward_query_kernel[grid](q, k, v, bias, start, lse, delta, dout, dq, dbias, *strides, **constants)
        dr = dbias @ table.t()
        dtable = r.reshape(-1, r.shape[-1]).t() @ dbias.reshape(-1, dbias.shape[-1])
        return dq, dk, dv, dr, dtable, None, None, None, None


@torch.compile(dynamic=False)
def _delta(dout: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Return the FP32 per-query dot product of the output and its gradient, [batch, sequence, heads]."""
    return (dout.float() * out.float()).sum(-1)


def relative_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r: torch.Tensor,
    table: torch.Tensor,
    start: torch.Tensor,
    stop: torch.Tensor,
    scale: float,
    *,
    keep_logits: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attend from each query over the keys ``start[query]..query`` with a relative logit per pair.

    Args:
        q: Contiguous queries of shape [batch, sequence, heads, head]; head is a power of two >= 16
            and the sequence a multiple of 16.
        k: Contiguous keys of shape [batch, sequence, kv_heads, head]; kv_heads divides heads.
        v: Contiguous values with k's shape.
        r: Relative features of shape [batch, sequence, heads, d_rel] in q's dtype.
        table: Tensor of shape [d_rel, extent] in q's dtype with the distances reversed: column
            ``extent - 1 - distance`` belongs to the key ``distance`` tokens before the query. The
            relative logit of a pair is the query's features times that column; keys farther than
            the extent get none.
        start: Contiguous int32 tensor of shape [batch, sequence], the first key each query sees;
            nondecreasing along the sequence and at most the query's own index.
        stop: Contiguous int32 tensor of shape [batch, sequence], the last query that sees each key;
            nondecreasing along the sequence.
        scale: Factor of the query-key dot product, applied before the relative logit is added.
        keep_logits: Whether to keep the relative logits [batch, sequence, heads, extent] for the
            backward pass. If not, the backward pass computes them again, which trades one matrix
            product per call for that memory.

    Returns:
        The attended values, of q's shape and dtype, and the FP32 log-sum-exp of the attention
        logits, of shape [batch, sequence, heads]. Scores and the softmax accumulate in FP32.
        Both outputs are differentiable in q, k, v, r and table.
    """
    return _RelativeAttention.apply(q, k, v, r, table, start, stop, scale, keep_logits)
