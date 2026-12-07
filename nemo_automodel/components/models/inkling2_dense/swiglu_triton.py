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

"""Triton backward of Inkling2's softcapped SwiGLU.

Autograd's backward of the compiled activation ends in a concatenation of the gate and the
up gradients, which the compiler lowers to one kernel that evaluates both branches for every
output element. This kernel reads each (gate, up, gradient) triple once and writes both
gradients.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_BLOCK = 1024


@triton.jit
def _backward_kernel(
    GATE_UP, GRAD, OUT, COUNT, WIDTH: tl.constexpr, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr, BLOCK: tl.constexpr
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = index < COUNT
    gate_at = index + (index // WIDTH) * WIDTH
    gate = tl.load(GATE_UP + gate_at, mask=valid, other=0.0).to(tl.float32)
    up = tl.load(GATE_UP + gate_at + WIDTH, mask=valid, other=0.0).to(tl.float32)
    grad = tl.load(GRAD + index, mask=valid, other=0.0).to(tl.float32) * (GATE_CAP * UP_CAP)
    capped_gate = libdevice.tanh(gate / GATE_CAP)
    capped_up = libdevice.tanh(up / UP_CAP)
    opened = tl.sigmoid(gate)
    d_gate = grad * capped_up * opened * ((1 - capped_gate * capped_gate) / GATE_CAP + capped_gate * (1 - opened))
    d_up = grad * capped_gate * opened * (1 - capped_up * capped_up) / UP_CAP
    tl.store(OUT + gate_at, d_gate.to(OUT.dtype.element_ty), mask=valid)
    tl.store(OUT + gate_at + WIDTH, d_up.to(OUT.dtype.element_ty), mask=valid)


def capped_swiglu_backward(
    gate_up: torch.Tensor, grad: torch.Tensor, gate_softcap: float, up_softcap: float
) -> torch.Tensor:
    """Return the gradient of ``capped_swiglu`` with respect to its fused gate/up input.

    Args:
        gate_up: Contiguous CUDA tensor of shape [..., 2 * intermediate]: gate rows, then up rows.
        grad: Gradient of the activation's output, of shape [..., intermediate].
        gate_softcap: Positive tanh cap of the gate's linear factor.
        up_softcap: Positive tanh cap of the up branch.

    Returns:
        Tensor of gate_up's shape and dtype. The derivative is evaluated in FP32.
    """
    grad = grad.contiguous()
    out = torch.empty_like(gate_up)
    count = grad.numel()
    _backward_kernel[(triton.cdiv(count, _BLOCK),)](
        gate_up, grad, out, count, WIDTH=grad.shape[-1], GATE_CAP=gate_softcap, UP_CAP=up_softcap, BLOCK=_BLOCK
    )
    return out
