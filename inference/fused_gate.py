"""Fused residual for dense Versal-16B ACT. Round the gated product to BF16
before adding the skip connection, just like two separate PyTorch operations.
"""

import triton
import triton.language as tl
import torch


@triton.jit
def gated_residual_kernel(x, y, mod, rm, out, W: tl.constexpr, B: tl.constexpr):
    ix = tl.program_id(0) * B + tl.arange(0, B)
    row = tl.load(rm + ix // W)
    val = tl.load(y + ix).to(tl.float32)
    scale = tl.load(mod + 2 * W + ix % W).to(tl.float32)
    res = tl.load(x + ix).to(tl.float32)
    rounded = (val * scale).to(tl.bfloat16).to(tl.float32)
    tl.store(out + ix, res + tl.where(row >= 0, rounded, val))


def residual(x, y, mod):
    # The fast path uses a single time projection for both CFG branches.
    # The launcher is only selected for complete, contiguous BF16 ACT rows.
    out = torch.empty_like(x)
    gated_residual_kernel[(x.numel() // 512,)](
        x, y, mod.values, mod.rowmap, out, x.shape[1], 512, enable_fp_fusion=False
    )
    return out
