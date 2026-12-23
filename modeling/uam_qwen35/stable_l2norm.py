"""FLA-compatible Q/K normalization without token-count autotuning.

Keep FLA's saved BF16 output and FP32 reciprocal norm in backward. The
128-wide Qwen3.5 heads use a fixed row tile; varying repeat pack sizes no
longer create new NB autotune keys. No installed FLA functions are patched.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['rows'])
def _forward_kernel(x, y, inv, rows, width: tl.constexpr,
                    eps: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = tl.arange(0, BLOCK_COLS)
    valid = (row[:, None] < rows) & (col[None, :] < width)
    offsets = row[:, None] * width + col[None, :]
    values = tl.load(x + offsets, valid, other=0).to(tl.float32)
    reciprocal = 1.0 / tl.sqrt(tl.sum(values * values, 1) + eps)
    normalized = values * reciprocal[:, None]
    tl.store(y + offsets, normalized, valid)
    tl.store(inv + row, reciprocal, row < rows)


@triton.jit(do_not_specialize=['rows'])
def _backward_kernel(y, inv, dy, dx, rows, width: tl.constexpr,
                     BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = tl.arange(0, BLOCK_COLS)
    valid = (row[:, None] < rows) & (col[None, :] < width)
    offsets = row[:, None] * width + col[None, :]
    values = tl.load(y + offsets, valid, other=0).to(tl.float32)
    reciprocal = tl.load(inv + row, row < rows, other=0).to(tl.float32)
    grad = tl.load(dy + offsets, valid, other=0).to(tl.float32)
    result = grad * reciprocal[:, None] - tl.sum(grad * values, 1)[:, None] * values * reciprocal[:, None]
    tl.store(dx + offsets, result, valid)


class _StableL2Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, eps):
        flat = x.contiguous().view(-1, x.shape[-1])
        output = torch.empty_like(flat)
        inv = torch.empty(flat.shape[0], dtype=torch.float32, device=x.device)
        if flat.shape[0]:
            _forward_kernel[(triton.cdiv(flat.shape[0], 16),)](
                flat, output, inv, flat.shape[0], flat.shape[1], eps,
                BLOCK_ROWS=16, BLOCK_COLS=triton.next_power_of_2(flat.shape[1]), num_warps=4)
        ctx.save_for_backward(output, inv)
        ctx.shape = x.shape
        return output.view(x.shape)

    @staticmethod
    def backward(ctx, grad):
        output, inv = ctx.saved_tensors
        grad = grad.contiguous().view_as(output)
        result = torch.empty_like(output)
        if output.shape[0]:
            _backward_kernel[(triton.cdiv(output.shape[0], 16),)](
                output, inv, grad, result, output.shape[0], output.shape[1],
                BLOCK_ROWS=16, BLOCK_COLS=triton.next_power_of_2(output.shape[1]), num_warps=4)
        return result.view(ctx.shape), None


def stable_l2norm(x, eps=1e-6):
    if not x.is_cuda or x.shape[-1] > 512:
        raise ValueError('stable_l2norm requires CUDA heads of width <= 512')
    return _StableL2Norm.apply(x, eps)
