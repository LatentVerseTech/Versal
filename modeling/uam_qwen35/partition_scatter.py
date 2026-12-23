"""Write a complete disjoint route partition, including zero padded columns.

Each destination row belongs to exactly one route. This permits allocation
without a separate full-tensor zero fill. Missing gradients still write zeros.
"""
import triton
import triton.language as tl


@triton.jit
def _scatter(out, value, indexes, rows, width: tl.constexpr, source_width: tl.constexpr,
             stride0: tl.constexpr, stride1: tl.constexpr, index_stride: tl.constexpr, missing: tl.constexpr,
             block: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    row, col = offset // width, offset % width
    valid = row < rows
    target = tl.load(indexes + row * index_stride, valid, 0)
    if missing:
        x = tl.full((block,), 0, tl.float32)
    else:
        x = tl.load(value + row * stride0 + col * stride1,
                    valid & (col < source_width), 0)
    tl.store(out + target * width + col, x, valid)


def scatter_partition(output, values, indexes):
    if not indexes.numel():
        return
    missing = values is None
    _scatter[(triton.cdiv(indexes.numel() * output.shape[1], 1024),)](
        output, output if missing else values, indexes, indexes.numel(), output.shape[1],
        0 if missing else values.shape[1], 0 if missing else values.stride(0),
        0 if missing else values.stride(1), indexes.stride(0), missing, 1024)
