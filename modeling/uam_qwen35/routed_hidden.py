"""Split/merge a validated disjoint partition with one backward destination.

Adapted from the camera-relative Qwen3.5 implementation. ACT keeps its own
width between mixers; the attention/GDN physical token order is unchanged.
"""
import os
import torch
def scatter_partition(output, values, indexes):
    from .partition_scatter import scatter_partition as write
    return write(output, values, indexes)



class _Split(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, widths, *indexes):
        ctx.save_for_backward(*indexes)
        ctx.shape, ctx.widths = packed.shape, widths
        ctx.set_materialize_grads(False)
        return tuple(packed[:, :width].index_select(0, idx)
                     for width, idx in zip(widths, indexes))

    @staticmethod
    def backward(ctx, *grads):
        nonempty = next((g for g in grads if g is not None), None)
        if nonempty is None:
            return (None, None, *(None for _ in grads))
        fast = nonempty.is_cuda and os.environ.get("UAM_QWEN35_FUSED_PARTITION", "0") == "1"
        result = nonempty.new_empty(ctx.shape) if fast else nonempty.new_zeros(ctx.shape)
        for grad, idx, width in zip(grads, ctx.saved_tensors, ctx.widths):
            if fast:
                scatter_partition(result, grad, idx)
            elif grad is not None:
                result[:, :width].index_copy_(0, idx, grad)
        return (result, None, *(None for _ in grads))


class _Merge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, shape, indexes, *values):
        ctx.save_for_backward(*indexes)
        ctx.widths = tuple(value.shape[-1] for value in values)
        fast = values[0].is_cuda and os.environ.get("UAM_QWEN35_FUSED_PARTITION", "0") == "1"
        result = values[0].new_empty(shape) if fast else values[0].new_zeros(shape)
        for value, idx in zip(values, indexes):
            if fast:
                scatter_partition(result, value, idx)
            else:
                result[:, :value.shape[-1]].index_copy_(0, idx, value)
        return result

    @staticmethod
    def backward(ctx, grad):
        return (None, None, *(grad[:, :width].index_select(0, idx)
                              for idx, width in zip(ctx.saved_tensors, ctx.widths)))


def split_routes(packed, indexes, widths):
    return _Split.apply(packed, tuple(widths), *indexes)


def merge_routes(values, indexes, width):
    return _Merge.apply((sum(value.shape[0] for value in values), width), tuple(indexes), *values)


def split_partition(packed, indexes):
    """Gather a complete partition, sharing the backward destination."""
    shape = packed.shape[1:]
    flat = packed.flatten(1)
    values = split_routes(flat, indexes, [flat.shape[1]] * len(indexes))
    return tuple(value.reshape(value.shape[0], *shape) for value in values)


def merge_partition(values, indexes):
    """Restore a complete partition without chained index-copy gradients."""
    shape = values[0].shape[1:]
    width = 1
    for dim in shape:
        width *= dim
    output = merge_routes([value.reshape(value.shape[0], width) for value in values], indexes, width)
    return output.reshape(output.shape[0], *shape)
