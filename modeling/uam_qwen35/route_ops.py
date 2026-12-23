"""Gather only validated, disjoint expert rows; inference keeps eager autograd."""
import torch


def route_select(values, indexes, enabled=False):
    # Callers validate a complete disjoint route partition before getting here.
    # Unlike a generic index_select, its backward needs no atomic accumulation.
    if enabled and values.is_cuda and torch.is_grad_enabled():
        from flash_attn.bert_padding import index_first_axis
        return index_first_axis(values, indexes)
    return values.index_select(0, indexes)
