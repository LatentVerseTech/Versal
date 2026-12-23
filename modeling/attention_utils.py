"""FlashAttention on CUDA and equivalent small-model CPU validation."""
import torch
import os
from torch.nn import functional as F
from torch.nn.attention.flex_attention import flex_attention

_cuda_flex_attention = torch.compile(flex_attention)


def packed_flex_attention(q, k, v, *, enable_gqa, block_mask):
    plan = getattr(block_mask, 'repeat_attention_plan', None)
    if plan is not None and os.environ.get('UAM_REPEAT_FLASH_ATTENTION', '0') == '1':
        from modeling.repeat_attention import repeat_segment_attention
        output = repeat_segment_attention(q[0].transpose(0, 1), k[0].transpose(0, 1), v[0].transpose(0, 1), plan)
        return output.transpose(0, 1)[None]
    if q.is_cuda:
        return _cuda_flex_attention(q, k, v, enable_gqa=enable_gqa, block_mask=block_mask)
    # PyTorch has no FlexAttention CPU backward. Evaluate its exact token mask
    # with SDPA for small-model validation; CUDA continues to use FlexAttention.
    qi, ki = torch.arange(q.shape[-2]), torch.arange(k.shape[-2])
    zero = qi.new_zeros(())
    mask = block_mask.mask_mod(zero, zero, qi[:, None], ki[None, :])
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)


def cached_varlen_attention(q, k, v, cu_seqlens_q, cu_seqlens_k,
                            max_seqlen_q, max_seqlen_k, causal=False):
    if q.is_cuda:
        from flash_attn import flash_attn_varlen_func
        return flash_attn_varlen_func(q=q, k=k, v=v, cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k, max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k, causal=causal)
    outputs = []
    for qa, qb, ka, kb in zip(cu_seqlens_q[:-1], cu_seqlens_q[1:], cu_seqlens_k[:-1], cu_seqlens_k[1:]):
        query, key, value = q[qa:qb], k[ka:kb], v[ka:kb]
        mask = None
        if causal:
            # FlashAttention causal masks align a decode query to the right.
            mask = torch.arange(kb-ka)[None, :] <= torch.arange(qb-qa)[:, None] + (kb-ka)-(qb-qa)
        out = F.scaled_dot_product_attention(query.transpose(0, 1)[None], key.transpose(0, 1)[None],
            value.transpose(0, 1)[None], attn_mask=mask, enable_gqa=True)
        outputs.append(out[0].transpose(0, 1))
    return torch.cat(outputs)
