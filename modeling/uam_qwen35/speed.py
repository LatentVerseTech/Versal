"""Instance-local kernel switches; preserve masks, positions and training loss."""
import os
import torch
from torch.nn import functional as F
from .packed_gated_attention_mot import Qwen3_5Attention, PackedGatedAttentionMoT, repeat_kv
from .vision_qwen35_mot import Qwen3_5VisionAttention, apply_rotary_pos_emb_vision
from .packed_gated_deltanet_mot import PackedGatedDeltaNetMoT, Qwen3_5RMSNormGated
from .packed_gated_attention_mot import Qwen3_5RMSNorm


def packed_sdpa(module, query, key, value, mask):
    q = query.transpose(0, 1).unsqueeze(0)
    k = repeat_kv(key.transpose(0, 1).unsqueeze(0), module.num_key_value_groups)
    v = repeat_kv(value.transpose(0, 1).unsqueeze(0), module.num_key_value_groups)
    mask = mask if mask.dtype == torch.bool else mask.to(q.dtype)
    output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None, None],
        dropout_p=module.attention_dropout if module.training else 0.,
        is_causal=False, scale=module.scaling)
    return output.squeeze(0).transpose(0, 1)


def vision_flash(module, hidden, cu_seqlens, positions, max_length=None):
    from flash_attn import flash_attn_varlen_func
    n = hidden.shape[0]
    q, k, v = module.qkv(hidden).reshape(n, 3, module.num_heads, module.head_dim).permute(1, 0, 2, 3).unbind(0)
    q, k = apply_rotary_pos_emb_vision(q, k, *positions)
    cu = cu_seqlens.int()
    if max_length is None:
        max_length = int((cu[1:] - cu[:-1]).max())
    output = flash_attn_varlen_func(q, k, v, cu, cu, max_length, max_length,
        dropout_p=module.attention_dropout if module.training else 0.,
        softmax_scale=module.scaling, causal=False)
    return module.proj(output.reshape(n, module.dim))


def configure_speed(model, enabled=None):
    train_kernels = os.environ.get('UAM_QWEN35_TRAIN_KERNELS', 'none')
    train_gdn = os.environ.get('UAM_QWEN35_TRAIN_GDN', 'none')
    train_norm = os.environ.get('UAM_QWEN35_TRAIN_FUSED_NORM', '0')
    train_routes = os.environ.get('UAM_QWEN35_TRAIN_ROUTING', '0')
    if train_routes not in ('0', '1'):
        raise ValueError('UAM_QWEN35_TRAIN_ROUTING must be 0 or 1')
    if train_norm not in ('0', '1'):
        raise ValueError('UAM_QWEN35_TRAIN_FUSED_NORM must be 0 or 1')
    if train_gdn not in ('none', 'varlen'):
        raise ValueError('UAM_QWEN35_TRAIN_GDN must be none or varlen')
    if train_kernels not in ('none', 'attention', 'batched'):
        raise ValueError('UAM_QWEN35_TRAIN_KERNELS must be none, attention or batched')
    model._training_attention_backend = train_kernels
    if enabled is None:
        value = os.environ.get("UAM_QWEN35_SPEED", "inference")
        if value not in ("none", "inference", "kernels"):
            raise ValueError("UAM_QWEN35_SPEED must be none, inference or kernels")
        enabled = value
    if isinstance(enabled, bool):
        enabled = "inference" if enabled else "none"
    kernels = enabled == "kernels"
    enabled = enabled != "none"
    for module in model.modules():
        module.train_unique_routes = train_routes == '1'
        if isinstance(module, (Qwen3_5RMSNorm, Qwen3_5RMSNormGated)):
            module.train_fused_norm = train_norm == '1'
        if isinstance(module, (Qwen3_5Attention, PackedGatedAttentionMoT)):
            module.train_fast_attention = train_kernels != 'none'
            module.use_sdpa = kernels
            module.reuse_routes = enabled
        elif isinstance(module, PackedGatedDeltaNetMoT):
            module.train_varlen_gdn = train_gdn == 'varlen'
            module.skip_unused_states = enabled
            module.reuse_routes = enabled
        elif isinstance(module, Qwen3_5VisionAttention):
            module.train_fast_attention = train_kernels != 'none'
            module.use_flash = kernels
    model._inference_speed_enabled = bool(enabled)
    model.language_model._inference_speed_enabled = bool(enabled)
