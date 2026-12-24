"""Combined all-ACT inference for UAM, with the original decoder as fallback.

Action and numerical-condition rows use the same attention projections and FFN.
Only action rows receive time AdaLN/gates. The graph builder certifies the full
partition before enabling this path; prefix caches remain read-only. Routed MoE
retains the original combined action/condition ordering and capacity behavior.
"""
import os
import types
import torch
from modeling.action_expert import action_modulation, condition_action, gate_action
from modeling.bagelvla.qwen2_navit import (
    Qwen2MoTDecoderLayer, apply_rotary_pos_emb, flash_attn_varlen_func,
)


def configure(model, enabled):
    enabled = bool(enabled and os.environ.get("UAM_ROBOT_DENSE_ACT", "1") == "1")
    for layer in model.modules():
        if not isinstance(layer, Qwen2MoTDecoderLayer):
            continue
        if not hasattr(layer, "_robot_original_inference"):
            layer._robot_original_inference = layer.forward_inference
            layer.forward_inference = types.MethodType(forward, layer)
        layer._robot_dense_enabled = enabled
    return enabled


def _residual(layer, name, x, update, act, time, modulation):
    from modeling.action_expert import CompactActionModulation

    if (isinstance(modulation, CompactActionModulation)
            and modulation.rowmap is not None
            and x.shape == update.shape and x.ndim == 2 and x.shape[-1] == 3584
            and x.dtype == update.dtype == torch.bfloat16
            and modulation.values.shape == (1, 3 * x.shape[1])
            and modulation.values.dtype == torch.bfloat16
            and modulation.rowmap.shape == (x.shape[0],)
            and all(t.device == x.device and t.is_contiguous()
                    for t in (x, update, modulation.values, modulation.rowmap))):
        # 3584 is a multiple of the Triton tile size, including partial layouts.
        from .fused_gate import residual
        return residual(x, update, modulation)
    return x + gate_action(layer, name, update, act, time, modulation)


def forward(self, packed_query_sequence, query_lens,
            packed_query_position_embeddings, packed_query_indexes,
            past_key_values=None, key_values_lens=None, packed_key_value_indexes=None,
            update_past_key_values=True, is_causal=True, mode="und",
            packed_vae_token_indexes=None, packed_text_indexes=None,
            packed_act_token_indexes=None, packed_proprio_token_indexes=None,
            action_time_embedding=None):
    if (self.training or not self._robot_dense_enabled or mode != "act"
            or not packed_query_sequence.is_cuda or update_past_key_values
            or not getattr(query_lens, "_uam_full_act_partition", False)
            or not hasattr(query_lens, "_uam_attention_layout")):
        return self._robot_original_inference(
            packed_query_sequence, query_lens, packed_query_position_embeddings,
            packed_query_indexes, past_key_values, key_values_lens,
            packed_key_value_indexes, update_past_key_values, is_causal, mode,
            packed_vae_token_indexes, packed_text_indexes, packed_act_token_indexes,
            packed_proprio_token_indexes, action_time_embedding)
    x, act, time = packed_query_sequence, packed_act_token_indexes, action_time_embedding
    am = action_modulation(self, "action_attn_adaln", time)
    mm = action_modulation(self, "action_mlp_adaln", time)
    norm = condition_action(self, "action_attn_adaln", self.input_layernorm_moe_act(x),
                            x, act, time, am).to(torch.bfloat16)
    a = self.self_attn
    # The original ACT path casts Q/K to FP32 before its learned RMSNorm and RoPE.
    q = a.q_norm_moe_act(a.q_proj_moe_act(norm).view(-1, a.num_heads, a.head_dim).float())
    k = a.k_norm_moe_act(a.k_proj_moe_act(norm).view(-1, a.num_key_value_heads, a.head_dim).float())
    v = a.v_proj_moe_act(norm).view(-1, a.num_key_value_heads, a.head_dim)
    q, k = apply_rotary_pos_emb(q, k, *packed_query_position_embeddings, unsqueeze_dim=1)
    q, k = q.to(norm.dtype), k.to(norm.dtype)
    has_prefix = past_key_values is not None and past_key_values.key_cache[a.layer_idx] is not None
    length, max_q, max_k, cu_q, cu_k = query_lens._uam_attention_layout[has_prefix]
    workspace = getattr(query_lens, "_uam_action_kv", None)
    if has_prefix and workspace is not None:
        # The graph has populated prefix slots once for this request. Only
        # the current Euler step's queries change. Never write to the prefix.
        keys, values = workspace[a.layer_idx]
        keys[packed_query_indexes], values[packed_query_indexes] = k, v
    elif has_prefix:
        pk, pv = past_key_values.key_cache[a.layer_idx], past_key_values.value_cache[a.layer_idx]
        keys = pk.new_zeros((length, a.num_key_value_heads, a.head_dim))
        values = pv.new_zeros(keys.shape)
        keys[packed_query_indexes], keys[packed_key_value_indexes] = k, pk
        values[packed_query_indexes], values[packed_key_value_indexes] = v, pv
    else:
        keys, values = k, v
    z = flash_attn_varlen_func(
        q, k=keys, v=values, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
        max_seqlen_q=max_q, max_seqlen_k=max_k, causal=is_causal,
    ).reshape(-1, a.hidden_size)
    z = a.o_proj_moe_act(z)
    x = _residual(self, "action_attn_adaln", x, z, act, time, am)
    norm = condition_action(self, "action_mlp_adaln",
                            self.post_attention_layernorm_moe_act(x), x, act, time, mm)
    z = self.mlp_moe_act(norm)
    return _residual(self, "action_mlp_adaln", x, z, act, time, mm), past_key_values
