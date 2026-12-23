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
    if has_prefix:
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
    x = x + gate_action(self, "action_attn_adaln", z, act, time, am)
    norm = condition_action(self, "action_mlp_adaln",
                            self.post_attention_layernorm_moe_act(x), x, act, time, mm)
    z = self.mlp_moe_act(norm)
    return x + gate_action(self, "action_mlp_adaln", z, act, time, mm), past_key_values
