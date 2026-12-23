# Copyright 2026
# SPDX-License-Identifier: Apache-2.0

"""Packed Qwen3.5 gated full-attention Mixture-of-Transformers."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple, Union

from modeling.action_expert import expert_config, pack_width
import os
import torch
from .route_ops import route_select
import torch.nn.functional as F
from torch import nn

from .hybrid_cache import AttentionKVState, Qwen35HybridCache


class Qwen3_5RMSNorm(nn.Module):
    """Vendored from the official Qwen3.5 text implementation."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        if self.training and x.is_cuda and getattr(self, 'train_fused_norm', False):
            from .training_kernels import compiled_rms_norm
            return compiled_rms_norm(x, self.weight, self.eps)
        output = self._norm(x.float())
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


Qwen35RMSNorm = Qwen3_5RMSNorm


def _rotate_half(value: torch.Tensor) -> torch.Tensor:
    first, second = value.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rotary_pos_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Official Qwen3.5 partial rotary embedding for batched attention."""

    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos.shape[-1]
    query_rot, query_pass = query[..., :rotary_dim], query[..., rotary_dim:]
    key_rot, key_pass = key[..., :rotary_dim], key[..., rotary_dim:]
    query_embed = query_rot * cos + _rotate_half(query_rot) * sin
    key_embed = key_rot * cos + _rotate_half(key_rot) * sin
    return (
        torch.cat((query_embed, query_pass), dim=-1),
        torch.cat((key_embed, key_pass), dim=-1),
    )


def repeat_kv(hidden_states: torch.Tensor, repeats: int) -> torch.Tensor:
    batch, num_key_value_heads, seq_len, head_dim = hidden_states.shape
    if repeats == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, repeats, seq_len, head_dim
    )
    return hidden_states.reshape(
        batch, num_key_value_heads * repeats, seq_len, head_dim
    )


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    """Byte-for-byte math of the official Qwen3.5 eager attention path."""

    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    if getattr(module, "use_sdpa", False) and not module.training:
        output = F.scaled_dot_product_attention(query, key_states, value_states,
            attn_mask=attention_mask.to(query.dtype) if attention_mask is not None else None,
            dropout_p=dropout, is_causal=False, scale=scaling)
        return output.transpose(1, 2).contiguous(), None
    attention_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attention_weights = attention_weights + attention_mask
    attention_weights = F.softmax(
        attention_weights, dim=-1, dtype=torch.float32
    ).to(query.dtype)
    attention_weights = F.dropout(
        attention_weights, p=dropout, training=module.training
    )
    attention_output = torch.matmul(attention_weights, value_states)
    return attention_output.transpose(1, 2).contiguous(), attention_weights


def apply_partial_rotary_pos_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply Qwen3.5 partial RoPE to packed [T,heads,dim] tensors."""

    rotary_dim = cos.shape[-1]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    query_rot, query_pass = query[..., :rotary_dim], query[..., rotary_dim:]
    key_rot, key_pass = key[..., :rotary_dim], key[..., rotary_dim:]
    query = torch.cat(
        (query_rot * cos + _rotate_half(query_rot) * sin, query_pass), dim=-1
    )
    key = torch.cat(
        (key_rot * cos + _rotate_half(key_rot) * sin, key_pass), dim=-1
    )
    return query, key


class Qwen3_5Attention(nn.Module):
    """Unmodified Qwen3.5 gated attention parameterization and forward math."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        self.num_key_value_groups = (
            config.num_attention_heads // config.num_key_value_heads
        )
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_attention_heads * config.head_dim * 2,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * config.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * config.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.q_norm = Qwen3_5RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(config.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Qwen35HybridCache] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(
                *input_shape, -1, self.head_dim * 2
            ),
            2,
            dim=-1,
        )
        gate = gate.reshape(*input_shape, -1)
        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(
            self.k_proj(hidden_states).view(hidden_shape)
        ).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, *position_embeddings
        )

        if past_key_values is not None:
            cached = past_key_values.get_attention_state(self.layer_idx)
            if cached.key is not None:
                key_states = torch.cat((cached.key, key_states), dim=2)
                value_states = torch.cat((cached.value, value_states), dim=2)
            past_key_values.set_attention_state(
                self.layer_idx,
                AttentionKVState(key=key_states, value=value_states),
            )

        attention_output, attention_weights = eager_attention_forward(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attention_output = attention_output.reshape(*input_shape, -1).contiguous()
        attention_output = attention_output * torch.sigmoid(gate)
        return self.o_proj(attention_output), attention_weights


class Qwen35GatedAttentionExpert(Qwen3_5Attention):
    """Official attention plus the two projection hooks needed by packed MoT."""

    def __init__(self, config, layer_idx: int):
        super().__init__(config, layer_idx)
        self.reset_parameters(config.initializer_range)

    @torch.no_grad()
    def reset_parameters(self, initializer_range: float) -> None:
        for module in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            nn.init.normal_(module.weight, mean=0.0, std=initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        nn.init.zeros_(self.q_norm.weight)
        nn.init.zeros_(self.k_norm.weight)

    def project(
        self, hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if hidden_states.shape[-1] != self.hidden_size:
            hidden_states = hidden_states[..., :self.hidden_size]
        token_count = hidden_states.shape[0]
        query, gate = torch.chunk(
            self.q_proj(hidden_states).view(
                token_count, self.num_heads, self.head_dim * 2
            ),
            2,
            dim=-1,
        )
        query = self.q_norm(query)
        key = self.k_norm(
            self.k_proj(hidden_states).view(
                token_count, self.num_key_value_heads, self.head_dim
            )
        )
        value = self.v_proj(hidden_states).view(
            token_count, self.num_key_value_heads, self.head_dim
        )
        return query, key, value, gate.reshape(token_count, -1)

    def output(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return self.o_proj(hidden_states * torch.sigmoid(gate))


AttentionMasks = Optional[Union[torch.Tensor, Sequence[torch.Tensor]]]


def _normalize_indexes(
    indexes: Optional[torch.Tensor], reference: torch.Tensor
) -> torch.Tensor:
    if indexes is None:
        return torch.empty(0, dtype=torch.long, device=reference.device)
    return indexes.to(device=reference.device, dtype=torch.long).flatten()


def _repeat_kv(value: torch.Tensor, repeats: int) -> torch.Tensor:
    if repeats == 1:
        return value
    return value.repeat_interleave(repeats, dim=0)


class PackedGatedAttentionMoT(nn.Module):
    """Joint attention with modality-specific Q/K/V/gate/O projections."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.modalities = tuple(config.modalities)
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.experts = nn.ModuleDict(
            {
                mode: Qwen35GatedAttentionExpert(expert_config(config, mode), layer_idx)
                for mode in self.modalities
            }
        )

    @torch.no_grad()
    def copy_und_to_branches(self) -> None:
        source = self.experts["und"].state_dict()
        self.experts["act"].load_state_dict(source)

    def _route_indexes(
        self,
        packed_sequence: torch.Tensor,
        packed_und_token_indexes: torch.Tensor,
        packed_gen_token_indexes: Optional[torch.Tensor],
        packed_act_token_indexes: Optional[torch.Tensor],
        packed_act_condition_indexes: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        routes = {
            "und": _normalize_indexes(packed_und_token_indexes, packed_sequence),
            "gen": _normalize_indexes(packed_gen_token_indexes, packed_sequence),
            "act": _normalize_indexes(packed_act_token_indexes, packed_sequence),
        }
        conditions = _normalize_indexes(
            packed_act_condition_indexes, packed_sequence
        )
        if conditions.numel():
            routes["act"] = torch.cat((routes["act"], conditions)).sort().values

        counts = torch.zeros(
            packed_sequence.shape[0], dtype=torch.int32, device=packed_sequence.device
        )
        for indexes in routes.values():
            if indexes.numel() and (
                indexes.min().item() < 0
                or indexes.max().item() >= packed_sequence.shape[0]
            ):
                raise IndexError("MoT route index is outside the packed sequence")
            counts.index_add_(0, indexes, torch.ones_like(indexes, dtype=counts.dtype))
        if not torch.all(counts == 1):
            raise ValueError("every packed token must belong to exactly one MoT expert")
        return routes

    def _project(
        self,
        packed_sequence: torch.Tensor,
        routes: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # MOT_CHANGE_2: Q/K/V/output-gate are expert-specific; the resulting
        # projections still participate in one joint causal attention graph.
        total_tokens = packed_sequence.shape[0]
        if not self.training and getattr(self, "reuse_routes", False):
            for mode, indexes in routes.items():
                if indexes.numel() == total_tokens:
                    return self.experts[mode].project(packed_sequence)
        if self.training and os.environ.get("UAM_QWEN35_ROUTED_PROJECTIONS", "1") == "1":
            from .routed_hidden import split_routes, merge_partition
            active = [(mode, idx) for mode, idx in routes.items() if idx.numel()]
            indexes = tuple(idx for _, idx in active)
            inputs = split_routes(packed_sequence, indexes, [self.experts[mode].hidden_size for mode, _ in active])
            projected = [self.experts[mode].project(value) for (mode, _), value in zip(active, inputs)]
            return tuple(merge_partition([value[i] for value in projected], indexes) for i in range(4))
        query = packed_sequence.new_zeros(
            total_tokens, self.num_heads, self.head_dim
        )
        key = packed_sequence.new_zeros(
            total_tokens, self.num_key_value_heads, self.head_dim
        )
        value = torch.zeros_like(key)
        gate = packed_sequence.new_zeros(total_tokens, self.num_heads * self.head_dim)
        for mode, indexes in routes.items():
            if not indexes.numel():
                continue
            q_mode, k_mode, v_mode, gate_mode = self.experts[mode].project(
                route_select(packed_sequence, indexes, self.training and getattr(self, 'train_unique_routes', False))
            )
            query.index_copy_(0, indexes, q_mode)
            key.index_copy_(0, indexes, k_mode)
            value.index_copy_(0, indexes, v_mode)
            gate.index_copy_(0, indexes, gate_mode)
        return query, key, value, gate

    def _mask_for_sample(
        self,
        attention_mask: AttentionMasks,
        sample_idx: int,
        query_len: int,
        key_len: int,
        prefix_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        if attention_mask is None:
            current_len = key_len - prefix_len
            current_allowed = torch.ones(
                query_len, current_len, dtype=torch.bool, device=device
            ).tril(diagonal=current_len - query_len)
            if prefix_len:
                prefix_allowed = torch.ones(
                    query_len, prefix_len, dtype=torch.bool, device=device
                )
                return torch.cat((prefix_allowed, current_allowed), dim=-1)
            return current_allowed

        if isinstance(attention_mask, torch.Tensor):
            mask = attention_mask
            if mask.ndim >= 3 and mask.shape[0] > 1:
                mask = mask[sample_idx]
        else:
            mask = attention_mask[sample_idx]
        while mask.ndim > 2 and mask.shape[0] == 1:
            mask = mask.squeeze(0)
        if mask.ndim != 2:
            raise ValueError("each packed attention mask must be two-dimensional")
        if mask.shape == (query_len, key_len):
            return mask.to(device)
        if prefix_len and mask.shape == (query_len, key_len - prefix_len):
            if mask.dtype == torch.bool:
                prefix = torch.ones(query_len, prefix_len, dtype=torch.bool, device=device)
            else:
                prefix = torch.zeros(query_len, prefix_len, dtype=mask.dtype, device=device)
            return torch.cat((prefix, mask.to(device)), dim=-1)
        raise ValueError(
            f"attention mask shape {tuple(mask.shape)} does not match "
            f"({query_len}, {key_len})"
        )

    def _attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if ((getattr(self, "use_sdpa", False) and not self.training)
                or (self.training and getattr(self, 'train_fast_attention', False))):
            from .speed import packed_sdpa
            return packed_sdpa(self, query, key, value, mask)
        # Inputs are [tokens, heads, dim].  Add the singleton batch dimension
        # used by the official eager Qwen3.5 attention implementation.  This
        # keeps matmul accumulation order aligned with the reference kernel
        # (the previous [heads,tokens,dim] form can differ measurably in BF16).
        query = query.transpose(0, 1).unsqueeze(0)
        key = _repeat_kv(key.transpose(0, 1), self.num_key_value_groups).unsqueeze(0)
        value = _repeat_kv(value.transpose(0, 1), self.num_key_value_groups).unsqueeze(0)
        weights = torch.matmul(query, key.transpose(-1, -2)) * self.scaling
        if mask.dtype == torch.bool:
            valid = mask.unsqueeze(0).unsqueeze(0)
            additive_mask = torch.zeros_like(mask, dtype=weights.dtype).masked_fill_(
                ~mask, torch.finfo(weights.dtype).min
            )
            weights = weights + additive_mask.unsqueeze(0).unsqueeze(0)
        else:
            valid = torch.isfinite(mask).unsqueeze(0).unsqueeze(0)
            weights = weights + mask.to(weights.dtype).unsqueeze(0).unsqueeze(0)
        # Synthetic fixed-length padding can produce a query row with no
        # legal keys.  SDPA/FlexAttention returns zero for that row; eager
        # softmax would otherwise produce NaNs.  Keep the same zero-output
        # convention without changing any row that has at least one key.
        all_masked = ~valid.any(dim=-1, keepdim=True)
        weights = torch.where(all_masked, torch.zeros_like(weights), weights)
        probabilities = F.softmax(weights.float(), dim=-1).to(query.dtype)
        probabilities = torch.where(
            all_masked, torch.zeros_like(probabilities), probabilities
        )
        probabilities = F.dropout(
            probabilities,
            p=self.attention_dropout,
            training=self.training,
        )
        return torch.matmul(probabilities, value).squeeze(0).transpose(0, 1)

    def forward(
        self,
        packed_sequence: torch.Tensor,
        sample_lens: Sequence[int],
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        packed_und_token_indexes: torch.Tensor,
        packed_gen_token_indexes: Optional[torch.Tensor] = None,
        packed_noise_token_indexes: Optional[torch.Tensor] = None,
        packed_act_token_indexes: Optional[torch.Tensor] = None,
        packed_act_condition_indexes: Optional[torch.Tensor] = None,
        attention_mask: AttentionMasks = None,
        cache: Optional[Qwen35HybridCache] = None,
        update_context_cache: bool = False,
        normalized_routes: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if packed_sequence.ndim != 2:
            raise ValueError("packed_sequence must have shape [total_tokens, hidden]")
        if sum(int(length) for length in sample_lens) != packed_sequence.shape[0]:
            raise ValueError("sum(sample_lens) must equal the packed token count")
        if (
            packed_noise_token_indexes is not None
            and packed_noise_token_indexes.numel()
            and attention_mask is None
        ):
            # The noise split is a graph property, not just a route label:
            # target-noise K/V must be hidden from every other split while the
            # noise block remains bidirectional.  Without the caller's UAM
            # mask there is no split-boundary information from which to build
            # that graph, so failing closed avoids a silent target leak in the
            # Qwen3.5 full-attention layers.
            raise ValueError(
                "packed_noise_token_indexes requires an explicit UAM "
                "attention_mask (or split_lens/attn_modes in forward_packed)"
            )
        routes = normalized_routes if normalized_routes is not None else self._route_indexes(
            packed_sequence,
            packed_und_token_indexes,
            packed_gen_token_indexes,
            packed_act_token_indexes,
            packed_act_condition_indexes,
        )
        query, key, value, gate = self._project(packed_sequence, routes)
        query, key = apply_partial_rotary_pos_emb(
            query, key, position_embeddings[0], position_embeddings[1]
        )

        cached_kv = cache.get_attention_state(self.layer_idx) if cache else None
        if (cached_kv is not None and cached_kv.key is not None and len(sample_lens) != 1
                and (update_context_cache or not getattr(cache, "_allow_readonly_packed_batch", False))):
            raise NotImplementedError(
                "cached packed attention currently supports inference batch size one"
            )

        from .training_kernels import BatchedTrainingMask, batched_attention
        use_batched = self.training and cache is None and isinstance(attention_mask, BatchedTrainingMask)
        if use_batched:
            attention_output = batched_attention(self, query, key, value, attention_mask)
        else:
            attention_output = torch.zeros_like(query)
        sample_start = 0
        new_context_keys = []
        new_context_values = []
        for sample_idx, sample_len_value in enumerate(() if use_batched else sample_lens):
            sample_len = int(sample_len_value)
            sample_end = sample_start + sample_len
            query_sample = query[sample_start:sample_end]
            key_sample = key[sample_start:sample_end]
            value_sample = value[sample_start:sample_end]
            prefix_len = 0
            if cached_kv is not None and cached_kv.key is not None:
                prefix_key = cached_kv.key[sample_idx].transpose(0, 1)
                prefix_value = cached_kv.value[sample_idx].transpose(0, 1)
                prefix_len = prefix_key.shape[0]
                key_sample = torch.cat((prefix_key, key_sample), dim=0)
                value_sample = torch.cat((prefix_value, value_sample), dim=0)
            mask = self._mask_for_sample(
                attention_mask,
                sample_idx,
                sample_len,
                key_sample.shape[0],
                prefix_len,
                packed_sequence.device,
            )
            sample_output = self._attention(
                query_sample, key_sample, value_sample, mask
            )
            attention_output[sample_start:sample_end] = sample_output
            if update_context_cache:
                local_und = routes["und"]
                local_und = local_und[
                    (local_und >= sample_start) & (local_und < sample_end)
                ]
                if local_und.numel() != sample_len:
                    raise ValueError(
                        "only an all-UND sequence may update the context cache"
                    )
                new_context_keys.append(key_sample.transpose(0, 1).unsqueeze(0))
                new_context_values.append(value_sample.transpose(0, 1).unsqueeze(0))
            sample_start = sample_end

        flattened_output = attention_output.reshape(packed_sequence.shape[0], -1)
        if self.training and os.environ.get("UAM_QWEN35_ROUTED_PROJECTIONS", "1") == "1":
            from .routed_hidden import split_partition, merge_routes
            active = [(mode, idx) for mode, idx in routes.items() if idx.numel()]
            indexes = tuple(idx for _, idx in active)
            cores, gates = split_partition(flattened_output, indexes), split_partition(gate, indexes)
            values = [self.experts[mode].output(core, route_gate)
                for (mode, _), core, route_gate in zip(active, cores, gates)]
            output = merge_routes(values, indexes, packed_sequence.shape[-1])
        else:
            output = torch.zeros_like(packed_sequence)
            for mode, indexes in routes.items():
                if indexes.numel():
                    mode_output = self.experts[mode].output(
                        route_select(flattened_output, indexes, self.training and getattr(self, 'train_unique_routes', False)),
                        route_select(gate, indexes, self.training and getattr(self, 'train_unique_routes', False)),
                    )
                    output.index_copy_(0, indexes, pack_width(mode_output, output.shape[-1]))

        if update_context_cache:
            if cache is None:
                raise ValueError("update_context_cache=True requires a cache")
            key_lengths = {tensor.shape[2] for tensor in new_context_keys}
            if len(key_lengths) > 1:
                raise NotImplementedError(
                    "cached packed attention requires equal context lengths per batch"
                )
            cache.set_attention_state(
                self.layer_idx,
                AttentionKVState(
                    key=torch.cat(new_context_keys, dim=0),
                    value=torch.cat(new_context_values, dim=0),
                ),
            )
        return output


__all__ = [
    "PackedGatedAttentionMoT",
    "Qwen3_5Attention",
    "Qwen3_5RMSNorm",
    "Qwen35GatedAttentionExpert",
    "Qwen35RMSNorm",
    "apply_rotary_pos_emb",
    "apply_partial_rotary_pos_emb",
    "eager_attention_forward",
]
