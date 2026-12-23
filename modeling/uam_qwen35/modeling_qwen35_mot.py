# Copyright 2026
# SPDX-License-Identifier: Apache-2.0

"""Isolated strict-layer-order Qwen3.5 Mixture-of-Transformers backbone.

The immutable upstream snapshot lives in ``vendor_hf``.  The runnable text
core below preserves its parameter names and math.  All model-level semantic
differences are restricted to the three ``MOT_CHANGE_*`` groups marked in
this package: full experts, packed token routing, and the explicit UAM-noise
GDN state branch.
"""

from __future__ import annotations

import re
import os
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

from modeling.action_expert import ActionTimeProjection, CompactActionModulation, action_width, expert_config, pack_width, init_action_adaln, condition_action, gate_action, active_action_time, action_modulation
import torch
import torch.nn.functional as F
from torch import nn

try:
    from transformers.utils import ModelOutput
except ImportError:
    class ModelOutput:  # type: ignore[no-redef]
        pass

from .configuration_qwen35_mot import Qwen35MoTConfig
from .gdn_route_plan import GDNRoutePlan
from .route_ops import route_select
from .routed_hidden import split_routes, merge_routes
from .hybrid_cache import Qwen35HybridCache
from .packed_gated_attention_mot import (
    AttentionMasks,
    PackedGatedAttentionMoT,
    Qwen3_5Attention,
    Qwen3_5RMSNorm,
    Qwen35RMSNorm,
)
from .packed_gated_deltanet_mot import (
    PackedGatedDeltaNetMoT,
    Qwen3_5GatedDeltaNet,
)


def _activation(name: str, value: torch.Tensor) -> torch.Tensor:
    if name == "silu":
        return F.silu(value)
    if name == "gelu":
        return F.gelu(value)
    raise ValueError(f"unsupported MLP activation: {name}")


class Qwen3_5MLP(nn.Module):
    """Vendored official Qwen3.5 dense SwiGLU MLP."""

    def __init__(self, config, intermediate_size: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size
        self.hidden_act = config.hidden_act
        self.gate_proj = nn.Linear(
            self.hidden_size, self.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            self.hidden_size, self.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            self.intermediate_size, self.hidden_size, bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
            _activation(self.hidden_act, self.gate_proj(hidden_states))
            * self.up_proj(hidden_states)
        )


@torch.compile(fullgraph=True, dynamic=True)
def _fused_swiglu(gate, up):
    return F.silu(gate) * up


class Qwen35MLP(Qwen3_5MLP):
    """Official MLP instantiated as one complete MoT expert."""

    def __init__(self, config, intermediate_size: Optional[int] = None):
        super().__init__(config, config.intermediate_size if intermediate_size is None else intermediate_size)
        self.reset_parameters(config.initializer_range)

    def forward(self, hidden_states):
        if (self.training and hidden_states.is_cuda and self.hidden_act == "silu"
                and os.environ.get("UAM_QWEN35_FUSED_SWIGLU", "0") == "1"):
            return self.down_proj(_fused_swiglu(self.gate_proj(hidden_states), self.up_proj(hidden_states)))
        return super().forward(hidden_states)

    @torch.no_grad()
    def reset_parameters(self, initializer_range: float) -> None:
        for module in (self.gate_proj, self.up_proj, self.down_proj):
            nn.init.normal_(module.weight, mean=0.0, std=initializer_range)

def _normalized_routes(
    packed_sequence: torch.Tensor,
    packed_und_token_indexes: torch.Tensor,
    packed_gen_token_indexes: Optional[torch.Tensor],
    packed_act_token_indexes: Optional[torch.Tensor],
    packed_act_condition_indexes: Optional[torch.Tensor],
) -> Dict[str, torch.Tensor]:
    def normalize(indexes: Optional[torch.Tensor]) -> torch.Tensor:
        if indexes is None:
            return torch.empty(
                0, dtype=torch.long, device=packed_sequence.device
            )
        return indexes.to(device=packed_sequence.device, dtype=torch.long).flatten()

    routes = {
        "und": normalize(packed_und_token_indexes),
        "gen": normalize(packed_gen_token_indexes),
        "act": normalize(packed_act_token_indexes),
    }
    conditions = normalize(packed_act_condition_indexes)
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


def _apply_routed_modules(
    hidden_states: torch.Tensor,
    routes: Mapping[str, torch.Tensor],
    modules: nn.ModuleDict,
    homogeneous_fast_path: bool = False,
    unique_gather: bool = False,
) -> torch.Tensor:
    if homogeneous_fast_path:
        for mode, indexes in routes.items():
            if indexes.numel() == hidden_states.shape[0]:
                return pack_width(modules[mode](hidden_states[..., :modules[mode].weight.numel()] if hasattr(modules[mode], "weight") else hidden_states[..., :modules[mode].hidden_size]), hidden_states.shape[-1])
    output = torch.zeros_like(hidden_states)
    for mode, indexes in routes.items():
        if indexes.numel():
            width = modules[mode].weight.numel() if hasattr(modules[mode], "weight") else modules[mode].hidden_size
            mode_output = pack_width(modules[mode](route_select(hidden_states, indexes, unique_gather)[..., :width]), hidden_states.shape[-1])
            output.index_copy_(0, indexes, mode_output)
    return output


def _detach_indexes(
    hidden_states: torch.Tensor, indexes: Optional[torch.Tensor]
) -> torch.Tensor:
    """Detach only selected packed rows while preserving the other graph.

    ``freeze_und`` in the legacy UAM detaches UND rows rather than replacing
    the whole packed tensor with a detached copy.  ``where`` expresses that
    operation without an in-place write, so arbitrary packed interleaving and
    autograd versioning remain safe.
    """

    if indexes is None or not indexes.numel():
        return hidden_states
    detached_rows = torch.zeros(
        hidden_states.shape[0], dtype=torch.bool, device=hidden_states.device
    )
    detached_rows.index_fill_(0, indexes.to(hidden_states.device), True)
    return torch.where(
        detached_rows.view(-1, *([1] * (hidden_states.ndim - 1))),
        hidden_states.detach(),
        hidden_states,
    )


class Qwen3_5TextRotaryEmbedding(nn.Module):
    """Vendored official Qwen3.5 partial, interleaved three-axis MRoPE."""

    def __init__(self, config):
        super().__init__()
        parameters = config.rope_parameters
        rotary_dim = int(
            config.head_dim * parameters.get("partial_rotary_factor", 1.0)
        )
        theta = parameters.get("rope_theta", 10_000_000.0)
        inv_freq = 1.0 / (
            theta
            ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)
        self.attention_scaling = 1.0
        self.mrope_section = tuple(parameters.get("mrope_section", (11, 11, 10)))

    def _apply(self, fn):
        # Hugging Face ``from_pretrained(torch_dtype=...)`` keeps the
        # non-persistent RoPE frequencies in FP32.  A later blanket
        # ``model.to(dtype=...)`` would otherwise downcast these buffers and
        # change Qwen3.5 logits even though every learned UND weight matches.
        inv_freq = self.inv_freq.detach().clone()
        original_inv_freq = self.original_inv_freq.detach().clone()
        super()._apply(fn)
        target_device = self.inv_freq.device
        self.inv_freq = inv_freq.to(device=target_device, dtype=torch.float32)
        self.original_inv_freq = original_inv_freq.to(
            device=target_device, dtype=torch.float32
        )
        return self

    def forward(
        self, hidden_states: torch.Tensor, position_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(
                3, position_ids.shape[0], -1
            )
        # .float() alone does not protect matmul from an outer BF16
        # autocast. Match upstream: frequencies and trigonometry in FP32,
        # then cast only the final cos/sin to the activation dtype.
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            inv_freq_expanded = self.inv_freq[None, None, :, None].float().expand(
                3, position_ids.shape[1], -1, 1
            ).to(hidden_states.device)
            position_ids_expanded = position_ids[:, :, None, :].float()
            frequencies = (
                inv_freq_expanded @ position_ids_expanded
            ).transpose(2, 3)
            merged = self.apply_interleaved_mrope(
                frequencies, self.mrope_section
            )
            embeddings = torch.cat((merged, merged), dim=-1)
            cos = embeddings.cos() * self.attention_scaling
            sin = embeddings.sin() * self.attention_scaling
        return cos.to(hidden_states.dtype), sin.to(hidden_states.dtype)

    @staticmethod
    def apply_interleaved_mrope(
        frequencies: torch.Tensor, mrope_section: Sequence[int]
    ) -> torch.Tensor:
        merged = frequencies[0].clone()
        for axis, offset in enumerate((1, 2), start=1):
            length = mrope_section[axis] * 3
            index = slice(offset, length, 3)
            merged[..., index] = frequencies[axis, ..., index]
        return merged


class Qwen35TextRotaryEmbedding(Qwen3_5TextRotaryEmbedding):
    """Shape-only adapter from the official batched MRoPE to UAM packing."""

    def forward(
        self, hidden_states: torch.Tensor, position_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if hidden_states.ndim != 2:
            return super().forward(hidden_states, position_ids)
        total_tokens = hidden_states.shape[0]
        if position_ids.ndim == 1:
            if position_ids.shape[0] != total_tokens:
                raise ValueError("position_ids length must match packed tokens")
            position_ids = position_ids.unsqueeze(0)
        elif position_ids.ndim == 2 and position_ids.shape == (3, total_tokens):
            position_ids = position_ids.unsqueeze(1)
        elif position_ids.ndim == 3 and position_ids.shape == (3, 1, total_tokens):
            pass
        elif position_ids.shape != (1, total_tokens):
            raise ValueError(
                "packed position_ids must have shape [T], [1,T], [3,T], or [3,1,T]"
            )
        cos, sin = super().forward(hidden_states.unsqueeze(0), position_ids)
        return cos.squeeze(0), sin.squeeze(0)


class Qwen3_5DecoderLayer(nn.Module):
    """Vendored official decoder layer; no MoT behavior is present here."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.block_type = config.layer_types[layer_idx]
        if self.block_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(config, layer_idx)
        elif self.block_type == "full_attention":
            self.self_attn = Qwen3_5Attention(config, layer_idx)
        else:
            raise ValueError(f"unsupported Qwen3.5 layer type: {self.block_type}")
        self.mlp = Qwen3_5MLP(config, config.intermediate_size)
        self.input_layernorm = Qwen3_5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = Qwen3_5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[Qwen35HybridCache] = None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.block_type == "linear_attention":
            hidden_states = self.linear_attn(
                hidden_states=hidden_states,
                cache_params=past_key_values,
                attention_mask=attention_mask,
                **kwargs,
            )
        else:
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


@dataclass
class Qwen3_5ModelOutputWithPast(ModelOutput):
    last_hidden_state: torch.Tensor = None
    past_key_values: Optional[Qwen35HybridCache] = None


def _official_causal_mask(
    inputs_embeds: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    past_tokens: int,
) -> torch.Tensor:
    batch_size, query_length = inputs_embeds.shape[:2]
    key_length = past_tokens + query_length
    query_positions = torch.arange(
        past_tokens,
        past_tokens + query_length,
        device=inputs_embeds.device,
    )
    key_positions = torch.arange(key_length, device=inputs_embeds.device)
    allowed = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
    min_value = torch.finfo(inputs_embeds.dtype).min
    mask = torch.full(
        (query_length, key_length),
        min_value,
        dtype=inputs_embeds.dtype,
        device=inputs_embeds.device,
    )
    mask.masked_fill_(allowed, 0)
    mask = mask[None, None, :, :].expand(batch_size, 1, -1, -1).clone()
    if attention_mask is not None and attention_mask.ndim == 2:
        key_padding = attention_mask[:, -key_length:].to(torch.bool)
        if key_padding.shape[1] < key_length:
            prefix = torch.ones(
                batch_size,
                key_length - key_padding.shape[1],
                dtype=torch.bool,
                device=inputs_embeds.device,
            )
            key_padding = torch.cat((prefix, key_padding), dim=1)
        mask.masked_fill_(~key_padding[:, None, None, :], min_value)
    return mask


class Qwen3_5TextModel(nn.Module):
    """Runnable text-only port of the pinned official Qwen3.5 implementation."""

    config_class = Qwen35MoTConfig

    def __init__(self, config: Qwen35MoTConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id
        )
        self.layers = nn.ModuleList(
            [
                Qwen3_5DecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.apply(self._init_weights)

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None:
                nn.init.zeros_(module.weight[module.padding_idx])
        elif isinstance(module, Qwen3_5GatedDeltaNet):
            nn.init.ones_(module.dt_bias)
            module.A_log.copy_(
                torch.empty_like(module.A_log).uniform_(0.01, 16).log_()
            )
        elif isinstance(module, Qwen3_5RMSNorm):
            nn.init.zeros_(module.weight)

    def create_cache(self) -> Qwen35HybridCache:
        return Qwen35HybridCache(self.config.layer_types)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[object] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[Qwen35HybridCache] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        return_dict: bool = True,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if inputs_embeds.ndim != 3:
            raise ValueError("official text inputs must have shape [batch,seq,hidden]")
        if use_cache is None:
            use_cache = self.config.use_cache
        if use_cache and past_key_values is None:
            past_key_values = self.create_cache()

        batch_size, sequence_length = inputs_embeds.shape[:2]
        past_seen_tokens = (
            past_key_values.seen_tokens if past_key_values is not None else 0
        )
        if position_ids is None:
            positions = torch.arange(
                past_seen_tokens,
                past_seen_tokens + sequence_length,
                device=inputs_embeds.device,
            )
            position_ids = positions.view(1, 1, -1).expand(
                4, batch_size, -1
            )
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(
                4, position_ids.shape[0], -1
            )
        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            rope_position_ids = position_ids[1:]
        else:
            text_position_ids = None
            rope_position_ids = position_ids

        if isinstance(attention_mask, dict):
            mask_mapping = attention_mask
        else:
            full_attention_mask = _official_causal_mask(
                inputs_embeds,
                attention_mask if isinstance(attention_mask, torch.Tensor) else None,
                past_seen_tokens,
            )
            recurrent_mask = None
            if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2:
                local_mask = attention_mask[:, -sequence_length:].contiguous()
                if sequence_length > 1 and not torch.all(local_mask == 1):
                    recurrent_mask = local_mask
            mask_mapping = {
                "full_attention": full_attention_mask,
                "linear_attention": recurrent_mask,
            }

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(
            hidden_states, rope_position_ids
        )
        for layer_idx, decoder_layer in enumerate(self.layers):
            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=mask_mapping[self.config.layer_types[layer_idx]],
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                **kwargs,
            )
        hidden_states = self.norm(hidden_states)
        if past_key_values is not None:
            past_key_values.seen_tokens += sequence_length
        if not return_dict:
            return hidden_states, past_key_values
        return Qwen3_5ModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


class Qwen35MoTDecoderLayer(nn.Module):
    """One full-depth MoT layer; ACT may have a smaller legacy-UAM-style MLP."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.block_type = config.layer_types[layer_idx]
        self.freeze_und = bool(config.freeze_und)
        self.action_expert_init = config.action_expert_init
        init_action_adaln(self, config)
        # MOT_CHANGE_1: replicate the complete official layer components for
        # UND/GEN/ACT. ACT retains the mixer/depth, but has its own FFN width.
        self.input_layernorm = nn.ModuleDict(
            {
                mode: Qwen35RMSNorm(expert_config(config, mode).hidden_size, config.rms_norm_eps)
                for mode in config.modalities
            }
        )
        self.post_attention_layernorm = nn.ModuleDict(
            {
                mode: Qwen35RMSNorm(expert_config(config, mode).hidden_size, config.rms_norm_eps)
                for mode in config.modalities
            }
        )
        if self.block_type == "linear_attention":
            self.token_mixer = PackedGatedDeltaNetMoT(config, layer_idx)
        elif self.block_type == "full_attention":
            self.token_mixer = PackedGatedAttentionMoT(config, layer_idx)
        else:
            raise ValueError(f"unsupported Qwen3.5 layer type: {self.block_type}")
        self.mlp = nn.ModuleDict(
            {mode: Qwen35MLP(expert_config(config, mode), config.action_intermediate_size if mode == "act" else config.intermediate_size)
             for mode in config.modalities}
        )
        self.set_freeze_und(self.freeze_und)

    def set_freeze_und(self, enabled: bool = True) -> None:
        """Enable/disable legacy UAM UND freezing for this layer.

        MoT keeps independent full UND/GEN/ACT experts.  Freezing therefore
        affects only the UND stack; GEN and ACT remain trainable and retain
        their normal cross-token context and gradient paths.
        """

        self.freeze_und = bool(enabled)
        und_modules = (
            self.input_layernorm["und"],
            self.post_attention_layernorm["und"],
            self.mlp["und"],
            self.token_mixer.experts["und"],
        )
        for module in und_modules:
            for parameter in module.parameters():
                parameter.requires_grad_(not self.freeze_und)

    @torch.no_grad()
    def copy_und_to_branches(self) -> None:
        targets = ("act",) if self.action_expert_init == "copy_und" else ()
        for modules in (self.input_layernorm, self.post_attention_layernorm, self.mlp, self.token_mixer.experts):
            source = modules["und"].state_dict()
            for mode in targets:
                modules[mode].load_state_dict(source)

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
        gdn_route_plan: Optional[GDNRoutePlan] = None,
        action_time_embedding: Optional[torch.Tensor] = None,
        normalized_routes: Optional[Mapping[str, torch.Tensor]] = None,
        action_local_indexes=None,
        action_local_time=None,
    ) -> torch.Tensor:
        # MOT_CHANGE_2: route every packed token through its complete expert
        # while retaining the official residual -> mixer -> MLP layer order.
        routes = (
            _normalized_routes(
                packed_sequence,
                packed_und_token_indexes,
                packed_gen_token_indexes,
                packed_act_token_indexes,
                packed_act_condition_indexes,
            )
            if normalized_routes is None
            else normalized_routes
        )
        routed = isinstance(packed_sequence, tuple)
        modulation_time = action_local_time if routed else action_time_embedding
        attn_modulation = action_modulation(self, "action_attn_adaln", modulation_time)
        mlp_modulation = action_modulation(self, "action_mlp_adaln", modulation_time)
        if routed:
            values = packed_sequence
            if self.freeze_und:
                values = tuple(value.detach() if mode == "und" else value
                               for mode, value in zip(routes, values))
            normalized_values = []
            for mode, value in zip(routes, values):
                if mode == "act" and value.shape[0] and hasattr(self, "action_attn_adaln"):
                    normalized_value = self.action_attn_adaln.normalize(
                        value, self.input_layernorm[mode], action_local_indexes, action_local_time, attn_modulation)
                else:
                    normalized_value = self.input_layernorm[mode](value) if value.shape[0] else value
                normalized_values.append(normalized_value)
            local_gdn = (self.block_type != "full_attention" and self.token_mixer.can_local_repeat(
                normalized_values, gdn_route_plan, cache, update_context_cache))
            normalized = (tuple(normalized_values) if local_gdn else
                          merge_routes(normalized_values, tuple(routes.values()), self.mlp["und"].hidden_size))
        elif self.freeze_und:
            # Match legacy UAM's row-wise detach at decoder boundaries.  The
            # other packed rows remain connected, so GEN/ACT can still train
            # through visible UND context numerically without updating UND.
            packed_sequence = _detach_indexes(
                packed_sequence, routes["und"]
            )
        residual = packed_sequence
        fast = not self.training and getattr(self.token_mixer, "reuse_routes", False)
        unique_gather = self.training and getattr(self, 'train_unique_routes', False)
        dense_act_adaln = (
            not routed
            and fast
            and routes["act"].numel() == packed_sequence.shape[0]
            and hasattr(self, "action_attn_adaln")
            and hasattr(self, "action_mlp_adaln")
            and isinstance(attn_modulation, CompactActionModulation)
            and attn_modulation.rowmap is not None
        )
        if not routed:
            if dense_act_adaln:
                act_width = self.input_layernorm["act"].weight.numel()
                normalized = pack_width(
                    self.action_attn_adaln.normalize(
                        packed_sequence[..., :act_width],
                        self.input_layernorm["act"],
                        packed_act_token_indexes,
                        action_time_embedding,
                        attn_modulation,
                    ),
                    packed_sequence.shape[-1],
                )
            else:
                normalized = _apply_routed_modules(
                    packed_sequence, routes, self.input_layernorm, fast, unique_gather
                )
                normalized = condition_action(self, "action_attn_adaln", normalized, residual, packed_act_token_indexes, action_time_embedding, attn_modulation)
        common_kwargs = dict(
            packed_sequence=normalized,
            sample_lens=sample_lens,
            packed_und_token_indexes=packed_und_token_indexes,
            packed_gen_token_indexes=packed_gen_token_indexes,
            packed_noise_token_indexes=packed_noise_token_indexes,
            packed_act_token_indexes=packed_act_token_indexes,
            packed_act_condition_indexes=packed_act_condition_indexes,
            cache=cache,
            update_context_cache=update_context_cache,
        )
        if self.block_type == "full_attention":
            mixed = self.token_mixer(
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                normalized_routes=(routes if unique_gather or (not self.training and
                    getattr(self.token_mixer, "reuse_routes", False)) else None),
                **common_kwargs,
            )
        else:
            mixed = self.token_mixer(
                gdn_route_plan=gdn_route_plan,
                **common_kwargs,
            )
        if routed:
            mixed_values = (mixed if isinstance(mixed, tuple) else
                            split_routes(mixed, tuple(routes.values()), tuple(value.shape[-1] for value in values)))
            result = []
            for mode, residual_value, update in zip(routes, values, mixed_values):
                if mode == "act" and hasattr(self, "action_attn_adaln"):
                    hidden = self.action_attn_adaln.gated_residual(
                        residual_value, update, action_local_indexes, action_local_time, attn_modulation)
                else:
                    hidden = residual_value + update
                if hidden.shape[0]:
                    if mode == "act" and hasattr(self, "action_mlp_adaln"):
                        normalized_value = self.action_mlp_adaln.normalize(
                            hidden, self.post_attention_layernorm[mode], action_local_indexes, action_local_time, mlp_modulation)
                    else:
                        normalized_value = self.post_attention_layernorm[mode](hidden)
                    update = self.mlp[mode](normalized_value)
                    if mode == "act" and hasattr(self, "action_mlp_adaln"):
                        hidden = self.action_mlp_adaln.gated_residual(
                            hidden, update, action_local_indexes, action_local_time, mlp_modulation)
                    else:
                        hidden = hidden + update
                result.append(hidden)
            return tuple(result)
        if dense_act_adaln:
            act_width = self.post_attention_layernorm["act"].weight.numel()
            hidden_act = self.action_attn_adaln.gated_residual(
                residual[..., :act_width],
                mixed[..., :act_width],
                packed_act_token_indexes,
                action_time_embedding,
                attn_modulation,
            )
            norm_act = self.action_mlp_adaln.normalize(
                hidden_act,
                self.post_attention_layernorm["act"],
                packed_act_token_indexes,
                action_time_embedding,
                mlp_modulation,
            )
            local_output = self.mlp["act"](norm_act)
            hidden_act = self.action_mlp_adaln.gated_residual(
                hidden_act,
                local_output.to(hidden_act.dtype),
                packed_act_token_indexes,
                action_time_embedding,
                mlp_modulation,
            )
            return pack_width(hidden_act, packed_sequence.shape[-1])
        hidden_states = residual + gate_action(self, "action_attn_adaln", mixed, packed_act_token_indexes, action_time_embedding, attn_modulation)

        residual = hidden_states
        normalized = _apply_routed_modules(
            hidden_states, routes, self.post_attention_layernorm, fast, unique_gather
        )
        normalized = condition_action(self, "action_mlp_adaln", normalized, residual, packed_act_token_indexes, action_time_embedding, mlp_modulation)
        update = _apply_routed_modules(normalized, routes, self.mlp, fast, unique_gather)
        return residual + gate_action(self, "action_mlp_adaln", update, packed_act_token_indexes, action_time_embedding, mlp_modulation)


@dataclass
class Qwen35MoTModelOutput(ModelOutput):
    last_hidden_state: torch.Tensor = None
    past_key_values: Optional[Qwen35HybridCache] = None


class Qwen35MoTModel(nn.Module):
    """Native-depth Qwen3.5 text backbone with independent UND/ACT experts."""

    config_class = Qwen35MoTConfig

    def __init__(self, config: Qwen35MoTConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id
        )
        self.layers = nn.ModuleList(
            [
                Qwen35MoTDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.final_norm = nn.ModuleDict(
            {
                mode: Qwen35RMSNorm(expert_config(config, mode).hidden_size, config.rms_norm_eps)
                for mode in config.modalities
            }
        )
        self.rotary_emb = Qwen35TextRotaryEmbedding(config)
        init_action_adaln(self, config, final=True)
        self.reset_shared_parameters()
        self.set_freeze_und(config.freeze_und)

    @property
    def norm(self) -> nn.Module:
        """Official UND final norm compatibility accessor."""

        return self.final_norm["und"]

    def set_freeze_und(self, enabled: bool = True) -> None:
        """Toggle legacy UAM-style freezing for every decoder layer.

        This is safe to call before constructing the optimizer, or later when
        explicitly changing training phases.  The old UAM implementation is
        not imported or mutated.
        """

        self.config.freeze_und = bool(enabled)
        for layer in self.layers:
            layer.set_freeze_und(enabled)
        for parameter in self.final_norm["und"].parameters():
            parameter.requires_grad_(not bool(enabled))

    @torch.no_grad()
    def reset_shared_parameters(self) -> None:
        nn.init.normal_(
            self.embed_tokens.weight,
            mean=0.0,
            std=self.config.initializer_range,
        )
        for norm in self.final_norm.values():
            nn.init.zeros_(norm.weight)

    def create_cache(self) -> Qwen35HybridCache:
        return Qwen35HybridCache(self.config.layer_types)

    @staticmethod
    def _official_additive_mask(
        allowed: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        """Convert an official/UAM boolean graph to eager-attention format."""

        if allowed.dtype != torch.bool:
            return allowed.to(dtype=dtype)
        minimum = torch.finfo(dtype).min
        return torch.zeros(
            allowed.shape, dtype=dtype, device=allowed.device
        ).masked_fill_(~allowed, minimum)

    def _official_und_masks(
        self,
        attention_mask,
        *,
        batch_size: int,
        query_length: int,
        past_tokens: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Build the masks consumed by the unmodified Qwen3.5 layer calls.

        The packed MoT path accepts either a per-sample dense UAM graph or a
        1-D padding mask.  The official Qwen3.5 modules instead receive an
        additive full-attention mask and (optionally) a 1-D recurrent padding
        mask.  This adapter is inference-only and does not participate in the
        mixed-route training graph.
        """

        key_length = past_tokens + query_length
        local = None
        if isinstance(attention_mask, (list, tuple)):
            if len(attention_mask) != 1 and batch_size != 1:
                raise NotImplementedError(
                    "official UND inference currently supports one packed sample"
                )
            local = attention_mask[0]
        elif isinstance(attention_mask, torch.Tensor):
            local = attention_mask
            if local.ndim >= 3 and local.shape[0] == 1:
                local = local.squeeze(0)
        if local is None:
            allowed = torch.arange(key_length, device=device).unsqueeze(0) <= torch.arange(
                past_tokens, past_tokens + query_length, device=device
            ).unsqueeze(1)
            return (
                self._official_additive_mask(
                    allowed.expand(batch_size, -1, -1), dtype
                )[:, None],
                None,
            )

        local = local.to(device=device)
        if local.ndim == 1:
            # A conventional [S] or [B,S] padding mask is causal for the full
            # attention layers and is the only mask visible to recurrent GDN.
            padding = local[-key_length:].to(torch.bool)
            if padding.numel() < key_length:
                padding = torch.cat(
                    (
                        torch.ones(
                            key_length - padding.numel(),
                            dtype=torch.bool,
                            device=device,
                        ),
                        padding,
                    )
                )
            causal = torch.arange(key_length, device=device).unsqueeze(0) <= torch.arange(
                past_tokens, past_tokens + query_length, device=device
            ).unsqueeze(1)
            causal &= padding[None, :]
            return (
                self._official_additive_mask(causal[None].expand(batch_size, -1, -1), dtype)[:, None],
                padding[None, -query_length:].expand(batch_size, -1),
            )

        if local.ndim != 2:
            raise ValueError("official UND attention mask must be one- or two-dimensional")
        # Direct VLM.forward supplies [Q,K]; packed UAM supplies [Q,Q].  In
        # the latter case all preceding cached context is visible, matching
        # PackedGatedAttentionMoT._mask_for_sample.
        if tuple(local.shape) == (query_length, key_length):
            graph = local
        elif tuple(local.shape) == (query_length, query_length):
            prefix = torch.ones(
                query_length, past_tokens, dtype=torch.bool, device=device
            )
            if local.dtype == torch.bool:
                graph = torch.cat((prefix, local), dim=-1)
            else:
                graph = torch.cat(
                    (
                        torch.zeros(
                            query_length, past_tokens, dtype=local.dtype, device=device
                        ),
                        local,
                    ),
                    dim=-1,
                )
        else:
            raise ValueError(
                f"official UND attention mask shape {tuple(local.shape)} does not match "
                f"({query_length}, {key_length}) or ({query_length}, {query_length})"
            )
        return (
            self._official_additive_mask(graph, dtype)[None, None],
            None,
        )

    def _forward_all_und_official(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask,
        past_key_values: Optional[Qwen35HybridCache],
        use_cache: bool,
        update_context_cache: bool,
    ) -> Qwen35MoTModelOutput:
        """Run the official Qwen3.5 layer path for an inference-only UND stream.

        This is intentionally separate from the packed MoT implementation.
        Every layer calls its Qwen3.5 UND expert with batched ``[1,S,H]``
        tensors, exactly like the upstream decoder.  Mixed GEN/ACT routes
        continue through the packed implementation below, preserving UAM's
        interleaving and denoise-branch behavior.
        """

        if inputs_embeds.ndim != 2:
            raise ValueError("official UND path expects [S,H] packed embeddings")
        device = inputs_embeds.device
        sequence_length = inputs_embeds.shape[0]
        hidden_states = inputs_embeds.unsqueeze(0)
        if position_ids.ndim == 1:
            position_ids = position_ids[None, None, :].expand(3, 1, -1)
        elif position_ids.ndim == 2:
            if position_ids.shape[0] == 3:
                position_ids = position_ids[:, None, :]
            else:
                position_ids = position_ids[None, None, :].expand(3, 1, -1)
        if position_ids.ndim != 3 or position_ids.shape[0] != 3:
            raise ValueError("Qwen3.5 MRoPE positions must have shape [3,1,S]")
        past_tokens = (
            past_key_values.seen_tokens if past_key_values is not None else 0
        )
        full_mask, recurrent_mask = self._official_und_masks(
            attention_mask,
            batch_size=1,
            query_length=sequence_length,
            past_tokens=past_tokens,
            dtype=hidden_states.dtype,
            device=device,
        )
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers:
            residual = hidden_states
            normalized = layer.input_layernorm["und"](hidden_states)
            if layer.block_type == "linear_attention":
                mixed = layer.token_mixer.experts["und"](
                    normalized,
                    cache_params=past_key_values,
                    attention_mask=recurrent_mask,
                )
            else:
                mixed, _ = layer.token_mixer.experts["und"](
                    normalized,
                    position_embeddings=position_embeddings,
                    attention_mask=full_mask,
                    past_key_values=past_key_values,
                )
            hidden_states = residual + mixed
            residual = hidden_states
            normalized = layer.post_attention_layernorm["und"](hidden_states)
            hidden_states = residual + layer.mlp["und"](normalized)
        hidden_states = self.norm(hidden_states)
        if update_context_cache and past_key_values is not None:
            past_key_values.seen_tokens += sequence_length
        return Qwen35MoTModelOutput(
            last_hidden_state=hidden_states.squeeze(0),
            past_key_values=past_key_values,
        )

    @torch.no_grad()
    def copy_und_to_branches(self) -> None:
        """Initialize GEN and, only in compatibility mode, ACT from UND."""

        for layer in self.layers:
            layer.copy_und_to_branches()
        source = self.final_norm["und"].state_dict()
        if self.config.action_expert_init == "copy_und":
            self.final_norm["act"].load_state_dict(source)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        sample_lens: Optional[Sequence[int]] = None,
        position_ids: Optional[torch.Tensor] = None,
        attention_mask: AttentionMasks = None,
        packed_und_token_indexes: Optional[torch.Tensor] = None,
        packed_gen_token_indexes: Optional[torch.Tensor] = None,
        packed_noise_token_indexes: Optional[torch.Tensor] = None,
        packed_gen_noise_token_indexes: Optional[torch.Tensor] = None,
        packed_act_token_indexes: Optional[torch.Tensor] = None,
        packed_act_condition_indexes: Optional[torch.Tensor] = None,
        past_key_values: Optional[Qwen35HybridCache] = None,
        use_cache: Optional[bool] = None,
        update_context_cache: bool = False,
        gdn_route_plan: Optional[GDNRoutePlan] = None,
        action_time_embedding: Optional[torch.Tensor] = None,
        action_repeat_layout=None,
        return_dict: bool = True,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            if input_ids.ndim != 1:
                raise ValueError("packed input_ids must have shape [total_tokens]")
            inputs_embeds = self.embed_tokens(input_ids)
        if inputs_embeds.ndim != 2:
            raise ValueError("inputs_embeds must have shape [total_tokens, hidden]")

        total_tokens = inputs_embeds.shape[0]
        sample_lens = [total_tokens] if sample_lens is None else list(sample_lens)
        if sum(int(length) for length in sample_lens) != total_tokens:
            raise ValueError("sum(sample_lens) must equal the packed token count")
        if packed_und_token_indexes is None:
            packed_und_token_indexes = torch.arange(
                total_tokens, device=inputs_embeds.device
            )
        if packed_noise_token_indexes is None:
            packed_noise_token_indexes = packed_gen_noise_token_indexes
        elif packed_gen_noise_token_indexes is not None:
            new_noise = packed_noise_token_indexes.flatten().sort().values
            legacy_noise = packed_gen_noise_token_indexes.flatten().sort().values
            if not torch.equal(new_noise, legacy_noise):
                raise ValueError(
                    "packed_noise_token_indexes and the legacy "
                    "packed_gen_noise_token_indexes alias disagree"
                )
        if use_cache is None:
            use_cache = self.config.use_cache
        if use_cache and past_key_values is None:
            past_key_values = self.create_cache()
        # Match the official Qwen3.5 cache contract for ordinary causal-LM
        # calls.  In a pure UND stream there is no denoise branch to protect,
        # so a supplied/created cache must advance even when callers omit the
        # MoT-specific ``update_context_cache`` switch.  Mixed GEN/ACT streams
        # keep the explicit switch because their persistent-context policy is
        # part of UAM scheduling (and noise streams are intentionally rejected).
        has_mixed_routes = any(
            indexes is not None and indexes.numel()
            for indexes in (
                packed_gen_token_indexes,
                packed_noise_token_indexes,
                packed_act_token_indexes,
                packed_act_condition_indexes,
            )
        )
        if use_cache and not has_mixed_routes and not update_context_cache:
            update_context_cache = True
        if update_context_cache and past_key_values is None:
            raise ValueError("context-cache updates require use_cache=True")

        if self.config.freeze_und:
            # The legacy model detaches UND rows before entering the decoder;
            # apply the same selective detach without breaking packed GEN/ACT
            # rows or the shared embedding used by those rows.
            inputs_embeds = _detach_indexes(
                inputs_embeds, packed_und_token_indexes
            )

        if position_ids is None:
            start = past_key_values.seen_tokens if past_key_values is not None else 0
            position_ids = torch.arange(
                start,
                start + total_tokens,
                dtype=torch.long,
                device=inputs_embeds.device,
            )

        # QA/inference sends every token through UND.  Use the upstream
        # batched decoder for that case so the official Qwen3.5 computation
        # (including GDN/full-attention cache updates) is not approximated by
        # the packed MoT scatter/gather path.  Training and mixed GEN/ACT
        # streams intentionally remain on the packed path below.
        route_indexes = (
            packed_gen_token_indexes,
            packed_noise_token_indexes,
            packed_act_token_indexes,
            packed_act_condition_indexes,
        )
        all_und = (
            packed_und_token_indexes is not None
            and packed_und_token_indexes.numel() == total_tokens
            and all(indexes is None or not indexes.numel() for indexes in route_indexes)
        )
        if not self.training and all_und and len(sample_lens) == 1:
            return self._forward_all_und_official(
                inputs_embeds,
                position_ids,
                attention_mask,
                past_key_values,
                bool(use_cache),
                bool(update_context_cache),
            )
        normalized_routes = _normalized_routes(
            inputs_embeds,
            packed_und_token_indexes,
            packed_gen_token_indexes,
            packed_act_token_indexes,
            packed_act_condition_indexes,
        )
        if gdn_route_plan is None:
            noise_for_plan = (
                torch.empty(0, dtype=torch.long)
                if packed_noise_token_indexes is None
                else packed_noise_token_indexes.detach().flatten().long().cpu()
            )
            gdn_route_plan = GDNRoutePlan.build(
                sample_lens,
                {
                    mode: indexes.detach().cpu()
                    for mode, indexes in normalized_routes.items()
                },
                noise_for_plan,
            ).to(inputs_embeds.device)
        if action_repeat_layout is not None:
            from dataclasses import replace
            gdn_route_plan = replace(gdn_route_plan, repeat_layout=action_repeat_layout.spans)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)

        hidden_states = inputs_embeds
        # Keep the existing packed path for cache/inference and A/B validation.
        routed = (self.training and past_key_values is None and not update_context_cache
                  and os.environ.get("UAM_QWEN35_ROUTED_HIDDEN", "1") == "1")
        action_local_indexes = action_local_time = None
        if routed:
            if action_time_embedding is not None and packed_act_token_indexes is not None:
                active_indexes, action_local_time = active_action_time(packed_act_token_indexes, action_time_embedding)
                inverse = normalized_routes["act"].new_empty(total_tokens)
                inverse.index_copy_(0, normalized_routes["act"], torch.arange(
                    normalized_routes["act"].numel(), device=inputs_embeds.device))
                action_local_indexes = inverse.index_select(0, active_indexes)
                if (inputs_embeds.is_cuda and isinstance(action_local_time, ActionTimeProjection)
                        and os.environ.get("UAM_QWEN35_DENSE_ADALN", "0") == "1"):
                    rowmap = normalized_routes["act"].new_full((normalized_routes["act"].numel(),), -1)
                    rowmap.index_copy_(0, action_local_indexes, action_local_time.inverse)
                    action_local_time = action_local_time._replace(rowmap=rowmap)
            widths = tuple(action_width(self.config) if mode == "act" else self.config.hidden_size
                           for mode in normalized_routes)
            hidden_states = split_routes(hidden_states, tuple(normalized_routes.values()), widths)
        for layer in self.layers:
            hidden_states = layer(
                packed_sequence=hidden_states,
                sample_lens=sample_lens,
                position_embeddings=position_embeddings,
                packed_und_token_indexes=packed_und_token_indexes,
                packed_gen_token_indexes=packed_gen_token_indexes,
                packed_noise_token_indexes=packed_noise_token_indexes,
                packed_act_token_indexes=packed_act_token_indexes,
                packed_act_condition_indexes=packed_act_condition_indexes,
                attention_mask=attention_mask,
                cache=past_key_values,
                update_context_cache=update_context_cache,
                gdn_route_plan=gdn_route_plan,
                normalized_routes=normalized_routes,
                action_time_embedding=action_time_embedding,
                action_local_indexes=action_local_indexes,
                action_local_time=action_local_time,
            )
        final_routes = normalized_routes
        if routed:
            final_values = []
            for mode, value in zip(final_routes, hidden_states):
                if mode == "act" and value.shape[0] and hasattr(self, "action_final_adaln"):
                    modulation = action_modulation(self, "action_final_adaln", action_local_time)
                    normalized_value = self.action_final_adaln.normalize(
                        value, self.final_norm[mode], action_local_indexes, action_local_time, modulation)
                else:
                    normalized_value = self.final_norm[mode](value) if value.shape[0] else value
                final_values.append(normalized_value)
            hidden_states = merge_routes(final_values, tuple(final_routes.values()), self.config.hidden_size)
        else:
            raw_final = hidden_states
            hidden_states = _apply_routed_modules(
                hidden_states, final_routes, self.final_norm,
                unique_gather=self.training and getattr(self, 'train_unique_routes', False),
            )
            hidden_states = condition_action(self, "action_final_adaln", hidden_states, raw_final, packed_act_token_indexes, action_time_embedding)
        if self.config.freeze_und:
            hidden_states = _detach_indexes(hidden_states, final_routes["und"])
        if update_context_cache:
            past_key_values.seen_tokens += total_tokens

        if not return_dict:
            return hidden_states, past_key_values
        return Qwen35MoTModelOutput(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )

    @staticmethod
    def _strip_official_prefix(key: str) -> str:
        for prefix in (
            "model.language_model.",
            "language_model.",
            "model.text_model.",
            "text_model.",
            "model.",
        ):
            if key.startswith(prefix):
                return key[len(prefix) :]
        return key

    def _map_official_und_key(self, key: str) -> Optional[str]:
        key = self._strip_official_prefix(key)
        if key == "embed_tokens.weight":
            return key
        if key == "norm.weight":
            return "final_norm.und.weight"
        match = re.fullmatch(r"layers\.(\d+)\.(.+)", key)
        if match is None:
            return None
        layer_idx, suffix = match.groups()
        if suffix.startswith("input_layernorm."):
            suffix = suffix.replace(
                "input_layernorm.", "input_layernorm.und.", 1
            )
        elif suffix.startswith("post_attention_layernorm."):
            suffix = suffix.replace(
                "post_attention_layernorm.",
                "post_attention_layernorm.und.",
                1,
            )
        elif suffix.startswith("mlp."):
            suffix = suffix.replace("mlp.", "mlp.und.", 1)
        elif suffix.startswith("linear_attn."):
            suffix = suffix.replace(
                "linear_attn.", "token_mixer.experts.und.", 1
            )
        elif suffix.startswith("self_attn."):
            suffix = suffix.replace(
                "self_attn.", "token_mixer.experts.und.", 1
            )
        else:
            return None
        return f"layers.{layer_idx}.{suffix}"

    def load_official_und_state_dict(
        self,
        state_dict: Mapping[str, torch.Tensor],
        strict: bool = True,
        copy_to_branches: bool = True,
    ) -> Tuple[Sequence[str], Sequence[str]]:
        """Load an official Qwen3.5 text tower into UND, then clone branches.

        Vision, LM-head and MTP keys are intentionally ignored.  The return
        value contains unmapped source keys and missing UND destination keys.
        """

        mapped = {}
        unmapped = []
        for source_key, value in state_dict.items():
            destination_key = self._map_official_und_key(source_key)
            if destination_key is None:
                unmapped.append(source_key)
            else:
                mapped[destination_key] = value
        incompatible = self.load_state_dict(mapped, strict=False)
        missing_und = [
            key
            for key in incompatible.missing_keys
            if ".gen." not in key and ".act." not in key
        ]
        if strict and missing_und:
            raise RuntimeError(
                "official checkpoint is missing UND parameters: "
                + ", ".join(missing_und[:20])
            )
        if copy_to_branches:
            self.copy_und_to_branches()
        return unmapped, missing_und

    def parameter_count_by_route(self) -> Dict[str, int]:
        counts = {mode: 0 for mode in self.config.modalities}
        counts["shared"] = sum(parameter.numel() for parameter in self.embed_tokens.parameters())
        for name, parameter in self.named_parameters():
            for mode in self.config.modalities:
                if f".{mode}." in name or f"experts.{mode}." in name:
                    counts[mode] += parameter.numel()
                    break
        return counts

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Upgrade early Qwen3.5-MoT checkpoints with one shared final norm."""

        legacy_key = prefix + "norm.weight"
        if legacy_key in state_dict:
            legacy_weight = state_dict.pop(legacy_key)
            for mode in self.config.modalities:
                state_dict.setdefault(
                    prefix + f"final_norm.{mode}.weight", legacy_weight
                )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )


@dataclass
class Qwen35MoTCausalLMOutput(ModelOutput):
    logits: torch.Tensor = None
    past_key_values: Optional[Qwen35HybridCache] = None


class Qwen35MoTForCausalLM(nn.Module):
    """Shared embedding/LM-head wrapper around ``Qwen35MoTModel``."""

    def __init__(self, config: Qwen35MoTConfig):
        super().__init__()
        self.config = config
        self.model = Qwen35MoTModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        else:
            nn.init.normal_(
                self.lm_head.weight,
                mean=0.0,
                std=config.initializer_range,
            )

    def set_freeze_und(self, enabled: bool = True) -> None:
        """Delegate the legacy UAM freeze switch to the text backbone."""

        self.model.set_freeze_und(enabled)

    def forward(self, logits_to_keep: int = 0, return_dict: bool = True, **kwargs):
        outputs = self.model(return_dict=True, **kwargs)
        hidden_states = outputs.last_hidden_state
        if logits_to_keep:
            hidden_states = hidden_states[-logits_to_keep:]
        logits = self.lm_head(hidden_states)
        if not return_dict:
            return logits, outputs.past_key_values
        return Qwen35MoTCausalLMOutput(
            logits=logits, past_key_values=outputs.past_key_values
        )


Qwen3_5MoTModel = Qwen35MoTModel
Qwen3_5MoTForCausalLM = Qwen35MoTForCausalLM


__all__ = [
    "Qwen3_5Attention",
    "Qwen3_5DecoderLayer",
    "Qwen3_5GatedDeltaNet",
    "Qwen3_5MLP",
    "Qwen3_5ModelOutputWithPast",
    "Qwen3_5RMSNorm",
    "Qwen3_5TextModel",
    "Qwen3_5TextRotaryEmbedding",
    "Qwen35MLP",
    "Qwen35MoTCausalLMOutput",
    "Qwen35MoTDecoderLayer",
    "Qwen35MoTForCausalLM",
    "Qwen35MoTModel",
    "Qwen35MoTModelOutput",
    "Qwen35TextRotaryEmbedding",
    "Qwen3_5MoTForCausalLM",
    "Qwen3_5MoTModel",
]
