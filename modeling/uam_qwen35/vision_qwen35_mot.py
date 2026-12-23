# Copyright 2026
# SPDX-License-Identifier: Apache-2.0

"""Self-contained official Qwen3.5 vision tower for the opt-in MoT path.

The implementation follows the pinned Hugging Face Qwen3.5 vision classes.
It intentionally has no imports from the legacy SigLIP or BAGEL packages.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

try:
    from transformers.modeling_outputs import BaseModelOutputWithPooling
except ImportError:  # pragma: no cover - only for minimal inspection envs
    @dataclass
    class BaseModelOutputWithPooling:  # type: ignore[no-redef]
        last_hidden_state: torch.Tensor = None
        pooler_output: torch.Tensor = None

from .configuration_qwen35_mot import Qwen35VisionConfig


def _vision_activation(name: str, x: torch.Tensor) -> torch.Tensor:
    if name == "gelu_pytorch_tanh":
        return F.gelu(x, approximate="tanh")
    if name == "gelu":
        return F.gelu(x)
    if name == "silu":
        return F.silu(x)
    raise ValueError(f"unsupported vision activation: {name}")


class Qwen3_5VisionMLP(nn.Module):
    def __init__(self, config: Qwen35VisionConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        self.act_fn = lambda x: _vision_activation(config.hidden_act, x)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))


class Qwen3_5VisionPatchEmbed(nn.Module):
    def __init__(self, config: Qwen35VisionConfig):
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size
        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(
            self.in_channels,
            self.embed_dim,
            kernel_size=kernel_size,
            stride=kernel_size,
            bias=True,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Official processors pass flattened [N, C*T*P*P] patches. Accepting
        # [N,C,T,P,P] too is a harmless convenience for direct callers.
        target_dtype = self.proj.weight.dtype
        if hidden_states.ndim == 2:
            hidden_states = hidden_states.view(
                -1,
                self.in_channels,
                self.temporal_patch_size,
                self.patch_size,
                self.patch_size,
            )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype))
        return hidden_states.view(-1, self.embed_dim)


class Qwen3_5VisionRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, fn):
        # Match official Qwen3.5 loading: RoPE frequencies remain FP32 even
        # when the learned vision weights are cast to BF16/FP16.
        inv_freq = self.inv_freq.detach().clone()
        super()._apply(fn)
        self.inv_freq = inv_freq.to(
            device=self.inv_freq.device, dtype=torch.float32
        )
        return self

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=position_ids.device.type, enabled=False):
            return (position_ids.float().unsqueeze(-1) * self.inv_freq.float()).flatten(1)


class Qwen3_5VisionPatchMerger(nn.Module):
    def __init__(self, config: Qwen35VisionConfig, use_postshuffle_norm: bool = False):
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(
            self.hidden_size if use_postshuffle_norm else config.hidden_size,
            eps=1e-6,
        )
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(
            x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x
        ).view(-1, self.hidden_size)
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_vision(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    orig_q_dtype, orig_k_dtype = q.dtype, k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q = ((q * cos) + (_rotate_half(q) * sin)).to(orig_q_dtype)
    k = ((k * cos) + (_rotate_half(k) * sin)).to(orig_k_dtype)
    return q, k


def _vision_position_ids(
    grid_thw: torch.Tensor, spatial_merge_size: int
) -> torch.Tensor:
    device = grid_thw.device
    position_ids = []
    for t, h, w in grid_thw.tolist():
        hpos, wpos = torch.meshgrid(
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )
        block_shape = (
            h // spatial_merge_size,
            spatial_merge_size,
            w // spatial_merge_size,
            spatial_merge_size,
        )
        hpos = hpos.reshape(block_shape).transpose(1, 2).flatten()
        wpos = wpos.reshape(block_shape).transpose(1, 2).flatten()
        position_ids.append(torch.stack([hpos, wpos], dim=-1).repeat(t, 1))
    return torch.cat(position_ids, dim=0)


def _vision_cu_seqlens(grid_thw: torch.Tensor) -> Tuple[torch.Tensor, int]:
    lengths = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
    cu = F.pad(lengths.cumsum(dim=0, dtype=torch.int32), (1, 0), value=0)
    return cu, int(lengths.max().item()) if lengths.numel() else 0


def _interpolation_axis_taps_weights(
    index: torch.Tensor,
    size: torch.Tensor,
    side: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Official bilinear/align_corners=True interpolation taps and weights."""

    index = index.to(torch.float32)
    source = index * (side - 1) / torch.clamp(size - 1, min=1)
    floor = torch.floor(source)
    offsets = torch.arange(0, 2, device=index.device)
    taps = (floor.long()[:, None] + offsets).clamp(0, side - 1)
    distance = (source[:, None] - floor[:, None] - offsets).abs()
    weights = (1 - distance).clamp(min=0)
    return taps, weights


def _vision_interpolation_indices_and_weights(
    grid_thw: torch.Tensor,
    side: int,
    spatial_merge_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vendored official gather layout for learned vision position embeddings."""

    merge = spatial_merge_size
    device = grid_thw.device
    counts = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
    heights = torch.repeat_interleave(grid_thw[:, 1], counts)
    widths = torch.repeat_interleave(grid_thw[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(counts.sum(), device=device) - starts) % (
        heights * widths
    )
    blocks_w = widths // merge
    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row = block_row * merge + in_row
    col = block_col * merge + in_col

    h_taps, h_weights = _interpolation_axis_taps_weights(row, heights, side)
    w_taps, w_weights = _interpolation_axis_taps_weights(col, widths, side)
    taps_per_axis = h_taps.shape[1]
    indices = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(
        -1, taps_per_axis * taps_per_axis
    )
    weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(
        -1, taps_per_axis * taps_per_axis
    )
    return indices, weights


def _interpolated_pos_embed(
    pos_embed: torch.Tensor,
    grid_thw: torch.Tensor,
    side: int,
    spatial_merge_size: int,
) -> torch.Tensor:
    """Match the official gather/multiply/sum order, including BF16 rounding."""

    indices, weights = _vision_interpolation_indices_and_weights(
        grid_thw,
        side,
        spatial_merge_size,
    )
    return (pos_embed[indices] * weights[:, :, None]).sum(1)


class Qwen3_5VisionAttention(nn.Module):
    def __init__(self, config: Qwen35VisionConfig):
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.num_key_value_groups = 1
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = 0.0

    def _attention(self, q, k, v):
        weights = torch.matmul(q, k.transpose(-1, -2)) * self.scaling
        probs = F.softmax(weights, dim=-1, dtype=torch.float32).to(q.dtype)
        probs = F.dropout(probs, p=self.attention_dropout, training=self.training)
        return torch.matmul(probs, v)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        **kwargs,
    ) -> torch.Tensor:
        fast_attention = ((getattr(self, "use_flash", False) and not self.training)
                          or (self.training and getattr(self, 'train_fast_attention', False)))
        if (fast_attention and hidden_states.is_cuda
                and (hidden_states.dtype in (torch.float16, torch.bfloat16)
                     or torch.is_autocast_enabled('cuda'))):
            from .speed import vision_flash
            return vision_flash(self, hidden_states, cu_seqlens, position_embeddings,
                                max_length=kwargs.get('max_seqlen'))
        seq_length = hidden_states.shape[0]
        q, k, v = (
            self.qkv(hidden_states)
            .reshape(seq_length, 3, self.num_heads, self.head_dim)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        outputs = []
        for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
            q_chunk = q[start:end].transpose(0, 1).unsqueeze(0)
            k_chunk = k[start:end].transpose(0, 1).unsqueeze(0)
            v_chunk = v[start:end].transpose(0, 1).unsqueeze(0)
            outputs.append(self._attention(q_chunk, k_chunk, v_chunk))
        if outputs:
            output = torch.cat(outputs, dim=2).squeeze(0).transpose(0, 1)
        else:
            output = hidden_states.new_empty((0, self.dim))
        return self.proj(output.reshape(seq_length, self.dim).contiguous())


class Qwen3_5VisionBlock(nn.Module):
    def __init__(self, config: Qwen35VisionConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen3_5VisionAttention(config)
        self.mlp = Qwen3_5VisionMLP(config)

    def forward(self, hidden_states, cu_seqlens, position_embeddings, **kwargs):
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        return hidden_states + self.mlp(self.norm2(hidden_states))


class Qwen3_5VisionModel(nn.Module):
    """Official Qwen3.5 vision tower, without deepstack (as upstream)."""

    config_class = Qwen35VisionConfig

    def __init__(self, config: Qwen35VisionConfig):
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = self.spatial_merge_size**2
        self.patch_embed = Qwen3_5VisionPatchEmbed(config)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)
        self.interpolation_align_corners = True
        self.interpolation_mode = "bilinear"
        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = Qwen3_5VisionRotaryEmbedding(head_dim // 2)
        self.blocks = nn.ModuleList(
            [Qwen3_5VisionBlock(config) for _ in range(config.depth)]
        )
        self.merger = Qwen3_5VisionPatchMerger(config, use_postshuffle_norm=False)
        from .vision_metadata import VisionGeometryCache
        metadata = os.environ.get('UAM_QWEN35_VISION_METADATA', '1')
        if metadata not in ('0', '1'):
            raise ValueError('UAM_QWEN35_VISION_METADATA must be 0 or 1')
        self.use_geometry_cache = metadata == '1'
        self._geometry_cache = VisionGeometryCache()
        self.apply(self._init_weights)

    def _apply(self, fn, recurse=True):
        self._geometry_cache.clear()
        return super()._apply(fn, recurse=recurse)

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, (nn.Linear, nn.Conv3d)):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    @property
    def dtype(self):
        return self.patch_embed.proj.weight.dtype

    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_thw: torch.Tensor,
        return_dict: bool = True,
        **kwargs,
    ):
        max_seqlen = None
        if self.use_geometry_cache:
            position_ids, indices, weights, cu_seqlens, max_seqlen = self._geometry_cache.prepare(
                grid_thw, self.spatial_merge_size, self.num_grid_per_side,
                hidden_states.device, hidden_states.shape[0])
        else:
            grid_thw = torch.as_tensor(grid_thw, device=hidden_states.device)
            cu_seqlens, _ = _vision_cu_seqlens(grid_thw)
            position_ids = _vision_position_ids(grid_thw, self.spatial_merge_size)
        hidden_states = self.patch_embed(hidden_states)
        if self.use_geometry_cache:
            # Preserve the official gather/multiply/sum order and live weights.
            pos_embeds = (self.pos_embed.weight[indices] * weights[:, :, None]).sum(1)
        else:
            pos_embeds = _interpolated_pos_embed(
                self.pos_embed.weight,
                grid_thw,
                self.num_grid_per_side,
                self.spatial_merge_size,
            )
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)
        rotary_pos_emb = self.rotary_pos_emb(position_ids)
        rotary_pos_emb = rotary_pos_emb.reshape(rotary_pos_emb.shape[0], -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())
        for block in self.blocks:
            hidden_states = block(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                max_seqlen=max_seqlen,
                **kwargs,
            )
        merged_hidden_states = self.merger(hidden_states)
        output = BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=merged_hidden_states,
        )
        return output if return_dict else (hidden_states, merged_hidden_states)


__all__ = [
    "Qwen3_5VisionAttention",
    "Qwen3_5VisionBlock",
    "Qwen3_5VisionMLP",
    "Qwen3_5VisionModel",
    "Qwen3_5VisionPatchEmbed",
    "Qwen3_5VisionPatchMerger",
    "Qwen3_5VisionRotaryEmbedding",
    "apply_rotary_pos_emb_vision",
]
