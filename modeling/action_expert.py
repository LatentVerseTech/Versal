"""Shared action architecture for BAGEL and Qwen3.5 UAM.

Time conditioning is explicit in every decoder call, including checkpoint
recomputation and cached inference. Numerical conditions never receive it.
"""
import copy
import os
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F


class ActionTimeCondition(NamedTuple):
    embedding: torch.Tensor
    rows: torch.Tensor
    inverse: torch.Tensor = None
    rowmap: torch.Tensor = None


class ActionTimeProjection(NamedTuple):
    embedding: torch.Tensor
    inverse: torch.Tensor
    rowmap: torch.Tensor = None


class CompactActionModulation(NamedTuple):
    values: torch.Tensor
    inverse: torch.Tensor
    rowmap: torch.Tensor = None


def project_action_time(time, weight, bias):
    if isinstance(time, ActionTimeProjection):
        return F.linear(time.embedding, weight, bias).index_select(0, time.inverse)
    return F.linear(time, weight, bias)


def _adaptive_values(raw, scale, shift, eps, dtype):
    values = raw.float()
    values = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
    return values.to(dtype) * (1 + scale) + shift


_compiled_adaptive_values = torch.compile(_adaptive_values, fullgraph=True, dynamic=True)


def _compact_adaptive(normalized, raw, indexes, modulation, inverse, width, eps):
    scale = modulation[:, :width].index_select(0, inverse)
    shift = modulation[:, width:2*width].index_select(0, inverse)
    values = _adaptive_values(raw.index_select(0, indexes)[:, :width], scale, shift,
                              eps, normalized.dtype)
    return normalized.index_copy(0, indexes, pack_width(values, normalized.shape[-1]))


def _compact_gate(update, indexes, modulation, inverse, width):
    gate = modulation[:, 2*width:].index_select(0, inverse)
    values = update.index_select(0, indexes)[:, :width] * gate
    return update.index_copy(0, indexes, pack_width(values.to(update.dtype), update.shape[-1]))


_compiled_compact_adaptive = torch.compile(_compact_adaptive, fullgraph=True, dynamic=True)
_compiled_compact_gate = torch.compile(_compact_gate, fullgraph=True, dynamic=True)


@torch.compile(fullgraph=True, dynamic=True)
def _dense_adaptive(raw, weight, modulation, rowmap, eps):
    width = raw.shape[-1]
    rows = rowmap.clamp_min(0)
    scale = modulation[:, :width].index_select(0, rows)
    shift = modulation[:, width:2*width].index_select(0, rows)
    values = raw.float()
    values = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
    adaptive = values.to(raw.dtype) * (1 + scale) + shift
    ordinary = (values * (1 + weight.float())).to(raw.dtype)
    return torch.where((rowmap >= 0)[:, None], adaptive, ordinary)


@torch.compile(fullgraph=True, dynamic=True)
def _dense_adaptive_standard(raw, weight, modulation, rowmap, eps):
    width = raw.shape[-1]
    rows = rowmap.clamp_min(0)
    scale = modulation[:, :width].index_select(0, rows)
    shift = modulation[:, width:2*width].index_select(0, rows)
    values = raw.float()
    values = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
    normed = values.to(raw.dtype)
    adaptive = normed * (1 + scale) + shift
    ordinary = weight * normed
    return torch.where((rowmap >= 0)[:, None], adaptive, ordinary)


@torch.compile(fullgraph=True, dynamic=True)
def _dense_gated_residual(residual, update, modulation, rowmap):
    gate = modulation[:, 2*update.shape[-1]:].index_select(0, rowmap.clamp_min(0))
    return residual + torch.where((rowmap >= 0)[:, None], update * gate, update)


def active_action_time(indexes, time):
    if isinstance(time, ActionTimeCondition):
        projected = (ActionTimeProjection(time.embedding, time.inverse, time.rowmap)
                     if time.inverse is not None else time.embedding)
        return indexes.index_select(0, time.rows), projected
    return indexes, time


def action_width(config):
    return int(getattr(config, "action_hidden_size", 0) or config.hidden_size)


def expert_config(config, mode):
    result = copy.copy(config)
    if mode == "act":
        result.hidden_size = action_width(config)
    return result


def pack_width(values, width):
    if values.shape[-1] == width:
        return values
    if values.shape[-1] > width:
        raise ValueError("Action hidden width exceeds the packed residual width")
    return F.pad(values, (0, width - values.shape[-1]))


class ActionTimeEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        if width % 2:
            raise ValueError("Action time embedding requires an even hidden width")
        self.width = width
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())

    def forward(self, timestep):
        fraction = torch.linspace(0, 1, self.width // 2, device=timestep.device, dtype=torch.float32)
        period = 4e-3 * (4.0 / 4e-3) ** fraction
        phase = timestep.float().reshape(-1, 1) * (2 * torch.pi / period)
        features = torch.cat((phase.sin(), phase.cos()), dim=-1)
        return self.mlp(features.to(self.mlp[0].weight.dtype))


class ActionAdaLN(nn.Module):
    """Conditional RMSNorm with zero-initialized scale/shift/residual gates."""
    def __init__(self, width, eps=1e-6, gated=True):
        super().__init__()
        self.width, self.eps, self.gated = width, eps, gated
        self.weight = nn.Parameter(torch.zeros((3 if gated else 2) * width, width))
        self.bias = nn.Parameter(torch.zeros((3 if gated else 2) * width))

    @torch.no_grad()
    def reset_parameters(self):
        self.weight.zero_()
        self.bias.zero_()

    def modulation(self, time):
        if time is None or os.environ.get("UAM_ACTION_SHARED_MODULATION", "1") != "1":
            return None
        use_compact = (
            (getattr(self, "compact_modulation", False)
             and os.environ.get("UAM_QWEN35_COMPACT_ADALN", "0") == "1")
            or os.environ.get("UAM_BAGEL_DENSE_ADALN", "0") == "1"
        )
        if self.training and use_compact and isinstance(time, ActionTimeProjection) and time.embedding.is_cuda:
            return CompactActionModulation(F.linear(time.embedding, self.weight, self.bias), time.inverse, time.rowmap)
        return project_action_time(time, self.weight, self.bias)

    def normalize(self, raw, norm, indexes, time, modulation=None, *, plus_one_weight=True):
        """ACT norm: ordinary weights apply only to condition rows."""
        if time is None or indexes is None or indexes.numel() == 0:
            return norm(raw)
        if isinstance(modulation, CompactActionModulation) and modulation.rowmap is not None:
            fn = _dense_adaptive if plus_one_weight else _dense_adaptive_standard
            return fn(raw, norm.weight, modulation.values, modulation.rowmap, self.eps)
        return self(norm(raw), raw, indexes, time, modulation)

    def gated_residual(self, residual, update, indexes, time, modulation=None):
        if not self.gated or time is None or indexes is None or indexes.numel() == 0:
            return residual + update
        if isinstance(modulation, CompactActionModulation) and modulation.rowmap is not None:
            return _dense_gated_residual(residual, update, modulation.values, modulation.rowmap)
        return residual + self.gate(update, indexes, time, modulation)

    def forward(self, normalized, raw, indexes, time, modulation=None):
        if time is None or indexes is None or indexes.numel() == 0:
            return normalized
        if isinstance(modulation, CompactActionModulation):
            return _compiled_compact_adaptive(normalized, raw, indexes, modulation.values,
                                              modulation.inverse, self.width, self.eps)
        projected = (project_action_time(time, self.weight[:2*self.width], self.bias[:2*self.width])
                     if modulation is None else modulation[..., :2*self.width])
        scale, shift = projected.chunk(2, -1)
        values = raw.index_select(0, indexes)[..., :self.width]
        adaptive = (_compiled_adaptive_values if values.is_cuda
                    and os.environ.get("UAM_ACTION_FUSED_NORM", "1") == "1" else _adaptive_values)
        values = adaptive(values, scale, shift, self.eps, normalized.dtype)
        return normalized.index_copy(0, indexes, pack_width(values.to(normalized.dtype), normalized.shape[-1]))

    def gate(self, update, indexes, time, modulation=None):
        if not self.gated or time is None or indexes is None or indexes.numel() == 0:
            return update
        if isinstance(modulation, CompactActionModulation):
            return _compiled_compact_gate(update, indexes, modulation.values, modulation.inverse, self.width)
        gate = (project_action_time(time, self.weight[2*self.width:], self.bias[2*self.width:])
                if modulation is None else modulation[..., 2*self.width:])
        values = update.index_select(0, indexes)[..., :self.width] * gate
        return update.index_copy(0, indexes, pack_width(values.to(update.dtype), update.shape[-1]))


def init_action_adaln(layer, config, final=False):
    if not getattr(config, "moe_act", True) or not getattr(config, "action_adaln", True):
        return
    if final:
        layer.action_final_adaln = ActionAdaLN(action_width(config), config.rms_norm_eps, gated=False)
    else:
        layer.action_attn_adaln = ActionAdaLN(action_width(config), config.rms_norm_eps)
        layer.action_mlp_adaln = ActionAdaLN(action_width(config), config.rms_norm_eps)
    if getattr(config, "model_type", None) in ("qwen3_5_mot", "uam_qwen35_text"):
        names = ("action_final_adaln",) if final else ("action_attn_adaln", "action_mlp_adaln")
        for name in names:
            getattr(layer, name).compact_modulation = True


def action_modulation(layer, name, time):
    module = getattr(layer, name, None)
    if module is None or time is None:
        return None
    if isinstance(time, ActionTimeCondition):
        time = (ActionTimeProjection(time.embedding, time.inverse, time.rowmap)
                if time.inverse is not None else time.embedding)
    return module.modulation(time)


def condition_action(layer, name, normalized, raw, indexes, time, modulation=None):
    module = getattr(layer, name, None)
    if module is None or indexes is None or time is None:
        return normalized
    indexes, time = active_action_time(indexes, time)
    return module(normalized, raw, indexes, time, modulation)


def gate_action(layer, name, update, indexes, time, modulation=None):
    module = getattr(layer, name, None)
    if module is None or indexes is None or time is None:
        return update
    indexes, time = active_action_time(indexes, time)
    return module.gate(update, indexes, time, modulation)


def action_mlp_input(layer, raw, indexes, action_indexes, time, modulation=None):
    values = raw[indexes]
    normalized = layer.post_attention_layernorm_moe_act(values)
    module = getattr(layer, "action_mlp_adaln", None)
    if module is None or time is None or action_indexes is None:
        return normalized
    action_indexes, time = active_action_time(action_indexes, time)
    lookup = indexes.new_full((raw.shape[0],), -1)
    lookup[indexes] = torch.arange(indexes.numel(), device=indexes.device)
    local = lookup[action_indexes]
    return module(normalized, values, local, time, modulation)
