# Copyright 2026
# SPDX-License-Identifier: Apache-2.0

"""Packed Qwen3.5 Gated DeltaNet Mixture-of-Transformers.

The GDN math, reference functions and fused-kernel call signatures follow
Hugging Face's official Qwen3.5/Qwen3Next modular implementation.  UAM
specific behavior is token-route selection plus an explicit isolated-noise
branch.  Visible GEN K/V information remains in the causal context, matching
the original UAM joint-attention visibility semantics as closely as a GDN
recurrent layer can.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Optional, Sequence, Tuple

from modeling.action_expert import expert_config, pack_width
import os
import torch
from .route_ops import route_select
import torch.nn.functional as F
from torch import nn

from .gdn_route_plan import GDNRoutePlan
from .hybrid_cache import GatedDeltaNetState, Qwen35HybridCache
from .routed_causal_conv import routed_causal_conv1d


@dataclass
class PackedGDNProjection:
    mixed_qkv: torch.Tensor
    z: torch.Tensor | tuple
    beta: torch.Tensor
    decay: torch.Tensor


@lru_cache(maxsize=1)
def _has_varlen_gdn_deps() -> bool:
    return (
        importlib.util.find_spec("causal_conv1d") is not None
        and importlib.util.find_spec("fla") is not None
    )


def _activation(name: str, value: torch.Tensor) -> torch.Tensor:
    if name == "silu":
        return F.silu(value)
    if name == "gelu":
        return F.gelu(value)
    raise ValueError(f"unsupported GDN activation: {name}")


def _l2norm(value: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return value * torch.rsqrt((value * value).sum(dim=-1, keepdim=True) + eps)


_EXTERNAL_KERNEL_PATHS = {
    "causal_conv1d_fn": ("causal_conv1d", "causal_conv1d_fn"),
    "causal_conv1d_update": ("causal_conv1d", "causal_conv1d_update"),
    "chunk_gated_delta_rule": (
        "fla",
        "ops.gated_delta_rule.chunk_gated_delta_rule",
    ),
    "fused_recurrent_gated_delta_rule": (
        "fla",
        "ops.gated_delta_rule.fused_recurrent_gated_delta_rule",
    ),
}


@lru_cache(maxsize=None)
def _resolve_external_kernel(name: str):
    """Resolve the same original-package fallbacks used by Transformers."""

    package, attribute_path = _EXTERNAL_KERNEL_PATHS[name]
    try:
        value = importlib.import_module(package)
        for attribute in attribute_path.split("."):
            value = getattr(value, attribute)
        return value
    except Exception:
        return None


def _call_supported(function, *args, **kwargs):
    """Match HF's decorator: discard kwargs unsupported by an external kernel."""

    applicable = inspect.signature(function).parameters
    return function(*args, **{key: value for key, value in kwargs.items() if key in applicable})


def get_gdn_kernel_status() -> Dict[str, bool]:
    """Return availability of the four official optional kernel entry points."""

    return {
        name: _resolve_external_kernel(name) is not None
        for name in _EXTERNAL_KERNEL_PATHS
    }


def causal_conv1d_update_torch(
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
) -> torch.Tensor:
    """Official Qwen3Next torch fallback for cached causal convolution."""

    _, hidden_size, seq_len = hidden_states.shape
    state_len = conv_state.shape[-1]
    hidden_states_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    conv_state.copy_(hidden_states_new[:, :, -state_len:])
    output = F.conv1d(
        hidden_states_new,
        weight.unsqueeze(1),
        bias,
        padding=0,
        groups=hidden_size,
    )
    output = output[:, :, -seq_len:]
    if activation is not None:
        output = _activation(activation, output)
    return output.to(hidden_states.dtype)


def causal_conv1d_fn_torch(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
    **kwargs,
) -> torch.Tensor:
    """Official Qwen3Next torch fallback for causal convolution prefill."""

    _, hidden_size, seq_len = hidden_states.shape
    padding = weight.shape[-1] - 1
    output = F.conv1d(
        hidden_states.to(weight.dtype),
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=padding,
        groups=hidden_size,
    )[:, :, :seq_len]
    if activation is not None:
        output = _activation(activation, output)
    return output.to(hidden_states.dtype)


def torch_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Official chunked PyTorch gated-delta-rule fallback."""

    initial_dtype = query.dtype
    batch_size, sequence_length, _, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
    padded_output_shape = (batch_size, num_v_heads, -1, v_head_dim)
    decay = g

    query, key, value, beta, decay = [
        tensor.transpose(1, 2).to(
            torch.float32, memory_format=torch.contiguous_format
        )
        for tensor in (query, key, value, beta, decay)
    ]
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, eps=1e-6)
        key = _l2norm(key, eps=1e-6)
    query = query * (query.shape[-1] ** -0.5)

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query, key, value = (
        F.pad(tensor, (0, 0, 0, pad_size)) for tensor in (query, key, value)
    )
    beta, decay = (F.pad(tensor, (0, pad_size)) for tensor in (beta, decay))
    total_sequence_length = sequence_length + pad_size
    num_chunks = total_sequence_length // chunk_size

    value_beta = value * beta.unsqueeze(-1)
    key_beta = key * beta.unsqueeze(-1)
    query, key, key_beta, value_beta = [
        tensor.reshape(
            tensor.shape[0], tensor.shape[1], -1, chunk_size, tensor.shape[-1]
        )
        for tensor in (query, key, key_beta, value_beta)
    ]
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)

    upper_mask = torch.ones(
        chunk_size, chunk_size, dtype=torch.bool, device=query.device
    ).triu(1)
    cumulative_decay = decay.cumsum(dim=3)
    pairwise_decay = cumulative_decay.unsqueeze(4) - cumulative_decay.unsqueeze(3)
    pairwise_decay = pairwise_decay.masked_fill(upper_mask, float("-inf")).exp()

    transform_system = (key_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attention = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_key_beta = key_beta * cumulative_decay.exp().unsqueeze(-1)
    # Solve both triangular systems sharing `transform_system` in one cuBLAS call.
    solved = torch.linalg.solve_triangular(
        transform_system,
        torch.cat((value_beta, decayed_key_beta), dim=-1),
        upper=False,
        unitriangular=True,
    )
    new_values, key_cumulative_decay = solved.split((v_head_dim, k_head_dim), dim=-1)

    if initial_state is None:
        last_recurrent_state = torch.zeros(
            recurrent_state_shape,
            dtype=new_values.dtype,
            device=new_values.device,
        )
    else:
        last_recurrent_state = initial_state.to(new_values)

    query = query * cumulative_decay.exp().unsqueeze(-1)
    need_state_update = output_final_state or num_chunks > 1
    if need_state_update:
        key = key * (
            cumulative_decay[..., -1:] - cumulative_decay
        ).exp().unsqueeze(-1)
        chunk_decay = cumulative_decay[..., -1].exp()[..., None, None]

    if num_chunks == 1 and not output_final_state:
        value_new = (
            new_values[:, :, 0]
            - key_cumulative_decay[:, :, 0] @ last_recurrent_state
        )
        core_attention_output = (
            query[:, :, 0] @ last_recurrent_state
            + intra_chunk_attention[:, :, 0] @ value_new
        )
        final_state = None
        core_attention_output = core_attention_output[:, :, :sequence_length]
        core_attention_output = core_attention_output.transpose(1, 2).to(
            initial_dtype, memory_format=torch.contiguous_format
        )
        return core_attention_output, final_state

    core_attention_output = torch.zeros_like(new_values)
    for chunk_idx in range(num_chunks):
        value_new = (
            new_values[:, :, chunk_idx]
            - key_cumulative_decay[:, :, chunk_idx] @ last_recurrent_state
        )
        inter_chunk_attention = query[:, :, chunk_idx] @ last_recurrent_state
        core_attention_output[:, :, chunk_idx] = (
            inter_chunk_attention
            + intra_chunk_attention[:, :, chunk_idx] @ value_new
        )
        if output_final_state or chunk_idx + 1 < num_chunks:
            last_recurrent_state = (
                last_recurrent_state * chunk_decay[:, :, chunk_idx]
                + key[:, :, chunk_idx].transpose(-1, -2) @ value_new
            )

    final_state = last_recurrent_state if output_final_state else None
    core_attention_output = core_attention_output.reshape(padded_output_shape)
    core_attention_output = core_attention_output[:, :, :sequence_length]
    core_attention_output = core_attention_output.transpose(1, 2).to(
        initial_dtype, memory_format=torch.contiguous_format
    )
    return core_attention_output, final_state


def torch_recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Official recurrent PyTorch gated-delta-rule fallback."""

    initial_dtype = query.dtype
    batch_size, sequence_length, _, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    decay = g
    query, key, value, beta, decay = [
        tensor.transpose(1, 2).to(
            torch.float32, memory_format=torch.contiguous_format
        )
        for tensor in (query, key, value, beta, decay)
    ]
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, eps=1e-6)
        key = _l2norm(key, eps=1e-6)
    query = query / (query.shape[-1] ** 0.5)

    if initial_state is None:
        last_recurrent_state = torch.zeros(
            batch_size,
            num_v_heads,
            k_head_dim,
            v_head_dim,
            dtype=value.dtype,
            device=value.device,
        )
    else:
        last_recurrent_state = initial_state.to(value)
    core_attention_output = torch.zeros_like(value)
    for token_idx in range(sequence_length):
        query_t = query[:, :, token_idx]
        key_t = key[:, :, token_idx]
        value_t = value[:, :, token_idx]
        last_recurrent_state = last_recurrent_state * decay[
            :, :, token_idx
        ].exp()[..., None, None]
        beta_t = beta[:, :, token_idx].unsqueeze(-1)
        predicted_value = (
            last_recurrent_state * key_t.unsqueeze(-1)
        ).sum(dim=-2)
        delta = (value_t - predicted_value) * beta_t
        last_recurrent_state = (
            last_recurrent_state + key_t.unsqueeze(-1) * delta.unsqueeze(-2)
        )
        core_attention_output[:, :, token_idx] = (
            last_recurrent_state * query_t.unsqueeze(-1)
        ).sum(dim=-2)

    final_state = last_recurrent_state if output_final_state else None
    core_attention_output = core_attention_output.transpose(1, 2).contiguous().to(
        initial_dtype
    )
    return core_attention_output, final_state


class Qwen3_5RMSNormGated(nn.Module):
    """Vendored official Qwen3.5 norm-before-SiLU output gate."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if self.training and hidden_states.is_cuda and getattr(self, 'train_fused_norm', False):
            from .training_kernels import compiled_gated_norm
            return compiled_gated_norm(hidden_states, gate, self.weight, self.variance_epsilon)
        input_dtype = hidden_states.dtype
        states_fp32 = hidden_states.float()
        variance = states_fp32.pow(2).mean(-1, keepdim=True)
        normalized = states_fp32 * torch.rsqrt(variance + self.variance_epsilon)
        normalized = self.weight * normalized.to(input_dtype)
        return (normalized * F.silu(gate.float())).to(input_dtype)


Qwen35RMSNormGated = Qwen3_5RMSNormGated


def apply_mask_to_padding_states(
    hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor]
) -> torch.Tensor:
    # The native UND/GDN entry point is batched [B,S,H], not packed [S,H].
    # Match the official broadcast, including B>1 and single-token queries.
    if hidden_states.ndim == 3:
        if not isinstance(attention_mask, torch.Tensor):
            return hidden_states
        if attention_mask.ndim == 1 and hidden_states.shape[0] == 1:
            attention_mask = attention_mask.unsqueeze(0)
        if attention_mask.ndim == 2 and attention_mask.shape == hidden_states.shape[:2]:
            return (hidden_states * attention_mask.to(hidden_states.device)[..., None]).to(hidden_states.dtype)
        return hidden_states
    # ``forward_packed`` gives full-attention layers a per-sample dense graph;
    # the recurrent GDN has no query/key graph and only needs a 1-D padding
    # mask.  A list/dense graph therefore must not be broadcast into the
    # recurrent state (the original UAM inference path supplies no padding
    # here).  Keep the tensor path for genuine padding masks.
    if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2:
        # A [1,S] mask is the only meaningful flattened single-sample case.
        if attention_mask.shape[0] == 1:
            attention_mask = attention_mask[0]
        else:
            return hidden_states
    if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 1:
        if attention_mask.numel() != hidden_states.shape[0]:
            return hidden_states
        dtype = hidden_states.dtype
        hidden_states = (hidden_states * attention_mask[:, None]).to(dtype)
    return hidden_states


class Qwen3_5GatedDeltaNet(nn.Module):
    """Official Qwen3.5 GDN parameters and math with local kernel compatibility."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.activation = config.hidden_act
        self.kernel_backend = config.gdn_kernel_backend
        self.chunk_size = config.gdn_chunk_size
        self.last_kernel_backend = {"conv": None, "delta_rule": None}

        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )
        self.in_proj_qkv = nn.Linear(
            self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False
        )
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads))
        self.norm = Qwen3_5RMSNormGated(
            self.head_v_dim, eps=config.rms_norm_eps
        )
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.reset_parameters(config.initializer_range)

    @torch.no_grad()
    def reset_parameters(self, initializer_range: float = 0.02) -> None:
        for module in (
            self.in_proj_qkv,
            self.in_proj_z,
            self.in_proj_b,
            self.in_proj_a,
            self.out_proj,
        ):
            nn.init.normal_(module.weight, mean=0.0, std=initializer_range)
        nn.init.normal_(self.conv1d.weight, mean=0.0, std=initializer_range)
        nn.init.ones_(self.dt_bias)
        self.A_log.copy_(torch.empty_like(self.A_log).uniform_(0.01, 16).log_())
        nn.init.ones_(self.norm.weight)

    def _external_kernel(
        self,
        name: str,
        reference: torch.Tensor,
        required: bool = False,
    ):
        if self.kernel_backend == "torch":
            return None
        if not reference.is_cuda:
            if required and self.kernel_backend == "fla":
                raise RuntimeError("FLA kernels require CUDA tensors")
            return None
        function = _resolve_external_kernel(name)
        if function is None and required and self.kernel_backend == "fla":
            raise ImportError(
                "gdn_kernel_backend='fla' requires flash-linear-attention; "
                "install the 'flash-linear-attention' package"
            )
        return function

    def _causal_conv(
        self,
        mixed_qkv: torch.Tensor,
        conv_state: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Official prefill/update split with a K-token convolution state."""

        seq_len = mixed_qkv.shape[-1]
        use_precomputed_state = conv_state is not None
        weight = self.conv1d.weight.squeeze(1)
        if use_precomputed_state:
            expected = (*mixed_qkv.shape[:2], self.conv_kernel_size)
            if tuple(conv_state.shape) != expected:
                raise ValueError(
                    f"invalid convolution state {tuple(conv_state.shape)}; "
                    f"expected {expected}"
                )
            # Never mutate a parent/context cache through a view.  The official
            # update kernel is in-place, so MoT branches must own this clone.
            next_conv_state = conv_state.clone()
        else:
            next_conv_state = None

        if use_precomputed_state and seq_len == 1:
            function = self._external_kernel(
                "causal_conv1d_update", mixed_qkv, required=False
            )
            if function is None:
                function = causal_conv1d_update_torch
                backend = "torch"
            else:
                backend = "causal_conv1d"
            output = _call_supported(
                function,
                mixed_qkv,
                next_conv_state,
                weight,
                self.conv1d.bias,
                self.activation,
            )
        else:
            if next_conv_state is None:
                full_conv_states = mixed_qkv
                if full_conv_states.shape[-1] < self.conv_kernel_size:
                    full_conv_states = F.pad(
                        full_conv_states,
                        (self.conv_kernel_size - full_conv_states.shape[-1], 0),
                    )
            else:
                full_conv_states = torch.cat(
                    (next_conv_state, mixed_qkv), dim=-1
                )
            next_conv_state = full_conv_states[
                :, :, -self.conv_kernel_size :
            ].clone()
            function = self._external_kernel(
                "causal_conv1d_fn", mixed_qkv, required=False
            )
            if function is None:
                function = causal_conv1d_fn_torch
                backend = "torch"
            else:
                backend = "causal_conv1d"
            output = _call_supported(
                function,
                full_conv_states,
                weight,
                self.conv1d.bias,
                activation=self.activation,
            )[:, :, -seq_len:]
        self.last_kernel_backend["conv"] = backend
        return output, next_conv_state

    def _delta_rule(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
        initial_state: Optional[torch.Tensor],
        output_final_state: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # FLA's fused recurrent kernel is intentionally inference-only: its
        # autograd function raises NotImplementedError.  Packed MoT training
        # frequently creates one-token runs at route boundaries, so keep those
        # runs on FLA's differentiable chunk kernel whenever grad is enabled.
        use_recurrent = (
            initial_state is not None
            and query.shape[1] == 1
            and not torch.is_grad_enabled()
        )
        if use_recurrent:
            kernel_name = "fused_recurrent_gated_delta_rule"
            torch_function = torch_recurrent_gated_delta_rule
        else:
            kernel_name = "chunk_gated_delta_rule"
            torch_function = torch_chunk_gated_delta_rule
        function = self._external_kernel(kernel_name, query, required=True)
        if function is None:
            function = torch_function
            backend = "torch_recurrent" if use_recurrent else "torch_chunk"
        else:
            backend = "fla_recurrent" if use_recurrent else "fla_chunk"
        output, final_state = _call_supported(
            function,
            query,
            key,
            value,
            g=decay,
            beta=beta,
            chunk_size=self.chunk_size,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=None,
        )
        self.last_kernel_backend["delta_rule"] = backend
        return output, final_state

    def project_inputs(self, hidden_states: torch.Tensor) -> PackedGDNProjection:
        """Run the official expert projections before causal convolution."""

        if hidden_states.shape[-1] != self.hidden_size:
            hidden_states = hidden_states[..., :self.hidden_size]
        leading_shape = hidden_states.shape[:-1]
        mixed_qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states).reshape(
            *leading_shape, self.num_v_heads, self.head_v_dim
        )
        beta = self.in_proj_b(hidden_states).sigmoid()
        decay = -self.A_log.float().exp() * F.softplus(
            self.in_proj_a(hidden_states).float() + self.dt_bias
        )
        return PackedGDNProjection(mixed_qkv, z, beta, decay)

    def finish_output(
        self,
        core_output: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the official gated RMSNorm and output projection."""

        gated = self.norm(
            core_output.reshape(-1, self.head_v_dim),
            z.reshape(-1, self.head_v_dim),
        ).reshape(*core_output.shape[:-2], self.value_dim)
        return self.out_proj(gated)

    def forward_segment(
        self,
        hidden_states: torch.Tensor,
        state: Optional[GatedDeltaNetState] = None,
        return_state: bool = True,
    ) -> Tuple[torch.Tensor, Optional[GatedDeltaNetState]]:
        """Process one causal segment with an optional parent state."""

        squeeze_batch = hidden_states.ndim == 2
        if squeeze_batch:
            hidden_states = hidden_states.unsqueeze(0)
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must have shape [S,H] or [B,S,H]")

        state = state or GatedDeltaNetState()
        batch_size, seq_len, _ = hidden_states.shape
        if seq_len == 0:
            return (
                hidden_states.squeeze(0) if squeeze_batch else hidden_states,
                state.clone() if return_state else None,
            )

        projection = self.project_inputs(hidden_states)
        mixed_qkv = projection.mixed_qkv.transpose(1, 2)
        mixed_qkv, next_conv_state = self._causal_conv(
            mixed_qkv, state.conv_state
        )
        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(
            mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        query = query.reshape(
            batch_size, seq_len, self.num_k_heads, self.head_k_dim
        )
        key = key.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.reshape(
            batch_size, seq_len, self.num_v_heads, self.head_v_dim
        )
        z = projection.z
        beta = projection.beta
        decay = projection.decay

        repeats = self.num_v_heads // self.num_k_heads
        if repeats > 1:
            query = query.repeat_interleave(repeats, dim=2)
            key = key.repeat_interleave(repeats, dim=2)
        # FLA's recurrent implementation is allowed to update its initial
        # state in-place.  A cached state can be a view into a persistent
        # context (and a visible run may later be rejected/not committed), so
        # always give the kernel an owned clone.  ``clone`` is differentiable;
        # this preserves gradient flow through a non-detached denoise fork.
        initial_recurrent_state = (
            None
            if state.recurrent_state is None
            else state.recurrent_state.clone()
        )
        core_output, next_recurrent_state = self._delta_rule(
            query,
            key,
            value,
            decay,
            beta,
            initial_recurrent_state,
            output_final_state=return_state,
        )
        output = self.finish_output(core_output, z)
        next_state = (
            GatedDeltaNetState(next_conv_state, next_recurrent_state)
            if return_state
            else None
        )
        if squeeze_batch:
            output = output.squeeze(0)
        return output, next_state

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_params: Optional[Qwen35HybridCache] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Official batched GDN forward; cache storage is the isolated UAM shim."""

        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        state = (
            cache_params.get_gdn_state(self.layer_idx)
            if cache_params is not None
            else GatedDeltaNetState()
        )
        output, final_state = self.forward_segment(
            hidden_states,
            state,
            return_state=cache_params is not None,
        )
        if cache_params is not None:
            cache_params.set_gdn_state(self.layer_idx, final_state)
        return output


class Qwen35GatedDeltaNetExpert(Qwen3_5GatedDeltaNet):
    """Official GDN used as one complete UND/GEN/ACT expert."""


def _empty_indexes(reference: torch.Tensor) -> torch.Tensor:
    return torch.empty(0, dtype=torch.long, device=reference.device)


def _normalize_indexes(
    indexes: Optional[torch.Tensor], reference: torch.Tensor
) -> torch.Tensor:
    if indexes is None:
        return _empty_indexes(reference)
    return indexes.to(device=reference.device, dtype=torch.long).flatten()


def _stack_states(states: Sequence[GatedDeltaNetState]) -> GatedDeltaNetState:
    if not states:
        return GatedDeltaNetState()
    conv_values = [state.conv_state for state in states]
    recurrent_values = [state.recurrent_state for state in states]
    if any(value is None for value in conv_values + recurrent_values):
        if all(value is None for value in conv_values + recurrent_values):
            return GatedDeltaNetState()
        raise ValueError("cannot batch a mixture of initialized and empty GDN states")
    return GatedDeltaNetState(
        conv_state=torch.cat(conv_values, dim=0),  # type: ignore[arg-type]
        recurrent_state=torch.cat(recurrent_values, dim=0),  # type: ignore[arg-type]
    )


def _stack_context_states(
    states: Sequence[Dict[str, GatedDeltaNetState]],
    modalities: Sequence[str],
) -> Dict[str, GatedDeltaNetState]:
    """Stack the canonical per-sample state into the compatibility container."""

    return {
        mode: _stack_states([sample_states[mode] for sample_states in states])
        for mode in modalities
    }


class PackedGatedDeltaNetMoT(nn.Module):
    """Route complete GDN experts over a causal, packed graph.

    Tokens are processed in their *physical packed order*, never grouped by
    route.  A visible token (UND, visible GEN, or ACT) uses its selected full
    expert and advances one layer-level causal state.  This is the GDN
    analogue of original UAM's joint attention: a later query can consume a
    preceding GEN token's compressed K/V information.

    ``packed_noise_token_indexes`` identifies every token in a UAM ``noise``
    split (normally UND delimiter + GEN target + UND delimiter).  The complete
    split forks the context, while every token still uses its own route expert.
    The branch outputs are returned but its final state is not committed;
    later visible tokens resume from the pre-noise context.
    """

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.modalities = tuple(config.modalities)
        self.execution_backend = config.gdn_packed_execution_backend
        self.routed_conv_backend = config.gdn_routed_conv_backend
        # MOT_CHANGE_1: each route owns an entire official GDN, including all
        # input projections, convolution, delta-rule parameters, gate and O.
        self.experts = nn.ModuleDict(
            {
                mode: Qwen35GatedDeltaNetExpert(expert_config(config, mode), layer_idx)
                for mode in self.modalities
            }
        )
        self.last_kernel_stats = {
            "route_run_count": 0,
            "routed_conv_calls": 0,
            "fla_chunk_calls": 0,
            "fla_recurrent_calls": 0,
        }

    @torch.no_grad()
    def copy_und_to_branches(self) -> None:
        source = self.experts["und"].state_dict()
        self.experts["act"].load_state_dict(source)

    def _project_routes(
        self,
        packed_sequence: torch.Tensor,
        route_ids: torch.Tensor,
        route_indexes: Optional[Sequence[torch.Tensor]] = None,
    ) -> PackedGDNProjection:
        """Project each nonempty route once and restore physical token order."""

        if isinstance(packed_sequence, tuple):
            from .routed_hidden import merge_partition
            active = [i for i, idx in enumerate(route_indexes) if idx.numel()]
            indexes = tuple(route_indexes[i] for i in active)
            projected = {i: self.experts[("und", "gen", "act")[i]].project_inputs(packed_sequence[i])
                         for i in active}
            # Gates are consumed by the same expert after the scan. Keep them local.
            fields = {name: merge_partition([getattr(projected[i], name) for i in active], indexes)
                      for name in ("mixed_qkv", "beta", "decay")}
            gates = tuple(projected[i].z if i in projected else None for i in range(3))
            return PackedGDNProjection(fields["mixed_qkv"], gates, fields["beta"], fields["decay"])

        if self.training and route_indexes is not None and os.environ.get("UAM_QWEN35_ROUTED_PROJECTIONS", "1") == "1":
            from .routed_hidden import split_routes, merge_partition
            active = [(mode, idx) for mode, idx in zip(("und", "gen", "act"), route_indexes) if idx.numel()]
            indexes = tuple(idx for _, idx in active)
            inputs = split_routes(packed_sequence, indexes, [self.experts[mode].hidden_size for mode, _ in active])
            projected = [self.experts[mode].project_inputs(value) for (mode, _), value in zip(active, inputs)]
            return PackedGDNProjection(*(merge_partition([getattr(value, name) for value in projected], indexes)
                for name in ("mixed_qkv", "z", "beta", "decay")))

        reference = self.experts["und"]
        total_tokens = packed_sequence.shape[0]
        if not self.training and getattr(self, "skip_unused_states", False) and route_indexes is not None:
            for route_id, mode in ((0, "und"), (2, "act")):
                if route_indexes[route_id].numel() == total_tokens:
                    return self.experts[mode].project_inputs(packed_sequence)
        mixed_qkv = packed_sequence.new_empty(total_tokens, reference.conv_dim)
        z = packed_sequence.new_empty(
            total_tokens, reference.num_v_heads, reference.head_v_dim
        )
        beta = packed_sequence.new_empty(total_tokens, reference.num_v_heads)
        decay = torch.empty(
            total_tokens,
            reference.num_v_heads,
            dtype=torch.float32,
            device=packed_sequence.device,
        )
        for route_id, mode in enumerate(("und", "gen", "act")):
            indexes = (
                torch.nonzero(route_ids == route_id, as_tuple=False).flatten()
                if route_indexes is None
                else route_indexes[route_id]
            )
            if indexes.numel() == 0:
                continue
            projected = self.experts[mode].project_inputs(
                route_select(packed_sequence, indexes, self.training and getattr(self, 'train_unique_routes', False))
            )
            mixed_qkv.index_copy_(0, indexes, projected.mixed_qkv)
            z.index_copy_(0, indexes, projected.z)
            beta.index_copy_(0, indexes, projected.beta)
            decay.index_copy_(0, indexes, projected.decay)
        return PackedGDNProjection(mixed_qkv, z, beta, decay)

    def _finish_routes(
        self,
        core_output: torch.Tensor,
        projection: PackedGDNProjection,
        route_ids: torch.Tensor,
        route_indexes: Optional[Sequence[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Apply each route's gated norm/output projection once."""

        if isinstance(projection.z, tuple):
            from .routed_hidden import split_partition
            active = [i for i, idx in enumerate(route_indexes) if idx.numel()]
            cores = split_partition(core_output, tuple(route_indexes[i] for i in active))
            values = {i: self.experts[("und", "gen", "act")[i]].finish_output(core, projection.z[i])
                      for i, core in zip(active, cores)}
            return tuple(values[i] if i in values else core_output.new_empty(
                0, self.experts[mode if mode in self.experts else "und"].hidden_size)
                         for i, mode in enumerate(("und", "gen", "act")))

        if not self.training and getattr(self, "skip_unused_states", False) and route_indexes is not None:
            for route_id, mode in ((0, "und"), (2, "act")):
                if route_indexes[route_id].numel() == core_output.shape[0]:
                    return pack_width(self.experts[mode].finish_output(core_output, projection.z), self.experts["und"].hidden_size)
        if self.training and route_indexes is not None and os.environ.get("UAM_QWEN35_ROUTED_PROJECTIONS", "1") == "1":
            from .routed_hidden import split_partition, merge_routes
            active = [(mode, idx) for mode, idx in zip(("und", "gen", "act"), route_indexes) if idx.numel()]
            indexes = tuple(idx for _, idx in active)
            cores, gates = split_partition(core_output, indexes), split_partition(projection.z, indexes)
            values = [self.experts[mode].finish_output(core, gate)
                for (mode, _), core, gate in zip(active, cores, gates)]
            return merge_routes(values, indexes, self.experts["und"].hidden_size)
        output = core_output.new_empty(core_output.shape[0], self.experts["und"].hidden_size)
        for route_id, mode in enumerate(("und", "gen", "act")):
            indexes = (
                torch.nonzero(route_ids == route_id, as_tuple=False).flatten()
                if route_indexes is None
                else route_indexes[route_id]
            )
            if indexes.numel() == 0:
                continue
            route_output = self.experts[mode].finish_output(
                route_select(core_output, indexes, self.training and getattr(self, 'train_unique_routes', False)),
                route_select(projection.z, indexes, self.training and getattr(self, 'train_unique_routes', False)),
            )
            output.index_copy_(0, indexes, pack_width(route_output, output.shape[-1]))
        return output

    def _validate_partition(
        self, total_tokens: int, route_indexes: Dict[str, torch.Tensor]
    ) -> None:
        counts = torch.zeros(
            total_tokens,
            dtype=torch.int16,
            device=next(iter(route_indexes.values())).device,
        )
        for indexes in route_indexes.values():
            if indexes.numel() and (
                indexes.min().item() < 0 or indexes.max().item() >= total_tokens
            ):
                raise IndexError("MoT route index is outside the packed sequence")
            counts.index_add_(0, indexes, torch.ones_like(indexes, dtype=counts.dtype))
        if not torch.all(counts == 1):
            raise ValueError("every packed token must belong to exactly one MoT expert")

    def _forward_route_runs(
        self,
        packed_sequence: torch.Tensor,
        sample_lens: Sequence[int],
        packed_und_token_indexes: torch.Tensor,
        packed_gen_token_indexes: Optional[torch.Tensor] = None,
        packed_noise_token_indexes: Optional[torch.Tensor] = None,
        packed_gen_noise_token_indexes: Optional[torch.Tensor] = None,
        packed_act_token_indexes: Optional[torch.Tensor] = None,
        packed_act_condition_indexes: Optional[torch.Tensor] = None,
        cache: Optional[Qwen35HybridCache] = None,
        update_context_cache: bool = False,
        raw_packed_sequence: Optional[torch.Tensor] = None,
        route_input_layernorm: Optional[nn.ModuleDict] = None,
    ) -> torch.Tensor:
        if packed_sequence.ndim != 2:
            raise ValueError("packed_sequence must have shape [total_tokens, hidden]")
        if sum(int(length) for length in sample_lens) != packed_sequence.shape[0]:
            raise ValueError("sum(sample_lens) must equal the packed token count")
        # These two keyword arguments were accepted by an earlier isolated
        # implementation that replayed UND through every branch.  They remain
        # accepted for checkpoint/API compatibility, but are deliberately not
        # used: original UAM routes each token once, and a visible GEN token
        # must update the shared causal state rather than trigger replay.

        route_indexes = {
            "und": _normalize_indexes(packed_und_token_indexes, packed_sequence),
            "gen": _normalize_indexes(packed_gen_token_indexes, packed_sequence),
            "act": _normalize_indexes(packed_act_token_indexes, packed_sequence),
        }
        if packed_noise_token_indexes is None:
            packed_noise_token_indexes = packed_gen_noise_token_indexes
        elif packed_gen_noise_token_indexes is not None:
            new_indexes = _normalize_indexes(
                packed_noise_token_indexes, packed_sequence
            )
            legacy_indexes = _normalize_indexes(
                packed_gen_noise_token_indexes, packed_sequence
            )
            if not torch.equal(new_indexes.sort().values, legacy_indexes.sort().values):
                raise ValueError(
                    "packed_noise_token_indexes and the legacy "
                    "packed_gen_noise_token_indexes alias disagree"
                )
        noise_indexes = _normalize_indexes(
            packed_noise_token_indexes, packed_sequence
        )
        condition_indexes = _normalize_indexes(
            packed_act_condition_indexes, packed_sequence
        )
        if condition_indexes.numel():
            route_indexes["act"] = torch.cat(
                (route_indexes["act"], condition_indexes)
            ).sort().values
        self._validate_partition(packed_sequence.shape[0], route_indexes)
        if update_context_cache and noise_indexes.numel():
            raise ValueError(
                "a packed sequence containing a UAM noise branch cannot update "
                "the persistent GDN context cache"
            )

        cached_states = (
            cache.get_gdn_context_states(self.layer_idx) if cache is not None else None
        )
        if cached_states is not None:
            # The official Qwen3.5 GDN has one layer-level recurrent state.  In
            # the MoT cache, ``und`` is the canonical state; the other entries
            # are retained only for compatibility with the earlier cache API.
            canonical = cached_states["und"]
            if canonical.conv_state is not None and canonical.conv_state.shape[0] != len(sample_lens):
                raise ValueError(
                    "cached GDN state batch size does not match sample_lens"
                )

        # A dense route id array turns arbitrary interleaving into contiguous
        # causal runs without changing the caller's packed tensor layout.
        route_ids = torch.full(
            (packed_sequence.shape[0],), -1, dtype=torch.int8, device=packed_sequence.device
        )
        for route_id, mode in enumerate(("und", "gen", "act")):
            route_ids.index_fill_(0, route_indexes[mode], route_id)
        if torch.any(route_ids < 0):  # defensive; partition validation catches this too
            raise ValueError("every packed token must have a MoT route")
        mode_by_id = ("und", "gen", "act")
        noise_flags = torch.zeros(
            packed_sequence.shape[0], dtype=torch.bool, device=packed_sequence.device
        )
        if noise_indexes.numel():
            noise_flags.index_fill_(0, noise_indexes, True)

        output = torch.zeros_like(packed_sequence)
        all_context_states = []
        sample_start = 0
        for sample_idx, sample_len in enumerate(sample_lens):
            sample_end = sample_start + int(sample_len)
            if cached_states is not None:
                cached = cached_states["und"]
                context_state = (
                    cached.batch_slice(sample_idx)
                    if cached.conv_state is not None
                    else GatedDeltaNetState()
                )
            else:
                context_state = GatedDeltaNetState()

            # Only the explicit UAM noise split is ephemeral.  The branch is
            # tied to a context epoch so it cannot survive a later visible run.
            noise_branch: Optional[GatedDeltaNetState] = None
            noise_branch_epoch = -1
            context_epoch = 0

            local_route_ids = route_ids[sample_start:sample_end].tolist()
            run_start = 0
            while run_start < len(local_route_ids):
                route_id = local_route_ids[run_start]
                run_end = run_start + 1
                while (
                    run_end < len(local_route_ids)
                    and local_route_ids[run_end] == route_id
                    and bool(
                        noise_flags[sample_start + run_end].item()
                        == noise_flags[sample_start + run_start].item()
                    )
                ):
                    run_end += 1
                mode = mode_by_id[route_id]
                local_indexes = torch.arange(
                    sample_start + run_start,
                    sample_start + run_end,
                    dtype=torch.long,
                    device=packed_sequence.device,
                )
                is_noise = bool(noise_flags[local_indexes].all().item())
                run_indexes = torch.arange(
                    sample_start + run_start,
                    sample_start + run_end,
                    dtype=torch.long,
                    device=packed_sequence.device,
                )
                run_hidden = packed_sequence.index_select(0, run_indexes)

                if is_noise:
                    if noise_branch_epoch != context_epoch:
                        noise_branch = context_state.clone()
                        noise_branch_epoch = context_epoch
                    branch_output, noise_branch = self.experts[mode].forward_segment(
                        run_hidden,
                        noise_branch,
                        return_state=True,
                    )
                    output.index_copy_(0, run_indexes, pack_width(branch_output, output.shape[-1]))
                else:
                    run_output, context_state = self.experts[mode].forward_segment(
                        run_hidden,
                        context_state,
                        return_state=True,
                    )
                    output.index_copy_(0, run_indexes, run_output)
                    context_epoch += 1
                    noise_branch = None
                    noise_branch_epoch = -1
                run_start = run_end

            # Keep the old three-entry cache shape, but all entries now refer
            # to the one official layer-level context state.  This avoids
            # accidentally treating route-specific replay states as UAM KV.
            all_context_states.append(
                {mode: context_state.clone() for mode in self.modalities}
            )
            sample_start = sample_end

        if update_context_cache:
            if cache is None:
                raise ValueError("update_context_cache=True requires a cache")
            cache.set_gdn_context_states(
                self.layer_idx,
                _stack_context_states(all_context_states, self.modalities),
            )
        return output

    @staticmethod
    def _slice_projection(
        projection: PackedGDNProjection,
        start: int,
        end: int,
    ) -> PackedGDNProjection:
        return PackedGDNProjection(
            projection.mixed_qkv[start:end],
            projection.z[start:end],
            projection.beta[start:end],
            projection.decay[start:end],
        )

    def _run_projected_batch(
        self,
        projections: Sequence[PackedGDNProjection],
        route_ids: Sequence[torch.Tensor],
        states: Sequence[GatedDeltaNetState],
        conv_backend: str,
        active_routes: tuple[int, ...],
    ) -> tuple[torch.Tensor, list[GatedDeltaNetState]]:
        """Advance equal-length independent state-flow segments together."""

        expert = self.experts["und"]
        projection = PackedGDNProjection(
            mixed_qkv=torch.stack(
                [value.mixed_qkv for value in projections], dim=0
            ),
            z=torch.stack([value.z for value in projections], dim=0),
            beta=torch.stack([value.beta for value in projections], dim=0),
            decay=torch.stack([value.decay for value in projections], dim=0),
        )
        state = _stack_states(states)
        mixed_qkv, next_conv_state = routed_causal_conv1d(
            projection.mixed_qkv,
            torch.stack(
                [(value == 2).to(dtype=torch.long) for value in route_ids], dim=0
            ),
            torch.stack(
                [
                    (
                        self.experts[mode].conv1d.weight.squeeze(1)
                        if route_id in active_routes
                        else self.experts[mode].conv1d.weight.squeeze(1).detach()
                    )
                    for route_id, mode in ((0, "und"), (2, "act"))
                ],
                dim=0,
            ),
            initial_state=state.conv_state,
            backend=conv_backend,
        )
        self.last_kernel_stats["routed_conv_calls"] += 1
        batch_size, seq_len, _ = mixed_qkv.shape
        query, key, value = torch.split(
            mixed_qkv,
            [expert.key_dim, expert.key_dim, expert.value_dim],
            dim=-1,
        )
        query = query.reshape(
            batch_size, seq_len, expert.num_k_heads, expert.head_k_dim
        )
        key = key.reshape(
            batch_size, seq_len, expert.num_k_heads, expert.head_k_dim
        )
        value = value.reshape(
            batch_size, seq_len, expert.num_v_heads, expert.head_v_dim
        )
        repeats = expert.num_v_heads // expert.num_k_heads
        if repeats > 1:
            query = query.repeat_interleave(repeats, dim=2)
            key = key.repeat_interleave(repeats, dim=2)
        initial_recurrent_state = (
            None
            if state.recurrent_state is None
            else state.recurrent_state.clone()
        )
        core_output, next_recurrent_state = expert._delta_rule(
            query,
            key,
            value,
            projection.decay,
            projection.beta,
            initial_recurrent_state,
            output_final_state=True,
        )
        delta_backend = expert.last_kernel_backend["delta_rule"]
        for route_id in active_routes:
            mode = ("und", "gen", "act")[route_id]
            self.experts[mode].last_kernel_backend["conv"] = f"routed_{conv_backend}"
            self.experts[mode].last_kernel_backend["delta_rule"] = delta_backend
        if delta_backend == "fla_chunk":
            self.last_kernel_stats["fla_chunk_calls"] += 1
        elif delta_backend == "fla_recurrent":
            self.last_kernel_stats["fla_recurrent_calls"] += 1
        next_state = GatedDeltaNetState(
            next_conv_state, next_recurrent_state
        )
        return core_output, [
            next_state.batch_slice(index) for index in range(len(projections))
        ]

    def _run_projected_segment(
        self,
        projection: PackedGDNProjection,
        route_ids: torch.Tensor,
        state: GatedDeltaNetState,
        conv_backend: str,
        active_routes: tuple[int, ...],
    ) -> tuple[torch.Tensor, GatedDeltaNetState]:
        core_output, states = self._run_projected_batch(
            [projection], [route_ids], [state], conv_backend, active_routes
        )
        return core_output[0], states[0]

    def _forward_fused(
        self,
        packed_sequence: torch.Tensor,
        route_plan: GDNRoutePlan,
        cache: Optional[Qwen35HybridCache],
        update_context_cache: bool,
        conv_backend: str,
    ) -> torch.Tensor:
        if route_plan.repeat_layout:
            if cache is not None or update_context_cache:
                raise ValueError("Training noise repeats cannot update an inference cache")
            return self._forward_action_repeats(packed_sequence, route_plan, conv_backend)
        if (self.training and packed_sequence.is_cuda and getattr(self, 'train_varlen_gdn', False)
                and _has_varlen_gdn_deps() and cache is None
                and not update_context_cache and not any(flow.noise_spans for flow in route_plan.flows)):
            from .training_kernels import varlen_gdn_forward
            return varlen_gdn_forward(self, packed_sequence, route_plan)
        route_ids = route_plan.route_ids.to(device=packed_sequence.device)
        projection = self._project_routes(
            packed_sequence, route_ids, route_plan.route_indexes
        )
        expert = self.experts["und"]
        core_output = packed_sequence.new_empty(
            packed_sequence.shape[0], expert.num_v_heads, expert.head_v_dim
        )
        cached_states = (
            cache.get_gdn_context_states(self.layer_idx) if cache is not None else None
        )
        if cached_states is not None:
            canonical = cached_states["und"]
            if (
                canonical.conv_state is not None
                and canonical.conv_state.shape[0] != len(route_plan.flows)
            ):
                raise ValueError(
                    "cached GDN state batch size does not match sample_lens"
                )

        context_states = []
        for sample_idx, flow in enumerate(route_plan.flows):
            if cached_states is None or cached_states["und"].conv_state is None:
                context_state = GatedDeltaNetState()
            else:
                context_state = cached_states["und"].batch_slice(sample_idx)
            context_states.append(context_state)

        cursors = [flow.sample_start for flow in route_plan.flows]
        noise_span_indexes = [0 for _ in route_plan.flows]

        def run_tasks(
            tasks: Sequence[tuple[int, int, int, GatedDeltaNetState]],
            *,
            commit: bool,
        ) -> None:
            buckets: Dict[
                tuple[int, bool],
                list[tuple[int, int, int, GatedDeltaNetState]],
            ] = {}
            for task in tasks:
                sample_index, start, end, state = task
                key = (end - start, state.conv_state is not None)
                buckets.setdefault(key, []).append(task)
            for bucket in buckets.values():
                batch_output, batch_states = self._run_projected_batch(
                    [
                        self._slice_projection(projection, start, end)
                        for _, start, end, _ in bucket
                    ],
                    [route_ids[start:end] for _, start, end, _ in bucket],
                    [state for _, _, _, state in bucket],
                    conv_backend,
                    route_plan.active_routes,
                )
                for output_value, next_state, task in zip(
                    batch_output, batch_states, bucket, strict=True
                ):
                    sample_index, start, end, _ = task
                    core_output[start:end] = output_value
                    if commit:
                        context_states[sample_index] = next_state

        while True:
            visible_tasks = []
            for sample_index, flow in enumerate(route_plan.flows):
                cursor = cursors[sample_index]
                span_index = noise_span_indexes[sample_index]
                visible_end = (
                    flow.noise_spans[span_index][0]
                    if span_index < len(flow.noise_spans)
                    else flow.sample_end
                )
                if cursor < visible_end:
                    visible_tasks.append(
                        (
                            sample_index,
                            cursor,
                            visible_end,
                            context_states[sample_index],
                        )
                    )
                    cursors[sample_index] = visible_end
            run_tasks(visible_tasks, commit=True)

            noise_tasks = []
            for sample_index, flow in enumerate(route_plan.flows):
                span_index = noise_span_indexes[sample_index]
                if span_index >= len(flow.noise_spans):
                    continue
                noise_start, noise_end = flow.noise_spans[span_index]
                if cursors[sample_index] != noise_start:
                    continue
                noise_tasks.append(
                    (
                        sample_index,
                        noise_start,
                        noise_end,
                        context_states[sample_index].clone(),
                    )
                )
                cursors[sample_index] = noise_end
                noise_span_indexes[sample_index] += 1
            run_tasks(noise_tasks, commit=False)
            if not visible_tasks and not noise_tasks:
                break

        skip_states = (not self.training and not update_context_cache and
                       getattr(self, "skip_unused_states", False))
        all_context_states = [] if skip_states else [
            {mode: state.clone() for mode in self.modalities}
            for state in context_states
        ]

        if update_context_cache:
            if cache is None:
                raise ValueError("update_context_cache=True requires a cache")
            cache.set_gdn_context_states(
                self.layer_idx,
                _stack_context_states(all_context_states, self.modalities),
            )
        return self._finish_routes(
            core_output, projection, route_ids, route_plan.route_indexes
        )

    def _can_compact_repeat(self, packed, plan, conv_backend):
        return (_has_varlen_gdn_deps()
                and packed.is_cuda and packed.dtype in (torch.bfloat16, torch.float16)
                and self.experts['und'].kernel_backend in ('auto', 'fla')
                and conv_backend != 'torch'
                and os.environ.get('UAM_QWEN35_REPEAT_GDN', '1') == '1'
                and set(plan.active_routes).issubset({0, 2})
                and all(prefix > 0 for _, prefix, _, _ in plan.repeat_layout)
                and any(suffix > 0 for _, _, suffix, _ in plan.repeat_layout)
                and len({self.experts[('und','gen','act')[r]].conv1d.weight.shape[-1]
                         for r in plan.active_routes}) == 1)

    def can_local_repeat(self, values, plan, cache=None, update_context_cache=False):
        return (self.training and cache is None and not update_context_cache
                and os.environ.get("UAM_QWEN35_LOCAL_GDN", "0") == "1"
                and plan is not None and bool(plan.repeat_layout)
                and self._can_compact_repeat(values[0], plan, self.routed_conv_backend))

    def _forward_action_repeats(self, packed, plan, conv_backend):
        """Compute a connected prefix state once, then independent suffix scans."""
        anchor = packed[0] if isinstance(packed, tuple) else packed
        if self._can_compact_repeat(anchor, plan, conv_backend):
            from .repeat_gdn import compact_repeat_gdn
            return compact_repeat_gdn(self, packed, plan)
        ids = plan.route_ids
        projection = self._project_routes(packed, ids, plan.route_indexes)
        expert = self.experts['und']
        core = packed.new_zeros(packed.shape[0], expert.num_v_heads, expert.head_v_dim)
        parents = [GatedDeltaNetState() for _ in plan.repeat_layout]

        def run(tasks, commit):
            buckets = {}
            for task in tasks:
                sample, start, end, state = task
                if end > start:
                    buckets.setdefault((end-start, state.conv_state is not None), []).append(task)
            for bucket in buckets.values():
                values, states = self._run_projected_batch(
                    [self._slice_projection(projection, a, b) for _, a, b, _ in bucket],
                    [ids[a:b] for _, a, b, _ in bucket],
                    [state for _, _, _, state in bucket], conv_backend, plan.active_routes)
                for (sample, a, b, _), value, state in zip(bucket, values, states):
                    core[a:b] = value
                    if commit:
                        parents[sample] = state

        run([(i, start, start+cut, parents[i])
             for i, (start, cut, _, _) in enumerate(plan.repeat_layout)], True)
        run([(i, start+cut+r*suffix, start+cut+(r+1)*suffix, parents[i].clone())
             for i, (start, cut, suffix, repeats) in enumerate(plan.repeat_layout)
             for r in range(repeats)], False)
        return self._finish_routes(core, projection, ids, plan.route_indexes)

    def forward(
        self,
        packed_sequence: torch.Tensor,
        sample_lens: Sequence[int],
        packed_und_token_indexes: torch.Tensor,
        packed_gen_token_indexes: Optional[torch.Tensor] = None,
        packed_noise_token_indexes: Optional[torch.Tensor] = None,
        packed_gen_noise_token_indexes: Optional[torch.Tensor] = None,
        packed_act_token_indexes: Optional[torch.Tensor] = None,
        packed_act_condition_indexes: Optional[torch.Tensor] = None,
        cache: Optional[Qwen35HybridCache] = None,
        update_context_cache: bool = False,
        raw_packed_sequence: Optional[torch.Tensor] = None,
        route_input_layernorm: Optional[nn.ModuleDict] = None,
        gdn_route_plan: Optional[GDNRoutePlan] = None,
        execution_backend: Optional[str] = None,
        conv_backend: Optional[str] = None,
    ) -> torch.Tensor:
        if isinstance(packed_sequence, tuple):
            if not self.can_local_repeat(packed_sequence, gdn_route_plan, cache, update_context_cache):
                raise ValueError("Local GDN inputs require the compact training repeat path")
            self.last_kernel_stats = dict(route_run_count=0, routed_conv_calls=0,
                                          fla_chunk_calls=0, fla_recurrent_calls=0)
            return self._forward_action_repeats(packed_sequence, gdn_route_plan,
                                                conv_backend or self.routed_conv_backend)
        execution_backend = execution_backend or self.execution_backend
        if execution_backend == "route_run_reference" and gdn_route_plan is not None and gdn_route_plan.repeat_layout:
            # A physical sequential scan would connect independent repeats.
            # Keep the shared state graph even when using torch reference math.
            execution_backend = "fused"
        if execution_backend == "route_run_reference":
            self.last_kernel_stats = {
                "route_run_count": 1,
                "routed_conv_calls": 0,
                "fla_chunk_calls": 0,
                "fla_recurrent_calls": 0,
            }
            return self._forward_route_runs(
                packed_sequence,
                sample_lens,
                packed_und_token_indexes,
                packed_gen_token_indexes,
                packed_noise_token_indexes,
                packed_gen_noise_token_indexes,
                packed_act_token_indexes,
                packed_act_condition_indexes,
                cache,
                update_context_cache,
                raw_packed_sequence,
                route_input_layernorm,
            )
        if execution_backend != "fused":
            raise ValueError(f"unknown packed GDN execution backend {execution_backend!r}")
        if packed_sequence.ndim != 2:
            raise ValueError("packed_sequence must have shape [total_tokens, hidden]")
        if sum(int(length) for length in sample_lens) != packed_sequence.shape[0]:
            raise ValueError("sum(sample_lens) must equal the packed token count")
        if conv_backend is None:
            conv_backend = self.routed_conv_backend
            if conv_backend == "auto":
                conv_backend = "triton" if packed_sequence.is_cuda else "torch"
        if conv_backend == "triton" and not packed_sequence.is_cuda:
            raise RuntimeError(
                "gdn_routed_conv_backend='triton' requires CUDA tensors; "
                "use 'torch' only for CPU/debug parity"
            )

        route_indexes = {
            "und": _normalize_indexes(packed_und_token_indexes, packed_sequence),
            "gen": _normalize_indexes(packed_gen_token_indexes, packed_sequence),
            "act": _normalize_indexes(packed_act_token_indexes, packed_sequence),
        }
        if packed_noise_token_indexes is None:
            packed_noise_token_indexes = packed_gen_noise_token_indexes
        elif packed_gen_noise_token_indexes is not None:
            new_indexes = _normalize_indexes(packed_noise_token_indexes, packed_sequence)
            legacy_indexes = _normalize_indexes(
                packed_gen_noise_token_indexes, packed_sequence
            )
            if not torch.equal(new_indexes.sort().values, legacy_indexes.sort().values):
                raise ValueError(
                    "packed_noise_token_indexes and the legacy "
                    "packed_gen_noise_token_indexes alias disagree"
                )
        noise_indexes = _normalize_indexes(packed_noise_token_indexes, packed_sequence)
        condition_indexes = _normalize_indexes(
            packed_act_condition_indexes, packed_sequence
        )
        if condition_indexes.numel():
            route_indexes["act"] = torch.cat(
                (route_indexes["act"], condition_indexes)
            ).sort().values

        if gdn_route_plan is None:
            gdn_route_plan = GDNRoutePlan.build(
                sample_lens,
                {
                    mode: indexes.detach().cpu()
                    for mode, indexes in route_indexes.items()
                },
                noise_indexes.detach().cpu(),
            ).to(packed_sequence.device)
        elif gdn_route_plan.route_ids.shape != (packed_sequence.shape[0],):
            raise ValueError("GDN route plan length does not match packed sequence")
        has_noise = any(flow.noise_spans for flow in gdn_route_plan.flows)
        if update_context_cache and has_noise:
            raise ValueError(
                "a packed sequence containing a UAM noise branch cannot update "
                "the persistent GDN context cache"
            )
        self.last_kernel_stats = {
            "route_run_count": 0,
            "routed_conv_calls": 0,
            "fla_chunk_calls": 0,
            "fla_recurrent_calls": 0,
        }
        return self._forward_fused(
            packed_sequence,
            gdn_route_plan,
            cache,
            update_context_cache,
            conv_backend,
        )


__all__ = [
    "PackedGDNProjection",
    "PackedGatedDeltaNetMoT",
    "Qwen35GatedDeltaNetExpert",
    "Qwen35RMSNormGated",
    "Qwen3_5GatedDeltaNet",
    "Qwen3_5RMSNormGated",
    "apply_mask_to_padding_states",
    "causal_conv1d_fn_torch",
    "causal_conv1d_update_torch",
    "get_gdn_kernel_status",
    "torch_chunk_gated_delta_rule",
    "torch_recurrent_gated_delta_rule",
]
