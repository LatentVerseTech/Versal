# Copyright 2026
# SPDX-License-Identifier: Apache-2.0

"""Hybrid recurrent/KV cache for the isolated Qwen3.5 MoT implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import torch


def _copy_tensor(value: Optional[torch.Tensor], detach: bool) -> Optional[torch.Tensor]:
    if value is None:
        return None
    value = value.detach() if detach else value
    return value.clone()


@dataclass
class GatedDeltaNetState:
    """Causal-convolution history plus the delta-rule recurrent matrix."""

    conv_state: Optional[torch.Tensor] = None
    recurrent_state: Optional[torch.Tensor] = None

    def clone(self, detach: bool = False) -> "GatedDeltaNetState":
        return GatedDeltaNetState(
            conv_state=_copy_tensor(self.conv_state, detach),
            recurrent_state=_copy_tensor(self.recurrent_state, detach),
        )

    def batch_slice(self, index: int) -> "GatedDeltaNetState":
        return GatedDeltaNetState(
            None if self.conv_state is None else self.conv_state[index : index + 1],
            None
            if self.recurrent_state is None
            else self.recurrent_state[index : index + 1],
        )


@dataclass
class AttentionKVState:
    key: Optional[torch.Tensor] = None
    value: Optional[torch.Tensor] = None

    def clone(self, detach: bool = False) -> "AttentionKVState":
        return AttentionKVState(
            key=_copy_tensor(self.key, detach),
            value=_copy_tensor(self.value, detach),
        )


class Qwen35HybridCache:
    """Layer-indexed state for the checkpoint's GDN/full-attention layout.

    The cache owns tensors.  ``fork`` performs real tensor clones so a denoise
    branch cannot mutate its context cache through shared storage.
    """

    def __init__(self, layer_types: Iterable[str]):
        self.layer_types = tuple(layer_types)
        self.gdn_states: Dict[int, GatedDeltaNetState] = {
            i: GatedDeltaNetState()
            for i, layer_type in enumerate(self.layer_types)
            if layer_type == "linear_attention"
        }
        # Official Qwen3.5 has one layer-level GDN state.  MoT routes choose
        # which expert updates that state at each physical token. ``und`` is
        # the canonical state; ``act`` is a compatibility mirror, not a second
        # independent context. There is no GEN route in this backend.
        self.gdn_context_states: Dict[int, Dict[str, GatedDeltaNetState]] = {
            i: {
                "und": GatedDeltaNetState(),
                "act": GatedDeltaNetState(),
            }
            for i, layer_type in enumerate(self.layer_types)
            if layer_type == "linear_attention"
        }
        self.attention_states: Dict[int, AttentionKVState] = {
            i: AttentionKVState()
            for i, layer_type in enumerate(self.layer_types)
            if layer_type == "full_attention"
        }
        self.seen_tokens = 0

    def _check_layer(self, layer_idx: int, expected: str) -> None:
        if not 0 <= layer_idx < len(self.layer_types):
            raise IndexError(f"layer index {layer_idx} is out of range")
        if self.layer_types[layer_idx] != expected:
            raise ValueError(
                f"layer {layer_idx} is {self.layer_types[layer_idx]}, not {expected}"
            )

    def get_gdn_state(self, layer_idx: int) -> GatedDeltaNetState:
        self._check_layer(layer_idx, "linear_attention")
        return self.gdn_states[layer_idx]

    def set_gdn_state(self, layer_idx: int, state: GatedDeltaNetState) -> None:
        self._check_layer(layer_idx, "linear_attention")
        self.gdn_states[layer_idx] = state
        self.gdn_context_states[layer_idx]["und"] = state

    def get_gdn_context_states(
        self, layer_idx: int
    ) -> Dict[str, GatedDeltaNetState]:
        self._check_layer(layer_idx, "linear_attention")
        return self.gdn_context_states[layer_idx]

    def set_gdn_context_states(
        self, layer_idx: int, states: Dict[str, GatedDeltaNetState]
    ) -> None:
        self._check_layer(layer_idx, "linear_attention")
        required = {"und", "act"}
        if set(states) != required:
            raise ValueError(
                f"GDN context states must contain exactly {sorted(required)}, "
                f"got {sorted(states)}"
            )
        self.gdn_context_states[layer_idx] = states
        self.gdn_states[layer_idx] = states["und"]

    def get_attention_state(self, layer_idx: int) -> AttentionKVState:
        self._check_layer(layer_idx, "full_attention")
        return self.attention_states[layer_idx]

    def set_attention_state(self, layer_idx: int, state: AttentionKVState) -> None:
        self._check_layer(layer_idx, "full_attention")
        self.attention_states[layer_idx] = state

    def fork(self, detach: bool = False) -> "Qwen35HybridCache":
        cache = Qwen35HybridCache(self.layer_types)
        cache.gdn_states = {
            layer_idx: state.clone(detach=detach)
            for layer_idx, state in self.gdn_states.items()
        }
        cache.gdn_context_states = {
            layer_idx: {
                mode: state.clone(detach=detach)
                for mode, state in states.items()
            }
            for layer_idx, states in self.gdn_context_states.items()
        }
        cache.attention_states = {
            layer_idx: state.clone(detach=detach)
            for layer_idx, state in self.attention_states.items()
        }
        cache.seen_tokens = self.seen_tokens
        return cache

    clone = fork


class Qwen35ContextCache(Qwen35HybridCache):
    """Persistent cache containing only accepted UND/context history."""

    def fork_workspace(self, detach: bool = False) -> "DenoiseWorkspace":
        return DenoiseWorkspace.from_context(self, detach=detach)


class DenoiseWorkspace:
    """Ephemeral ACT workspace forked from an immutable context snapshot."""

    def __init__(
        self,
        context_snapshot: Qwen35HybridCache,
        branch_caches: Dict[str, Qwen35HybridCache],
    ):
        self.context_snapshot = context_snapshot
        self.branch_caches = branch_caches

    @classmethod
    def from_context(
        cls, context: Qwen35HybridCache, detach: bool = False
    ) -> "DenoiseWorkspace":
        snapshot = context.fork(detach=detach)
        return cls(
            context_snapshot=snapshot,
            branch_caches={
                "act": snapshot.fork(detach=detach),
            },
        )

    def branch(self, mode: str) -> Qwen35HybridCache:
        if mode not in self.branch_caches:
            raise ValueError("denoise workspace mode must be 'act'")
        return self.branch_caches[mode]


__all__ = [
    "AttentionKVState",
    "DenoiseWorkspace",
    "GatedDeltaNetState",
    "Qwen35ContextCache",
    "Qwen35HybridCache",
]
