# Copyright 2026
# SPDX-License-Identifier: Apache-2.0

"""Immutable routing and state-flow metadata for packed Qwen3.5 MoT GDNs."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Mapping, Sequence

import torch


ROUTE_NAMES = ("und", "gen", "act")


@dataclass(frozen=True)
class GDNStateFlow:
    """Physical bounds and fork-only noise spans for one packed sample."""

    sample_start: int
    sample_end: int
    noise_spans: tuple[tuple[int, int], ...]


@dataclass(frozen=True, eq=False)
class GDNRoutePlan:
    """Route IDs on one device plus CPU-only immutable state-flow metadata."""

    route_ids: torch.Tensor
    sample_offsets: tuple[int, ...]
    flows: tuple[GDNStateFlow, ...]
    active_routes: tuple[int, ...]
    route_indexes: tuple[torch.Tensor, torch.Tensor, torch.Tensor]

    repeat_layout: tuple = ()

    @cached_property
    def repeat_kernel_metadata(self):
        # One plan per forward; layers share only immutable index tensors.
        return {}

    @cached_property
    def training_varlen_metadata(self):
        """Per-forward, device-local constants shared by all GDN layers.

        A new plan (including .to()) owns a new cache, so no batch or device
        can accidentally reuse another batch's document boundaries.
        """
        lengths = [b - a for a, b in zip(self.sample_offsets, self.sample_offsets[1:])]
        cu_cpu = torch.tensor(self.sample_offsets, dtype=torch.int64, device='cpu')
        device = self.route_ids.device
        cu = cu_cpu.to(device)
        seq_ids = torch.repeat_interleave(
            torch.arange(len(lengths), device=device, dtype=torch.int32),
            torch.tensor(lengths, device=device), output_size=self.route_ids.numel())[None]
        return cu_cpu, cu, seq_ids

    @classmethod
    def build(
        cls,
        sample_lens: Sequence[int],
        route_indexes: Mapping[str, torch.Tensor | None],
        noise_indexes: torch.Tensor | None,
    ) -> "GDNRoutePlan":
        lengths = tuple(int(length) for length in sample_lens)
        offsets = [0]
        for length in lengths:
            if length <= 0:
                raise ValueError("sample lengths must be positive")
            offsets.append(offsets[-1] + length)

        total_length = offsets[-1]
        route_ids = torch.full((total_length,), -1, dtype=torch.int8)
        counts = torch.zeros(total_length, dtype=torch.int32)
        normalized_indexes = []
        for route_id, name in enumerate(ROUTE_NAMES):
            value = route_indexes.get(name)
            indexes = (
                torch.empty(0, dtype=torch.long)
                if value is None
                else value.detach().flatten().long()
            )
            if indexes.device.type != "cpu":
                raise ValueError("GDNRoutePlan.build requires CPU route indexes")
            if indexes.numel() and (
                int(indexes.min()) < 0 or int(indexes.max()) >= total_length
            ):
                raise IndexError("route index is outside the packed sequence")
            route_ids.index_fill_(0, indexes, route_id)
            counts.index_add_(
                0,
                indexes,
                torch.ones(indexes.shape, dtype=torch.int32),
            )
            normalized_indexes.append(indexes)
        if not torch.equal(counts, torch.ones_like(counts)):
            raise ValueError("routes must form a complete disjoint partition")

        noise = (
            torch.empty(0, dtype=torch.long)
            if noise_indexes is None
            else noise_indexes.detach().flatten().long()
        )
        if noise.device.type != "cpu":
            raise ValueError("GDNRoutePlan.build requires CPU noise indexes")
        if noise.numel() and (
            int(noise.min()) < 0 or int(noise.max()) >= total_length
        ):
            raise IndexError("noise index is outside the packed sequence")
        noise_values = sorted(set(int(index) for index in noise))

        flows = []
        for start, end in zip(offsets[:-1], offsets[1:]):
            local = [index for index in noise_values if start <= index < end]
            spans: list[list[int]] = []
            for index in local:
                if not spans or index != spans[-1][1]:
                    spans.append([index, index + 1])
                else:
                    spans[-1][1] += 1
            flows.append(
                GDNStateFlow(
                    sample_start=start,
                    sample_end=end,
                    noise_spans=tuple((left, right) for left, right in spans),
                )
            )
        active_routes = tuple(
            route_id
            for route_id in range(len(ROUTE_NAMES))
            if bool(torch.any(route_ids == route_id))
        )
        return cls(
            route_ids,
            tuple(offsets),
            tuple(flows),
            active_routes,
            tuple(normalized_indexes),
        )

    def to(self, device: torch.device | str) -> "GDNRoutePlan":
        """Move only the route tensor; state-flow boundaries stay host metadata."""

        return GDNRoutePlan(
            route_ids=self.route_ids.to(device=device),
            repeat_layout=self.repeat_layout,
            sample_offsets=self.sample_offsets,
            flows=self.flows,
            active_routes=self.active_routes,
            route_indexes=tuple(
                indexes.to(device=device) for indexes in self.route_indexes
            ),
        )
