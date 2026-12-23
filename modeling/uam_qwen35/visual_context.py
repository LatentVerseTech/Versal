"""Shared visual metadata used by the packed ViT, M-RoPE and DeepStack paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import torch

from data.data_utils import validate_flex_attention_layout


def _as_int_list(values: Sequence[int] | torch.Tensor) -> list[int]:
    if isinstance(values, torch.Tensor):
        return [int(value) for value in values.detach().cpu().tolist()]
    return [int(value) for value in values]


def real_sample_lens_for_mrope(
    *,
    position_count: int,
    sample_lens: Sequence[int] | torch.Tensor,
    nested_attention_masks,
    split_lens: Optional[Sequence[int] | torch.Tensor],
    attn_modes: Optional[Sequence[str]],
) -> list[int]:
    """Return physical document lengths after validating Flex-only padding.

    ``PackedDataset`` represents FlexAttention padding as one final synthetic
    document in ``sample_lens/split_lens``.  It deliberately does not allocate
    packed sequence tokens or position ids for that document; attention layers
    pad Q/K/V internally.  M-RoPE, however, describes only physical tokens, so
    its visual context must receive the real-document prefix while the original
    padded lengths continue to the attention implementation.
    """

    position_count = int(position_count)
    lengths = _as_int_list(sample_lens)
    if position_count < 0 or any(length <= 0 for length in lengths):
        raise ValueError(
            f"invalid M-RoPE position/sample lengths: {position_count}, {lengths}"
        )
    total = sum(lengths)
    if total == position_count:
        return lengths

    padding_length = total - position_count
    split_lengths = None if split_lens is None else _as_int_list(split_lens)
    modes = None if attn_modes is None else list(attn_modes)
    if (
        nested_attention_masks is None
        and split_lengths is not None
        and modes is not None
    ):
        # Validate the complete producer contract before updating visual state,
        # instead of relying on the later FlexAttention mask construction to
        # detect malformed split totals or document boundaries.
        validate_flex_attention_layout(lengths, split_lengths, modes)
    valid_flex_padding = (
        padding_length > 0
        and nested_attention_masks is None
        and bool(lengths)
        and sum(lengths[:-1]) == position_count
        and lengths[-1] == padding_length
        and split_lengths is not None
        and modes is not None
        and len(split_lengths) == len(modes)
        and bool(split_lengths)
        and split_lengths[-1] == padding_length
        and modes[-1] == "padding"
        and modes.count("padding") == 1
    )
    if not valid_flex_padding:
        raise ValueError(
            "M-RoPE physical positions disagree with the packed document "
            f"layout: positions={position_count}, sample_lens={lengths}, "
            f"split_lens={split_lengths}, attn_modes={modes}"
        )
    return lengths[:-1]


def infer_merged_grids(
    packed_position_ids: torch.Tensor,
    token_seqlens: Sequence[int] | torch.Tensor,
    max_num_patches_per_side: int,
) -> list[tuple[int, int]]:
    """Infer each merged HxW grid from UAM's flattened 2-D position ids."""

    lengths = _as_int_list(token_seqlens)
    chunks = packed_position_ids.detach().to(dtype=torch.long).split(lengths)
    grids: list[tuple[int, int]] = []
    for image_index, (chunk, expected_tokens) in enumerate(zip(chunks, lengths)):
        if expected_tokens <= 0 or chunk.numel() != expected_tokens:
            raise ValueError(
                f"invalid visual token length for image {image_index}: "
                f"expected {expected_tokens}, got {chunk.numel()}"
            )
        rows = torch.div(chunk, max_num_patches_per_side, rounding_mode="floor")
        cols = torch.remainder(chunk, max_num_patches_per_side)
        unique_rows = torch.unique(rows, sorted=True)
        unique_cols = torch.unique(cols, sorted=True)
        height = int(unique_rows.numel())
        width = int(unique_cols.numel())
        if height * width != expected_tokens:
            raise ValueError(
                "Cannot recover a rectangular Qwen3.5 grid from packed position ids: "
                f"image={image_index}, tokens={expected_tokens}, inferred={height}x{width}. "
                "Use extrapolated positions and keep each side within "
                "max_num_patches_per_side."
            )
        expected_positions = (
            unique_rows[:, None] * max_num_patches_per_side + unique_cols[None, :]
        ).flatten()
        if not torch.equal(chunk, expected_positions):
            raise ValueError(
                "Qwen3.5 visual positions must be a complete row-major grid; "
                f"image={image_index} has reordered or non-Cartesian positions"
            )
        grids.append((height, width))
    return grids


@dataclass
class PackedVisualContext:
    """Per-forward visual state that remains valid for checkpoint recomputation."""

    base_position_ids: Optional[torch.Tensor] = None
    sample_lens: list[int] = field(default_factory=list)
    visual_token_indexes: Optional[torch.Tensor] = None
    visual_token_seqlens: list[int] = field(default_factory=list)
    merged_grids: list[tuple[int, int]] = field(default_factory=list)
    deepstack_features: Optional[list[torch.Tensor]] = None
    vision_grids_pending: bool = False
    cpu_metadata: bool = False

    def prepare(
        self,
        *,
        base_position_ids: torch.Tensor,
        sample_lens: Sequence[int] | torch.Tensor,
        visual_token_indexes: torch.Tensor,
        visual_position_ids: torch.Tensor,
        visual_token_seqlens: Sequence[int] | torch.Tensor,
        max_num_patches_per_side: int,
        merged_grids: Optional[Sequence[tuple[int, int]]] = None,
    ) -> None:
        self.base_position_ids = base_position_ids.detach().clone()
        self.sample_lens = _as_int_list(sample_lens)
        if sum(self.sample_lens) != int(self.base_position_ids.numel()):
            raise ValueError(
                "M-RoPE visual sample lengths must cover exactly the physical "
                f"position ids: {sum(self.sample_lens)} != "
                f"{self.base_position_ids.numel()}"
            )
        self.visual_token_indexes = visual_token_indexes.detach().to(dtype=torch.long).clone()
        self.visual_token_seqlens = _as_int_list(visual_token_seqlens)
        if merged_grids is None:
            self.merged_grids = infer_merged_grids(
                visual_position_ids,
                self.visual_token_seqlens,
                max_num_patches_per_side,
            )
        else:
            self.merged_grids = [
                (int(height), int(width)) for height, width in merged_grids
            ]
            if len(self.merged_grids) != len(self.visual_token_seqlens) or any(
                height * width != length
                for (height, width), length in zip(
                    self.merged_grids,
                    self.visual_token_seqlens,
                )
            ):
                raise ValueError("precomputed visual grids disagree with token lengths")
        if sum(self.visual_token_seqlens) != int(self.visual_token_indexes.numel()):
            raise ValueError(
                "visual token indexes and per-image lengths disagree: "
                f"{self.visual_token_indexes.numel()} != {sum(self.visual_token_seqlens)}"
            )
        self.deepstack_features = None
        self.vision_grids_pending = True

    def clear(self) -> None:
        """Invalidate visual metadata after a query has consumed it."""
        self.base_position_ids = None
        self.sample_lens = []
        self.visual_token_indexes = None
        self.visual_token_seqlens = []
        self.merged_grids = []
        self.deepstack_features = None
        self.vision_grids_pending = False

    def consume_merged_grids(
        self,
        *,
        expected_tokens: int,
        expected_images: int,
    ) -> Optional[list[tuple[int, int]]]:
        """Reuse grids already validated at context preparation exactly once."""
        if not self.vision_grids_pending:
            return None
        if (
            len(self.merged_grids) != expected_images
            or sum(height * width for height, width in self.merged_grids)
            != expected_tokens
        ):
            raise ValueError("prepared visual grids disagree with the vision batch")
        self.vision_grids_pending = False
        return list(self.merged_grids)

    def matches(self, base_position_ids: torch.Tensor) -> bool:
        if self.base_position_ids is None:
            return False
        candidate = base_position_ids.detach()
        reference = self.base_position_ids.to(candidate.device)
        return candidate.shape == reference.shape and torch.equal(candidate, reference)

    def matches_position_ids(self, position_ids: torch.Tensor) -> bool:
        """Match logical 1-D or explicit 3-axis positions to this context."""
        if position_ids.ndim == 1:
            return self.matches(position_ids.reshape(-1))
        if position_ids.ndim == 2 and position_ids.shape[0] == 1:
            return self.matches(position_ids[0].reshape(-1))
        if position_ids.ndim == 2 and position_ids.shape[0] == 3:
            candidate = position_ids
        elif (
            position_ids.ndim == 3
            and position_ids.shape[0] == 3
            and position_ids.shape[1] == 1
        ):
            candidate = position_ids[:, 0]
        else:
            return False
        if self.base_position_ids is None:
            return False
        reference = self.build_mrope_position_ids(
            self.base_position_ids,
            assume_matches=True,
        ).to(candidate.device)
        return candidate.shape == reference.shape and torch.equal(candidate, reference)

    def set_deepstack_features(self, features: Iterable[torch.Tensor]) -> None:
        features = list(features)
        if self.visual_token_indexes is None:
            raise RuntimeError("visual context must be prepared before running the vision encoder")
        expected_tokens = int(self.visual_token_indexes.numel())
        for layer_index, feature in enumerate(features):
            if feature.shape[0] != expected_tokens:
                raise ValueError(
                    f"DeepStack feature {layer_index} has {feature.shape[0]} tokens; "
                    f"expected {expected_tokens}"
                )
        self.deepstack_features = features

    def deepstack_for_layer(
        self,
        layer_index: int,
        sequence_length: int,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if (
            self.deepstack_features is None
            or self.visual_token_indexes is None
            or layer_index >= len(self.deepstack_features)
            or self.base_position_ids is None
            or self.base_position_ids.numel() != sequence_length
        ):
            return None, None
        return self.visual_token_indexes, self.deepstack_features[layer_index]

    def build_mrope_position_ids(
        self,
        base_position_ids: torch.Tensor,
        *,
        assume_matches: Optional[bool] = None,
    ) -> torch.Tensor:
        """Expand UAM's logical 1-D positions into Qwen3.5's T/H/W positions."""

        base = base_position_ids.detach().to(dtype=torch.long).reshape(-1)
        context_matches = self.matches(base) if assume_matches is None else assume_matches
        if not context_matches:
            return base.unsqueeze(0).expand(3, -1)
        if self.visual_token_indexes is None:
            return base.unsqueeze(0).expand(3, -1)

        output_device = base.device
        visual_indexes = self.visual_token_indexes
        if self.cpu_metadata and base.is_cuda:
            # Integer metadata only: one transfer replaces hundreds of per-image
            # scalar CUDA synchronizations. Keep every validation and position.
            base, visual_indexes = base.cpu(), visual_indexes.cpu()
        mrope = base.unsqueeze(0).expand(3, -1).clone()
        visual_chunks = list(visual_indexes.split(self.visual_token_seqlens))
        if len(visual_chunks) != len(self.merged_grids):
            raise RuntimeError("visual grid metadata is incomplete")

        sample_starts = []
        cursor = 0
        for length in self.sample_lens:
            sample_starts.append((cursor, cursor + length))
            cursor += length
        if cursor != base.numel():
            raise ValueError(f"sample_lens cover {cursor} tokens but position_ids contain {base.numel()}")

        chunks_by_sample: list[list[tuple[torch.Tensor, tuple[int, int]]]] = [
            [] for _ in sample_starts
        ]
        for indexes, grid in zip(visual_chunks, self.merged_grids):
            start = int(indexes[0])
            for sample_index, (sample_start, sample_end) in enumerate(sample_starts):
                if sample_start <= start < sample_end:
                    chunks_by_sample[sample_index].append((indexes, grid))
                    break
            else:
                raise ValueError(f"visual token index {start} is outside all packed samples")

        for (sample_start, sample_end), image_chunks in zip(sample_starts, chunks_by_sample):
            shift = 0
            scan = sample_start
            for indexes, (height, width) in sorted(image_chunks, key=lambda item: int(item[0][0])):
                image_start = int(indexes[0])
                image_end = int(indexes[-1]) + 1
                expected = torch.arange(image_start, image_end, device=indexes.device)
                if not torch.equal(indexes, expected):
                    raise ValueError("each Qwen3.5 image must occupy one contiguous token block")
                if image_start <= sample_start:
                    raise ValueError("visual token block must be preceded by <|vision_start|>")

                if scan < image_start:
                    mrope[:, scan:image_start] += shift

                vision_start_position = int(base[image_start - 1]) + shift
                rows = torch.arange(height, device=base.device).view(-1, 1).expand(height, width).reshape(-1)
                cols = torch.arange(width, device=base.device).view(1, -1).expand(height, width).reshape(-1)
                times = torch.zeros_like(rows)
                local_positions = torch.stack((times, rows, cols), dim=0)
                mrope[:, image_start:image_end] = local_positions + vision_start_position + 1

                # The following vision_end/text position starts after the largest
                # spatial axis, matching Qwen3.5 get_rope_index().
                shift += max(height, width) + 1
                scan = image_end

            if scan < sample_end:
                mrope[:, scan:sample_end] += shift

        return mrope.to(output_device)

    def next_rope_positions(self, current_positions: Sequence[int]) -> list[int]:
        """Return the first valid text position after each prepared image query."""

        if len(current_positions) != len(self.merged_grids):
            raise ValueError(
                "prepare_vit_images currently expects one image per packed inference sample"
            )
        return [
            int(current) + max(height, width) + 2
            for current, (height, width) in zip(current_positions, self.merged_grids)
        ]
