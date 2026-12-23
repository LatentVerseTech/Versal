from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image

from ..action_space import (
    UnifiedSlotCodec,
    _as_int_list,
    action_sample_positions,
    load_statistics,
    minimum_real_action_steps,
    resolve_action_sampling,
    resolve_unified_action_config,
    select_statistics_for_dataset,
    valid_action_base_count,
)
from ..action_sampling_contract import (
    ACTION_SAMPLING_ORIGIN, training_action_sampling_origin,
)
from ..distributed_iterable_dataset import DistributedIterableDataset
from ..transforms import TrainingImageAugmentation
from ..verse.reader import VerseFlowLanceReader, VideoDecodeError
from ..verse.sequence import (
    merge_config,
    resolve_sequence_config,
)
from ..verse.sources import resolve_excluded_episode_ids
from ..verse.text import (
    _as_candidates, _is_missing,
    subtask_ranges, subtask_context, resolve_value, sample_prompt,
    action_end_index, MissingPrompt, validate_text_config, DEFAULT_SUBTASK,
)
from ..verse.wrist_calibration import (
    encode_wrist_extrinsic_3_6d,
    extract_wrist_extrinsic_specs,
    parse_wrist_extrinsic_matrix,
    parse_wrist_intrinsic_4d,
    wrist_sequence_overrides_from_legacy,
)
from .interleave_t2i_dataset import InterleavedBaseIterableDataset

logger = logging.getLogger(__name__)


class _ResampleSample(Exception):
    """Internal signal for a configured, recoverable sample rejection."""


class VerseIterableDataset(InterleavedBaseIterableDataset, DistributedIterableDataset):
    """Config-driven dataset for versioned VerseFlow Lance corpora.

    The ordered sequence is the sole declaration of condition, loss, attention
    and frame-selection behavior. Dataset-list entries override native schema
    keys without changing that model-level layout.
    """

    def __init__(
        self,
        dataset_name,
        transform,
        tokenizer,
        vit_transform,
        source_configs,
        data_dir_list=None,
        dataset_weights=None,
        num_used_data=None,
        local_rank=0,
        world_size=1,
        num_workers=8,
        data_status=None,
        video_backend="pyav",
        decoder_cache_size=8,
        sequence=None,
        subtask=None,
        sampling_strategy="weighted",
        samples_per_epoch=None,
        shuffle_seed=42,
        predict_wm=True,
        predict_action=False,
        use_proprio=False,
        use_intrinsic=False,
        use_wrist_extrinsic=False,
        use_wrist_intrinsic=False,
        action_space_args=None,
        unified_action_args=None,
        image_augmentation=None,
        resume_action_statistics=None,
    ):
        DistributedIterableDataset.__init__(
            self, dataset_name, local_rank, world_size, num_workers
        )
        if sampling_strategy != "weighted":
            raise ValueError("VerseIterableDataset requires sampling_strategy='weighted'")

        self.transform = transform
        self.vit_transform = vit_transform
        self.image_augmentation = (
            TrainingImageAugmentation(**image_augmentation) if image_augmentation else None
        )
        self.tokenizer = tokenizer
        self.data_status = data_status
        self.video_backend = video_backend
        self.predict_wm = bool(predict_wm)
        self.predict_action = bool(predict_action)
        self.use_proprio = bool(use_proprio)
        self.use_intrinsic = bool(use_intrinsic)
        self.use_wrist_extrinsic = bool(use_wrist_extrinsic)
        self.use_wrist_intrinsic = bool(use_wrist_intrinsic)
        self.sampling_strategy = sampling_strategy
        self.shuffle_seed = int(shuffle_seed)
        self.start_of_image = tokenizer.convert_tokens_to_ids("<|vision_start|>")
        self.unified_action_args = dict(unified_action_args or {})
        if self.predict_action:
            if self.unified_action_args:
                slot_config = self.unified_action_args.get("slot_config")
                statistics_path = self.unified_action_args.get("statistics_path")
                if not slot_config or not statistics_path:
                    raise ValueError(
                        "Verse unified_action_args requires slot_config and statistics_path"
                    )
                self.action_space = None
            else:
                self._set_action_space(action_space_args)

        group_subtask = merge_config(DEFAULT_SUBTASK, subtask)
        self.sources = []
        statistics_cache = {}
        raw_weights = []
        total_frames = 0
        for source_index, raw_source in enumerate(source_configs):
            source_config = dict(raw_source)
            source_format = source_config.get("format", "verseflow_lance")
            if source_format not in {"verseflow_lance", "verseflow-lance"}:
                raise ValueError(
                    f"Unsupported source format {source_format!r} for {source_config.get('name')!r}"
                )
            reader = VerseFlowLanceReader(
                source_config["data_dir"],
                manifest_file=source_config.get("manifest_file"),
                lance_versions=source_config.get("lance_versions"),
                decoder_cache_size=int(
                    source_config.get("decoder_cache_size", decoder_cache_size)
                ),
                video_backend=source_config.get("video_backend", video_backend),
                validate_release=bool(source_config.get("validate_release", True)),
            )
            source_seq_override = source_config.get("sequence")
            if isinstance(source_config.get("wrist_camera"), dict) and isinstance(
                source_seq_override, dict
            ):
                legacy_overrides = wrist_sequence_overrides_from_legacy(
                    source_config["wrist_camera"]
                )
                if legacy_overrides:
                    group_item_names = (
                        {e.get("name") for e in sequence if isinstance(e, dict)}
                        if isinstance(sequence, Sequence) and not isinstance(sequence, (str, bytes))
                        else (set(sequence.keys()) if isinstance(sequence, dict) else set())
                    )
                    source_seq_override = dict(source_seq_override)
                    for wname, wval in legacy_overrides.items():
                        if wname in group_item_names and wname not in source_seq_override:
                            source_seq_override[wname] = wval
            source_sequence = resolve_sequence_config(
                sequence, source_seq_override
            )
            augmentation = self.image_augmentation
            if augmentation is not None and augmentation.crop_enabled:
                prior_views = {}
                for item in source_sequence:
                    if item["type"] == "vit_image":
                        prior_views[item["name"]] = item
                    elif item["type"] == "intrinsic":
                        view = prior_views.get(augmentation.intrinsic_view)
                        if (view is None or view.get("optional", False)
                                or item.get("encoding") != "normalized_pinhole_4d"):
                            raise ValueError(
                                "Random crop with intrinsics requires image_augmentation."
                                "intrinsic_view to name a preceding required ViT view, "
                                "and normalized_pinhole_4d intrinsic encoding"
                            )
                    elif item["type"] == "wrist_intrinsic":
                        view_name = item.get("view")
                        if (
                            view_name not in prior_views
                            or item.get("encoding") != "normalized_pinhole_4d"
                        ):
                            raise ValueError(
                                f"Random crop with wrist_intrinsic {item['name']!r} requires "
                                "item.view to name a preceding ViT view and normalized_pinhole_4d encoding"
                            )
            for item in source_sequence:
                item_type = item["type"]
                if item_type in {"vae_image", "intrinsic"} and not _as_candidates(
                    item.get("key")
                ):
                    raise ValueError(
                        f"Source {source_config.get('name')!r} must override "
                        f"sequence.{item['name']}.key"
                    )
                if (
                    item_type == "vit_image"
                    and not item.get("optional", False)
                    and not _as_candidates(item.get("key"))
                ):
                    raise ValueError(
                        f"Source {source_config.get('name')!r} must override "
                        f"sequence.{item['name']}.key"
                    )
                if item_type == "text":
                    validate_text_config(item)
            source_unified_action_args = {}
            source_unified_action_codec = None
            source_max_padding_fraction = None
            source_mask_padding_loss = None
            source_action_sampling = None
            if self.predict_action and self.unified_action_args:
                source_unified_action_args = resolve_unified_action_config(
                    self.unified_action_args,
                    source_config.get("unified_action_args"),
                    tcp_offset_eef_m=source_config.get("tcp_offset_eef_m"),
                )
                statistics_path = source_unified_action_args.get("statistics_path")
                slot_config = source_unified_action_args.get("slot_config")
                if not statistics_path or not slot_config:
                    raise ValueError(
                        f"Source {source_config.get('name')!r} needs resolved "
                        "statistics_path and slot_config"
                    )
                if statistics_path not in statistics_cache:
                    statistics_cache[statistics_path] = load_statistics(
                        statistics_path
                    )
                source_statistics = statistics_cache[statistics_path]
                sampling_origin = training_action_sampling_origin(
                    source_statistics, resume_action_statistics
                )
                if hasattr(self, "action_statistics"):
                    if self.action_statistics != source_statistics:
                        raise ValueError(
                            "All sources in one Verse dataset group must share "
                            "the same action statistics"
                        )
                else:
                    self.action_statistics = source_statistics
                source_unified_action_codec = UnifiedSlotCodec(
                    **slot_config,
                    sampling_origin=sampling_origin,
                    statistics=select_statistics_for_dataset(
                        source_statistics, source_config["name"]
                    ),
                )
                source_max_padding_fraction = float(
                    source_unified_action_args.get(
                        "max_padding_fraction", 1.0
                    )
                )
                source_mask_padding_loss = bool(
                    source_unified_action_args.get("mask_padding_loss", True)
                )
                source_action_sampling = resolve_action_sampling(
                    source_unified_action_args.get("action_sampling"),
                    source_fps=reader.info.get("target_fps"),
                )
                if not 0.0 <= source_max_padding_fraction <= 1.0:
                    raise ValueError("max_padding_fraction must be in [0, 1]")
            has_action = any(item["type"] == "action" for item in source_sequence)
            has_proprio = any(item["type"] == "proprio" for item in source_sequence)
            has_intrinsic = any(item["type"] == "intrinsic" for item in source_sequence)
            has_wrist_extrinsic = any(item["type"] == "wrist_extrinsic" for item in source_sequence)
            has_wrist_intrinsic = any(item["type"] == "wrist_intrinsic" for item in source_sequence)
            if has_action != self.predict_action:
                raise ValueError(
                    f"Source {source_config.get('name')!r}: sequence action item "
                    f"and predict_action={self.predict_action} must agree"
                )
            if has_proprio != self.use_proprio:
                raise ValueError(
                    f"Source {source_config.get('name')!r}: sequence proprio item "
                    f"and use_proprio={self.use_proprio} must agree"
                )
            if has_intrinsic != self.use_intrinsic:
                raise ValueError(
                    f"Source {source_config.get('name')!r}: sequence intrinsic item "
                    f"and use_intrinsic={self.use_intrinsic} must agree"
                )
            if has_wrist_extrinsic != self.use_wrist_extrinsic:
                raise ValueError(
                    f"Source {source_config.get('name')!r}: sequence wrist_extrinsic item "
                    f"and use_wrist_extrinsic={self.use_wrist_extrinsic} must agree"
                )
            if has_wrist_intrinsic != self.use_wrist_intrinsic:
                raise ValueError(
                    f"Source {source_config.get('name')!r}: sequence wrist_intrinsic item "
                    f"and use_wrist_intrinsic={self.use_wrist_intrinsic} must agree"
                )
            action_items = [
                item for item in source_sequence if item["type"] == "action"
            ]
            if self.predict_action and not any(item["loss"] for item in action_items):
                raise ValueError(
                    f"Source {source_config.get('name')!r} needs an action item with loss=true"
                )
            action_horizon = None
            if action_items:
                action_horizon = int(
                    action_items[0].get(
                        "horizon", source_unified_action_args.get("action_horizon", 1)
                    )
                )
                if action_horizon <= 0:
                    raise ValueError("Verse action horizon must be positive")
                for item in action_items:
                    item.setdefault("horizon", action_horizon)
                    if int(item["horizon"]) != action_horizon:
                        raise ValueError(
                            "All action entries in a Verse sequence must use one horizon"
                        )
                    if source_unified_action_codec is not None:
                        if item.get("frame", "current") != "current" or int(
                            item.get("frame_offset", 0)
                        ) != 0:
                            raise ValueError(
                                "Unified Verse action/proprio alignment requires frame=current"
                            )
                        if int(item.get("stride", 1)) != 1:
                            raise ValueError(
                                "Unified Verse chunks currently require stride=1"
                            )
            if resume_action_statistics is not None and source_unified_action_codec is not None:
                saved = resume_action_statistics
                name = source_config["name"]
                if (saved.get("source_slot_configs", {}).get(name) != slot_config
                        or saved.get("source_action_samplings", {}).get(name) != source_action_sampling
                        or saved.get("action_horizon") != action_horizon
                        or saved.get("max_padding_fraction") != source_max_padding_fraction
                        or saved.get("source_excluded_episode_ids", {}).get(name, [])
                        != list(resolve_excluded_episode_ids(source_config))):
                    raise ValueError(f"Full resume action configuration differs for {name!r}")
            source_subtask = merge_config(group_subtask, source_config.get("subtask"))
            min_episode_frames = int(source_subtask.get("min_sample_frames", 1))
            if min_episode_frames < 1:
                raise ValueError("subtask.min_sample_frames must be at least 1")
            has_configured_image_loss = any(
                item["type"] == "vae_image" and item["loss"]
                for item in source_sequence
            )
            if has_configured_image_loss != self.predict_wm:
                raise ValueError(
                    f"Source {source_config.get('name')!r}: sequence VAE loss item "
                    f"and predict_wm={self.predict_wm} must agree. Verse image "
                    "targets must be declared directly in sequence."
                )

            episode_ids = np.asarray(reader.episode_ids, dtype=np.int64)
            if len(episode_ids) == 0:
                raise ValueError(f"No episodes in {source_config['data_dir']}")
            excluded_episode_ids = resolve_excluded_episode_ids(
                source_config, episode_ids
            )
            if excluded_episode_ids:
                episode_ids = episode_ids[
                    ~np.isin(
                        episode_ids,
                        np.asarray(excluded_episode_ids, dtype=np.int64),
                    )
                ]
                if len(episode_ids) == 0:
                    raise ValueError(
                        f"Source {source_config.get('name')!r} excludes every episode"
                    )
            if source_unified_action_codec is not None:
                sample_counts = np.asarray(
                    [
                        valid_action_base_count(
                            reader.episode_lengths[int(ep)],
                            action_horizon=action_horizon,
                            max_padding_fraction=source_max_padding_fraction,
                            action_sampling=source_action_sampling,
                            sampling_origin=source_unified_action_codec.action_sampling_origin,
                        )
                        for ep in episode_ids
                    ],
                    dtype=np.int64,
                )
                keep = sample_counts > 0
                episode_ids = episode_ids[keep]
                sample_counts = sample_counts[keep]
                if len(episode_ids) == 0:
                    raise ValueError(
                        f"No episode in {source_config['data_dir']} satisfies "
                        f"max_padding_fraction={source_max_padding_fraction}"
                    )
            else:
                sample_counts = np.asarray(
                    [reader.episode_lengths[int(ep)] for ep in episode_ids],
                    dtype=np.int64,
                )
            # The threshold applies to complete episodes, never their segments.
            keep = np.asarray([
                reader.episode_lengths[int(ep)] >= min_episode_frames
                for ep in episode_ids
            ], dtype=bool)
            episode_ids, sample_counts = episode_ids[keep], sample_counts[keep]
            if not len(episode_ids):
                raise ValueError(
                    f"No episode in {source_config['data_dir']} satisfies "
                    f"subtask.min_sample_frames={min_episode_frames}"
                )
            episode_frame_cumsum = np.cumsum(
                sample_counts,
                dtype=np.int64,
            )
            frame_count = int(episode_frame_cumsum[-1])
            limit = source_config.get("num_used_data")
            if limit not in (None, "None"):
                frame_count = min(frame_count, int(limit))
            total_frames += frame_count
            raw_weights.append(float(source_config.get("weight", 1.0)))
            wrist_extrinsic_specs = extract_wrist_extrinsic_specs(
                source_sequence,
                legacy_wrist_camera=source_config.get("wrist_camera"),
            )
            self.sources.append(
                {
                    "name": source_config.get("name", f"source_{source_index}"),
                    "reader": reader,
                    "sequence": source_sequence,
                    "subtask": source_subtask,
                    "wrist_extrinsic_specs": wrist_extrinsic_specs,
                    "action_horizon": action_horizon,
                    "unified_action_args": source_unified_action_args,
                    "unified_action_codec": source_unified_action_codec,
                    "max_padding_fraction": source_max_padding_fraction,
                    "mask_padding_loss": source_mask_padding_loss,
                    "action_sampling": source_action_sampling,
                    "exclude_episode_ids": excluded_episode_ids,
                    "episode_ids": episode_ids,
                    "episode_frame_cumsum": episode_frame_cumsum,
                    "frame_count": frame_count,
                }
            )

        weights = np.asarray(raw_weights, dtype=np.float64)
        if np.any(weights < 0) or not np.any(weights > 0):
            raise ValueError("Verse source weights must be non-negative with at least one > 0")
        self.source_sampling_weights = weights / weights.sum()
        self.epoch_length = int(samples_per_epoch or total_frames)
        if self.epoch_length <= 0:
            raise ValueError("samples_per_epoch must be positive")
        self.epoch = 0
        self.set_epoch(self.shuffle_seed)

    @staticmethod
    def _safe_hash(value) -> int:
        digest = hashlib.sha256(repr(value).encode("utf-8")).hexdigest()
        return int(digest, 16) & 0xFFFFFFFFFFFFFFFF

    def set_epoch(self, seed=42):
        self.shuffle_seed = int(seed)
        self.epoch = 0
        self.data_paths_per_rank = range(
            self.local_rank, self.epoch_length, self.world_size
        )
        self.num_files_per_rank = len(self.data_paths_per_rank)

    def get_data_paths_per_worker(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            return self.data_paths_per_rank, 0
        return (
            self.data_paths_per_rank[worker_info.id :: worker_info.num_workers],
            worker_info.id,
        )

    def _sample_location(
        self, sample_index: int, epoch: int, resample_attempt: int = 0
    ):
        seed_parts = (epoch, sample_index, self.shuffle_seed)
        if resample_attempt:
            seed_parts = (*seed_parts, "resample", int(resample_attempt))
        rng = np.random.default_rng(self._safe_hash(seed_parts))
        source_index = int(rng.choice(len(self.sources), p=self.source_sampling_weights))
        source = self.sources[source_index]
        source_frame_index = int(rng.integers(source["frame_count"]))
        episode_position = int(
            np.searchsorted(
                source["episode_frame_cumsum"], source_frame_index, side="right"
            )
        )
        episode_index = int(source["episode_ids"][episode_position])
        previous_cumsum = (
            int(source["episode_frame_cumsum"][episode_position - 1])
            if episode_position > 0
            else 0
        )
        episode_sample_index = source_frame_index - previous_cumsum
        frame_index = episode_sample_index
        return source_index, episode_index, frame_index, rng

    _subtask_ranges = staticmethod(subtask_ranges)

    def _subtask_context(self, source, episode_index: int, frame_index: int) -> dict:
        return subtask_context(source["reader"], episode_index, frame_index, source["subtask"])

    def _resolve_value(self, source, episode_index, frame_index, subtask_context, keys):
        return resolve_value(source["reader"], episode_index, frame_index, subtask_context, keys)

    @staticmethod
    def _resolve_video_key(reader, keys) -> str | None:
        for key in _as_candidates(keys):
            resolved = reader.resolve_video_key(key)
            if resolved is not None:
                return resolved
        return None

    def _read_image(
        self,
        source,
        episode_index: int,
        frame_index: int,
        keys,
        image_cache=None,
    ):
        reader = source["reader"]
        camera_key = self._resolve_video_key(reader, keys)
        if camera_key is None:
            return None, None
        cache_key = (int(episode_index), int(frame_index), camera_key)
        if image_cache is not None and cache_key in image_cache:
            return image_cache[cache_key], camera_key
        try:
            frame = reader.read_video_window(
                episode_index, frame_index, camera_key, [0]
            )[0]
        except KeyError:
            if image_cache is not None:
                image_cache[cache_key] = None
            return None, camera_key
        image = self._image_to_rgb(frame)
        if image_cache is not None:
            image_cache[cache_key] = image
        return image, camera_key

    @staticmethod
    def _image_to_rgb(frame):
        if isinstance(frame, Image.Image):
            return frame.convert("RGB")
        array = np.asarray(frame)
        if array.ndim == 3 and array.shape[0] in {1, 3} and array.shape[-1] not in {1, 3}:
            array = np.moveaxis(array, 0, -1)
        if array.dtype != np.uint8:
            if np.issubdtype(array.dtype, np.floating) and array.max() <= 1.0:
                array = array * 255.0
            array = np.clip(array, 0, 255).astype(np.uint8)
        return Image.fromarray(array).convert("RGB")

    def _prefetch_images(self, source, episode_index, frame_index, context, cache):
        """Decode a sample's requested frames together, before image transforms."""
        if os.environ.get("UAM_VIDEO_BATCH_DECODE", "1") == "0":
            return
        reader = source["reader"]
        read_frames = getattr(reader, "read_video_frames", None)
        if read_frames is None:
            # Readers exposing only the legacy stacked-window API retain
            # their existing per-item reads.
            return
        by_camera = {}
        for item in source["sequence"]:
            if item["type"] not in {"vit_image", "vae_image"}:
                continue
            camera = self._resolve_video_key(reader, item.get("key"))
            if camera is None:
                continue
            index = self._item_frame_index(
                source, item, episode_index, frame_index, context
            )
            by_camera.setdefault(camera, {}).setdefault(index, None)
        for camera, indices in by_camera.items():
            if len(indices) < 2:
                continue  # The ordinary sample cache already handles one frame.
            try:
                frames = read_frames(
                    episode_index, 0, camera, indices
                )
            except KeyError:
                # An optional view may be missing only in part of an episode.
                # Let each sequence item retain its existing missing-view policy.
                continue
            for index, frame in zip(indices, frames):
                cache[(int(episode_index), int(index), camera)] = self._image_to_rgb(frame)

    def _item_frame_index(
        self,
        source,
        item,
        episode_index: int,
        frame_index: int,
        subtask_context: dict,
    ) -> int:
        reference = item.get("frame", "current")
        if reference == "current":
            resolved = int(frame_index)
        elif reference == "subtask_start":
            resolved = int(subtask_context["start_index"])
        elif reference == "subtask_end":
            resolved = int(subtask_context["end_index"])
        elif reference == "episode_end":
            resolved = source["reader"].episode_lengths[int(episode_index)] - 1
        elif isinstance(reference, (int, np.integer)):
            resolved = int(reference)
        else:
            raise ValueError(
                f"Unsupported frame selector {reference!r} for {item['name']!r}"
            )
        resolved += int(item.get("frame_offset", 0))
        lower = 0
        upper = source["reader"].episode_lengths[int(episode_index)] - 1
        if item.get("clamp_to_subtask", False):
            lower = max(lower, int(subtask_context["start_index"]))
            upper = min(upper, int(subtask_context["end_index"]))
        return min(max(resolved, lower), upper)

    def _prefetch_calibration_values(
        self,
        source,
        episode_index: int,
        frame_index: int,
        subtask_context: dict,
        frame_value_cache: dict,
    ) -> None:
        """Read head + wrist single-frame calibration columns in one Lance batch."""
        reader = source["reader"]
        if not hasattr(reader, "read_frame_columns"):
            return
        by_frame: dict[int, list[str]] = {}

        def add_key(fi: int, candidate_keys):
            for key in _as_candidates(candidate_keys):
                if key.startswith(("episode.", "subtask.")):
                    continue
                fk = key[len("frame."):] if key.startswith("frame.") else key
                if reader.has_frame_key(fk):
                    by_frame.setdefault(int(fi), []).append(fk)
                    break

        for item in source["sequence"]:
            item_type = item["type"]
            if item_type not in {"intrinsic", "wrist_extrinsic", "wrist_intrinsic"}:
                continue
            fi = self._item_frame_index(
                source, item, episode_index, frame_index, subtask_context
            )
            add_key(fi, item.get("key"))
            if item_type == "wrist_intrinsic" and item.get("image_size_key"):
                add_key(fi, item.get("image_size_key"))
        codec = source.get("unified_action_codec")
        if codec is not None and getattr(codec, "wrist_camera_relative", False):
            for spec in (source.get("wrist_extrinsic_specs") or {}).values():
                add_key(frame_index, spec.get("key"))
        for fi, keys in by_frame.items():
            unique_keys = [
                k for k in dict.fromkeys(keys) if (fi, k) not in frame_value_cache
            ]
            if len(unique_keys) < 2:
                continue
            columns = reader.read_frame_columns(episode_index, [fi], unique_keys)
            for k, vals in columns.items():
                if vals:
                    frame_value_cache[(fi, k)] = vals[0]

    def _read_single_frame_key(
        self,
        source,
        episode_index: int,
        frame_index: int,
        subtask_context: dict,
        keys,
        frame_value_cache: dict | None = None,
    ):
        reader = source["reader"]
        for key in _as_candidates(keys):
            if not key.startswith(("episode.", "subtask.")):
                fk = key[len("frame."):] if key.startswith("frame.") else key
                if frame_value_cache is not None and (int(frame_index), fk) in frame_value_cache:
                    val = frame_value_cache[(int(frame_index), fk)]
                    if not _is_missing(val):
                        return val
                    continue
            val = self._resolve_value(
                source, episode_index, frame_index, subtask_context, key
            )
            if not _is_missing(val):
                return val
        return None

    def _read_intrinsic(
        self,
        source,
        item,
        episode_index: int,
        frame_index: int,
        subtask_context: dict,
        frame_value_cache: dict | None = None,
    ) -> np.ndarray:
        value = self._read_single_frame_key(
            source,
            episode_index,
            frame_index,
            subtask_context,
            item.get("key"),
            frame_value_cache=frame_value_cache,
        )
        if _is_missing(value):
            raise _ResampleSample(
                f"Missing intrinsic {item.get('key')!r} for source "
                f"{source['name']!r}, episode {episode_index}, frame {frame_index}"
            )
        value = np.asarray(value, dtype=np.float32)
        indices = _as_int_list(item.get("indices"))
        if indices:
            value = value[indices]
        encoding = item.get("encoding", "raw")
        if encoding == "raw":
            return value
        if encoding != "normalized_pinhole_4d":
            raise ValueError(f"Unsupported intrinsic encoding {encoding!r}")
        if value.size != 9:
            raise ValueError("normalized_pinhole_4d expects a row-major 3x3 matrix")
        image_size = item.get("image_size")
        if not isinstance(image_size, Sequence) or len(image_size) != 2:
            raise ValueError(
                f"Intrinsic item {item['name']!r} needs image_size: [width, height]"
            )
        width, height = map(float, image_size)
        matrix = value.reshape(3, 3)
        return np.asarray(
            [
                matrix[0, 0] / width,
                matrix[1, 1] / height,
                2.0 * matrix[0, 2] / width - 1.0,
                2.0 * matrix[1, 2] / height - 1.0,
            ],
            dtype=np.float32,
        )

    def _encode_unified_action(
        self,
        source,
        action_item,
        episode_index: int,
        frame_index: int,
        subtask_context: dict,
        *,
        wrist_extrinsics: dict[str, np.ndarray | None] | None = None,
    ) -> dict[str, np.ndarray]:
        horizon = int(action_item["horizon"])
        codec = source["unified_action_codec"]
        max_padding_fraction = source["max_padding_fraction"]
        episode_length = source["reader"].episode_lengths[int(episode_index)]
        upper = episode_length - 1
        if action_item.get("clamp_to_subtask", False):
            upper = min(upper, int(subtask_context["end_index"]))
        upper = action_end_index(action_item, subtask_context.get("windows", {}), upper)
        if upper < int(frame_index):
            raise _ResampleSample("Action chunk starts after its configured upper bound")
        # Fractional first targets need action[t-1]. Keep current proprio and
        # reference transforms at t by rebasing the codec, not by shifting t.
        sampling = source.get("action_sampling") or {}
        history = int(codec.action_sampling_origin == ACTION_SAMPLING_ORIGIN
                      and float(sampling.get("step", 1.0)) < 1.0 and frame_index > 0)
        read_start = int(frame_index) - history
        available_length = upper - read_start + 1
        positions, valid = action_sample_positions(
            available_length,
            base_index=history,
            action_horizon=horizon,
            action_sampling=source.get("action_sampling"),
            sampling_origin=codec.action_sampling_origin,
        )
        valid_steps = int(np.count_nonzero(valid))
        minimum_real = minimum_real_action_steps(
            horizon, max_padding_fraction
        )
        if valid_steps < minimum_real:
            raise _ResampleSample(
                f"Action chunk has {valid_steps}/{horizon} real steps, below "
                f"max_padding_fraction={max_padding_fraction}"
            )
        action_length = max(history + 1, int(np.ceil(np.max(positions))) + 1)
        # A derived camera action uses the next frame's extrinsic, matching
        # datasets storing EEF action[t] = state[t+1]. Keep that endpoint
        # past the subtask for interpolation, bounded only by the episode.
        # action_length separately preserves the sampling and loss boundary.
        camera_slots = [
            slot for slot in codec.slots
            if slot.get("input_type") == "camera_extrinsic"
            and (slot.get("action") or {}).get("key")
        ]
        camera_context_keys = {
            slot[kind]["key"] for slot in camera_slots
            for kind in ("proprio", "action")
            if (slot.get(kind) or {}).get("key")
        }
        extra_frames = max(
            (int(slot.get("action_frame_offset", 0)) for slot in camera_slots),
            default=0,
        )
        read_length = min(episode_length - read_start, action_length + extra_frames)
        indices = list(range(read_start, read_start + read_length))
        action_indices = indices[:action_length]
        frame = {}
        reader = source["reader"]
        columns = None
        batch_columns = (
            os.environ.get("UAM_VERSE_BATCH_FRAME_COLUMNS", "0") == "1"
            and hasattr(reader, "read_frame_columns")
        )
        for slot in codec.slots:
            for kind in ("proprio", "action"):
                value_config = slot.get(kind)
                if not value_config:
                    continue
                key = value_config.get("key")
                if key in frame:
                    continue
                if not key:
                    if slot.get("allow_missing", False) or not value_config.get(
                        "required", True
                    ):
                        continue
                    raise KeyError(
                        f"Missing configured Verse {kind} key for slot "
                        f"{slot['name']!r}"
                    )
                if not reader.has_frame_key(key):
                    if slot.get("allow_missing", False) or not value_config.get(
                        "required", True
                    ):
                        continue
                    raise KeyError(
                        f"Missing configured Verse frame feature {key!r}"
                    )
                if batch_columns and columns is None:
                    # Read all available features for this exact window once.
                    # Required/optional/null handling below retains slot order.
                    keys = list(dict.fromkeys(
                        config["key"]
                        for candidate in codec.slots
                        for candidate_kind in ("proprio", "action")
                        if (config := candidate.get(candidate_kind))
                        and config.get("key") and reader.has_frame_key(config["key"])
                    ))
                    keys.extend(
                        reference_key for candidate in codec.slots
                        if (reference_key := candidate.get("reference_transform_key"))
                        and reference_key not in keys
                    )
                    columns = reader.read_frame_columns(episode_index, indices, keys)
                key_indices = indices if key in camera_context_keys else action_indices
                values = (columns[key][:len(key_indices)] if columns is not None else
                          reader.read_frame_values(episode_index, key_indices, key))
                if any(value is None for value in values):
                    if slot.get("allow_missing", False) or not value_config.get(
                        "required", True
                    ):
                        continue
                    raise _ResampleSample(
                        f"Null value in required Verse feature {key!r} for "
                        f"episode {episode_index}"
                    )
                frame[key] = np.stack(values).astype(np.float32)
        for slot in codec.slots:
            key = slot.get("reference_transform_key")
            if not key or key in frame:
                continue
            values = (columns[key][:action_length] if columns is not None else
                      reader.read_frame_values(episode_index, action_indices, key))
            if any(value is None for value in values):
                raise _ResampleSample(
                    f"Null reference transform {key!r} for episode {episode_index}"
                )
            frame[key] = np.stack(values).astype(np.float32)
        return codec.encode(
            frame,
            base_index=history,
            action_horizon=horizon,
            mask_padding_loss=source["mask_padding_loss"],
            normalize=True,
            action_sampling=source.get("action_sampling"),
            action_length=action_length,
            wrist_extrinsics=wrist_extrinsics,
        )

    @staticmethod
    def _offsets(item) -> list[int]:
        if "offsets" in item:
            return [int(offset) for offset in item["offsets"]]
        horizon = int(item.get("horizon", 1))
        stride = int(item.get("stride", 1))
        return [index * stride for index in range(horizon)]

    def _read_frame_sequence(
        self, source, item, episode_index: int, frame_index: int, subtask_context: dict
    ):
        reader = source["reader"]
        key = next(
            (key for key in _as_candidates(item.get("key")) if reader.has_frame_key(key)),
            None,
        )
        if key is None:
            raise KeyError(
                f"No frame key for {item['name']!r} in source {source['name']!r}"
            )
        max_frame = (
            subtask_context["end_index"]
            if item.get("clamp_to_subtask", True)
            else None
        )
        max_frame = action_end_index(
            item, subtask_context.get("windows", {}),
            reader.episode_lengths[int(episode_index)] - 1 if max_frame is None else max_frame,
        )
        return reader.read_frame_window(
            episode_index,
            frame_index,
            key,
            self._offsets(item),
            max_frame_index=max_frame,
        )

    def _build_sequence(
        self,
        source,
        episode_index: int,
        frame_index: int,
        subtask_context: dict,
        rng,
    ):
        data = self._init_data()
        # Resolve text before decoding images so a configured resample is cheap.
        selected_texts = {}
        windows = {}
        for item in source["sequence"]:
            if item["type"] != "text":
                continue
            try:
                result = sample_prompt(
                    source["reader"], item, episode_index, frame_index,
                    source["subtask"], rng,
                )
            except MissingPrompt as exc:
                raise _ResampleSample(str(exc)) from exc
            selected_texts[item["name"]] = (result.text, result.variant)
            windows[f"{item['name']}.window"] = result.window
        # Sample-local context; never store a sampled window on the shared source.
        subtask_context = {**subtask_context, "windows": windows}
        data["_text_windows"] = {
            name: [{key: entry[key] for key in ("index", "start_index", "end_index")}
                   for entry in window]
            for name, window in windows.items()
        }
        # ViT and VAE often consume the same current camera frame. Keep decoded
        # images only for this sample so they share one MP4 seek/decode without
        # growing the persistent worker cache.
        image_cache = {}
        frame_value_cache = {}
        view_image_sizes = {}
        parsed_wrist_extrinsics = {}
        augmentation = getattr(self, "image_augmentation", None)
        crop_geometry = {}
        self._prefetch_images(
            source, episode_index, frame_index, subtask_context, image_cache
        )
        self._prefetch_calibration_values(
            source, episode_index, frame_index, subtask_context, frame_value_cache
        )
        missing_views = []
        selected_text = None
        text_variant = None
        target_key = None
        unified_encoded = None
        unified_codec = source.get("unified_action_codec")
        unified_action_item = next(
            (item for item in source["sequence"] if item["type"] == "action"),
            None,
        )

        def set_plan_fields(start_index, item):
            for plan_item in data["sequence_plan"][start_index:]:
                plan_item["log_name"] = item["name"]
                for field in (
                    "attention_mode",
                    "chat_role",
                    "split_start",
                    "split_end",
                ):
                    if field in item:
                        plan_item[field] = item[field]
                if "position_advance" in item:
                    plan_item["position_advance"] = int(item["position_advance"])

        for item in source["sequence"]:
            if item["type"] == "vit_image":
                item_frame_index = self._item_frame_index(
                    source, item, episode_index, frame_index, subtask_context
                )
                image, _ = self._read_image(
                    source,
                    episode_index,
                    item_frame_index,
                    item.get("key"),
                    image_cache,
                )
                if image is None:
                    if not item.get("optional", False):
                        raise KeyError(
                            f"Required ViT view {item['name']!r} is unavailable in "
                            f"source {source['name']!r}; candidates={item.get('key')!r}"
                        )
                    missing_views.append(item["name"])
                    data = self._add_image(
                        data,
                        None,
                        need_loss=False,
                        need_vae=False,
                        need_vit=True,
                        enable_cfg=True,
                        force_dropout=True,
                    )
                else:
                    view_image_sizes[item["name"]] = (image.width, image.height)
                    if augmentation is not None:
                        image, geometry = augmentation(image, rng)
                        crop_geometry[item["name"]] = (item_frame_index, geometry)
                    data = self._add_image(
                        data,
                        image,
                        need_loss=False,
                        need_vae=False,
                        need_vit=True,
                        enable_cfg=bool(item.get("random_mask", False)),
                    )
                set_plan_fields(len(data["sequence_plan"]) - 1, item)
            elif item["type"] == "text":
                text, text_variant = selected_texts[item["name"]]
                # Keep the exact concise/detail variant used to build the token
                # sequence. Runtime image logging consumes this through the
                # packed sample metadata; reconstructing it later could choose
                # a different random variant.
                selected_text = text
                data = self._add_text(
                    data,
                    text,
                    need_loss=bool(item["loss"]),
                    enable_cfg=bool(item.get("random_mask", False)),
                    next_token_label=(
                        self.start_of_image
                        if item.get("predict_vision_start", True)
                        else None
                    ),
                )
                set_plan_fields(len(data["sequence_plan"]) - 1, item)
            elif item["type"] == "vae_image":
                item_frame_index = self._item_frame_index(
                    source, item, episode_index, frame_index, subtask_context
                )
                image, image_key = self._read_image(
                    source,
                    episode_index,
                    item_frame_index,
                    item.get("key"),
                    image_cache,
                )
                if image is None:
                    raise KeyError(
                        f"Required VAE view {item['name']!r} is unavailable in "
                        f"source {source['name']!r}; candidates={item.get('key')!r}"
                    )
                plan_start = len(data["sequence_plan"])
                data = self._add_image(
                    data,
                    image,
                    need_loss=bool(item["loss"]),
                    need_vae=bool(item.get("condition", not item["loss"])),
                    need_vit=False,
                    enable_cfg=bool(item.get("random_mask", False)),
                    need_vae_type=item.get("vae_type", "clean"),
                    noised_image_type=item.get("noise_type", "noised_image"),
                )
                set_plan_fields(plan_start, item)
                if item["loss"]:
                    target_key = image_key
                    data["_wm_target_frame_index"] = item_frame_index
            elif item["type"] == "intrinsic":
                item_frame_index = self._item_frame_index(
                    source, item, episode_index, frame_index, subtask_context
                )
                values = self._read_intrinsic(
                    source,
                    item,
                    episode_index,
                    item_frame_index,
                    subtask_context,
                    frame_value_cache=frame_value_cache,
                )
                if augmentation is not None and augmentation.crop_enabled:
                    crop_frame, geometry = crop_geometry[augmentation.intrinsic_view]
                    if crop_frame != item_frame_index:
                        raise ValueError("Crop and intrinsic must refer to the same frame")
                    values = augmentation.adjust_intrinsic(values, geometry)
                plan_start = len(data["sequence_plan"])
                data = self._add_intrinsic(
                    data,
                    values,
                    split_start=bool(item.get("split_start", True)),
                    split_end=bool(item.get("split_end", True)),
                )
                set_plan_fields(plan_start, item)
            elif item["type"] == "wrist_extrinsic":
                side = item["side"]
                view_name = item.get("view")
                item_frame_index = self._item_frame_index(
                    source, item, episode_index, frame_index, subtask_context
                )
                mount = None
                if item.get("key") and (not view_name or view_name not in missing_views):
                    raw_m = self._read_single_frame_key(
                        source,
                        episode_index,
                        item_frame_index,
                        subtask_context,
                        item.get("key"),
                        frame_value_cache=frame_value_cache,
                    )
                    mount = parse_wrist_extrinsic_matrix(
                        raw_m,
                        convention=item.get("convention", "T_camera_tcp"),
                        tcp_offset=item.get("tcp_offset"),
                    )
                parsed_wrist_extrinsics[side] = mount
                plan_start = len(data["sequence_plan"])
                if mount is None:
                    if not item.get("optional", True):
                        raise _ResampleSample(
                            f"Missing/invalid wrist_extrinsic {item['name']!r} for "
                            f"source {source['name']!r}, episode {episode_index}, frame {item_frame_index}"
                        )
                    data = self._add_wrist_extrinsic(
                        data,
                        None,
                        side=side,
                        split_start=bool(item.get("split_start", False)),
                        split_end=bool(item.get("split_end", False)),
                        force_dropout=True,
                    )
                else:
                    data = self._add_wrist_extrinsic(
                        data,
                        encode_wrist_extrinsic_3_6d(mount),
                        side=side,
                        split_start=bool(item.get("split_start", False)),
                        split_end=bool(item.get("split_end", False)),
                        force_dropout=False,
                    )
                set_plan_fields(plan_start, item)
            elif item["type"] == "wrist_intrinsic":
                side = item["side"]
                view_name = item.get("view")
                item_frame_index = self._item_frame_index(
                    source, item, episode_index, frame_index, subtask_context
                )
                values = None
                if item.get("key") and (not view_name or view_name not in missing_views):
                    raw_k = self._read_single_frame_key(
                        source,
                        episode_index,
                        item_frame_index,
                        subtask_context,
                        item.get("key"),
                        frame_value_cache=frame_value_cache,
                    )
                    raw_size = None
                    if item.get("image_size_key"):
                        raw_size = self._read_single_frame_key(
                            source,
                            episode_index,
                            item_frame_index,
                            subtask_context,
                            item.get("image_size_key"),
                            frame_value_cache=frame_value_cache,
                        )
                    values = parse_wrist_intrinsic_4d(
                        raw_k,
                        image_size=item.get("image_size"),
                        raw_image_size=raw_size,
                        actual_image_size=view_image_sizes.get(view_name) if view_name else None,
                    )
                    if values is not None and augmentation is not None and augmentation.crop_enabled:
                        if view_name not in crop_geometry:
                            raise ValueError(
                                f"Missing crop geometry for wrist_intrinsic view {view_name!r}"
                            )
                        crop_frame, geometry = crop_geometry[view_name]
                        if crop_frame != item_frame_index:
                            raise ValueError("Crop and wrist_intrinsic must refer to the same frame")
                        values = augmentation.adjust_intrinsic(values, geometry)
                plan_start = len(data["sequence_plan"])
                if values is None:
                    if not item.get("optional", True):
                        raise _ResampleSample(
                            f"Missing/invalid wrist_intrinsic {item['name']!r} for "
                            f"source {source['name']!r}, episode {episode_index}, frame {item_frame_index}"
                        )
                    data = self._add_wrist_intrinsic(
                        data,
                        None,
                        side=side,
                        split_start=bool(item.get("split_start", False)),
                        split_end=bool(item.get("split_end", False)),
                        force_dropout=True,
                    )
                else:
                    data = self._add_wrist_intrinsic(
                        data,
                        values,
                        side=side,
                        split_start=bool(item.get("split_start", False)),
                        split_end=bool(item.get("split_end", False)),
                        force_dropout=False,
                    )
                set_plan_fields(plan_start, item)
            elif item["type"] == "proprio":
                if unified_codec is not None:
                    if unified_encoded is None:
                        sample_wrist_extrinsics = None
                        if getattr(unified_codec, "wrist_camera_relative", False):
                            sample_wrist_extrinsics = dict(parsed_wrist_extrinsics)
                            for side, spec in (source.get("wrist_extrinsic_specs") or {}).items():
                                if side in sample_wrist_extrinsics:
                                    continue
                                view_name = spec.get("view")
                                if view_name and view_name in missing_views:
                                    sample_wrist_extrinsics[side] = None
                                    continue
                                raw_m = self._read_single_frame_key(
                                    source,
                                    episode_index,
                                    frame_index,
                                    subtask_context,
                                    spec.get("key"),
                                    frame_value_cache=frame_value_cache,
                                )
                                sample_wrist_extrinsics[side] = parse_wrist_extrinsic_matrix(
                                    raw_m,
                                    convention=spec.get("convention", "T_camera_tcp"),
                                    tcp_offset=spec.get("tcp_offset"),
                                )
                        unified_encoded = self._encode_unified_action(
                            source,
                            unified_action_item,
                            episode_index,
                            frame_index,
                            subtask_context,
                            wrist_extrinsics=sample_wrist_extrinsics,
                        )
                    values = unified_encoded["proprio"]
                else:
                    values = self._read_frame_sequence(
                        source, item, episode_index, frame_index, subtask_context
                    )
                plan_start = len(data["sequence_plan"])
                data = self._add_proprio(
                    data,
                    values,
                    split_start=bool(item.get("split_start", True)),
                    split_end=bool(item.get("split_end", True)),
                )
                set_plan_fields(plan_start, item)
            elif item["type"] == "action":
                action_loss_mask = None
                if unified_codec is not None:
                    if unified_encoded is None:
                        sample_wrist_extrinsics = None
                        if getattr(unified_codec, "wrist_camera_relative", False):
                            sample_wrist_extrinsics = dict(parsed_wrist_extrinsics)
                            for side, spec in (source.get("wrist_extrinsic_specs") or {}).items():
                                if side in sample_wrist_extrinsics:
                                    continue
                                view_name = spec.get("view")
                                if view_name and view_name in missing_views:
                                    sample_wrist_extrinsics[side] = None
                                    continue
                                raw_m = self._read_single_frame_key(
                                    source,
                                    episode_index,
                                    frame_index,
                                    subtask_context,
                                    spec.get("key"),
                                    frame_value_cache=frame_value_cache,
                                )
                                sample_wrist_extrinsics[side] = parse_wrist_extrinsic_matrix(
                                    raw_m,
                                    convention=spec.get("convention", "T_camera_tcp"),
                                    tcp_offset=spec.get("tcp_offset"),
                                )
                        unified_encoded = self._encode_unified_action(
                            source,
                            item,
                            episode_index,
                            frame_index,
                            subtask_context,
                            wrist_extrinsics=sample_wrist_extrinsics,
                        )
                    values = unified_encoded["action"]
                    action_loss_mask = unified_encoded["action_loss_mask"]
                    data["_valid_action_steps"] = int(
                        np.count_nonzero(unified_encoded["valid_action_steps"])
                    )
                else:
                    values = self._read_frame_sequence(
                        source, item, episode_index, frame_index, subtask_context
                    )
                plan_start = len(data["sequence_plan"])
                data = self._add_action(
                    data,
                    values,
                    need_loss=bool(item["loss"]),
                    action_loss_dim_mask=action_loss_mask,
                    split_start=bool(item.get("split_start", True)),
                    split_end=bool(item.get("split_end", True)),
                )
                set_plan_fields(plan_start, item)

        return data, missing_views, selected_text, text_variant, target_key

    def __iter__(self):
        from ..verse.reader_memory import worker_memory_maintenance

        maintenance = worker_memory_maintenance()
        paths, worker_id = self.get_data_paths_per_worker()
        row_start_id = 0
        if self.data_status is not None:
            row_start_id = self.data_status[worker_id] + 1
        print(
            f"rank-{self.local_rank} worker-{worker_id} dataset-{self.dataset_name}: "
            f"resuming data at row#{row_start_id}"
        )
        while True:
            for row_index, sample_index in enumerate(
                paths[row_start_id:], start=row_start_id
            ):
                for resample_attempt in range(100):
                    source_index, episode_index, frame_index, rng = (
                        self._sample_location(
                            int(sample_index), self.epoch, resample_attempt
                        )
                    )
                    source = self.sources[source_index]
                    subtask_context = self._subtask_context(
                        source, episode_index, frame_index
                    )
                    try:
                        (
                            data,
                            missing_views,
                            selected_text,
                            text_variant,
                            target_key,
                        ) = self._build_sequence(
                            source,
                            episode_index,
                            frame_index,
                            subtask_context,
                            rng,
                        )
                    except (_ResampleSample, VideoDecodeError) as exc:
                        logger.warning(
                            "event=resample source=%s episode=%s frame=%s attempt=%s reason=%s",
                            source["name"], episode_index, frame_index, resample_attempt, exc,
                        )
                        continue
                    break
                else:
                    raise RuntimeError(
                        f"Unable to sample valid data after 100 attempts for "
                        f"dataset row {row_index}"
                    )
                data["data_indexes"] = {
                    "data_indexes": row_index,
                    "worker_id": worker_id,
                    "dataset_name": self.dataset_name,
                    "source_name": source["name"],
                    "source_dataset_index": source_index,
                    "global_sample_index": int(sample_index),
                    "sampling_epoch": self.epoch,
                    "episode_index": episode_index,
                    "frame_index": frame_index,
                    "future_frame_index": (
                        data.pop("_wm_target_frame_index", None)
                    ),
                    "subtask_index": subtask_context["index"],
                    "subtask_end_index": subtask_context["end_index"],
                    "is_last_subtask": subtask_context["is_last"],
                    "lang": selected_text or "",
                    "text_variant": text_variant,
                    "text_windows": data.pop("_text_windows", {}),
                    "forced_dropout_modalities": missing_views,
                    "target_video_key": target_key,
                    "has_mse": self.predict_wm,
                    "predict_action": self.predict_action,
                    "valid_action_steps": data.pop("_valid_action_steps", None),
                }
                yield data
                maintenance.after_sample()
            row_start_id = 0
            self.epoch += 1
            print(
                f"{self.dataset_name} repeat in rank-{self.local_rank} worker-{worker_id}"
            )
