"""Prepare exact training q01/q99 statistics, with optional audit diagnostics."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import yaml

from ..action_space import (
    _as_int_list,
    compute_statistics,
    resolve_action_sampling,
    resolve_unified_action_config,
    statistics_match_action_config,
)
from ..statistics_sampling import sampling_policy, select_episodes
from .reader import VerseFlowLanceReader
from .sequence import normalize_sequence_config, resolve_sequence_config
from .sources import load_dataset_sources, resolve_excluded_episode_ids
from .wrist_calibration import extract_wrist_extrinsic_specs, parse_wrist_extrinsic_batch


class _VerseEpisodeReader:
    """Expose whole Verse episodes through the codec statistics interface."""

    def __init__(
        self,
        source: dict,
        source_slot_config: dict,
        canonical_slot_config: dict,
        *,
        video_backend: str,
        statistics_sampling: dict | None = None,
        wrist_extrinsic_specs: dict | None = None,
    ):
        self.reader = VerseFlowLanceReader(
            source["data_dir"],
            manifest_file=source.get("manifest_file"),
            lance_versions=source.get("lance_versions"),
            decoder_cache_size=1,
            video_backend=source.get("video_backend", video_backend),
            validate_release=bool(source.get("validate_release", True)),
        )
        excluded_episode_ids = set(
            resolve_excluded_episode_ids(source, self.reader.episode_ids)
        )
        self.episode_lengths = {
            int(episode_id): int(length)
            for episode_id, length in self.reader.episode_lengths.items()
            if int(episode_id) not in excluded_episode_ids
        }
        if not self.episode_lengths:
            raise ValueError(
                f"Source {source.get('name')!r} excludes every episode from statistics"
            )
        self.episode_lengths, self.statistics_sampling_metadata = select_episodes(
            self.episode_lengths, source["name"], statistics_sampling
        )
        self.statistics_slot_config = copy.deepcopy(canonical_slot_config)
        canonical_by_slot = {
            slot["name"]: slot for slot in self.statistics_slot_config["slots"]
        }
        self.key_mappings = []
        reference_mappings = {}
        for slot in source_slot_config["slots"]:
            canonical_slot = canonical_by_slot[slot["name"]]
            normalization = slot.get("normalization", {})
            if isinstance(normalization, dict) and normalization.get("scope") == "embodiment":
                canonical_slot["normalization"]["group"] = normalization["group"]
            if "tcp_offset_eef_m" in slot:
                canonical_slot["tcp_offset_eef_m"] = copy.deepcopy(slot["tcp_offset_eef_m"])
            # Presence is source-specific (for example, single-arm or partial-slot datasets).
            canonical_slot["allow_missing"] = bool(slot.get("allow_missing", False))
            if slot.get("source_layout_override", False):
                # Keep the source's sparse target and native indices while
                # retaining the common slot name, relation and normalization.
                if not set(_as_int_list(slot["target"])).issubset(
                    _as_int_list(canonical_slot["target"])
                ):
                    raise ValueError(
                        f"Source {source['name']!r} slot {slot['name']!r} "
                        "targets dimensions outside its canonical block"
                    )
                canonical_slot["target"] = copy.deepcopy(slot["target"])
                canonical_slot["normalization"]["components"] = copy.deepcopy(
                    slot["normalization"]["components"]
                )
                for kind in ("proprio", "action"):
                    canonical_slot[kind]["indices"] = copy.deepcopy(
                        slot[kind]["indices"]
                    )
            for kind in ("proprio", "action"):
                native = slot.get(kind)
                canonical = canonical_slot.get(kind)
                if native is None or canonical is None:
                    continue
                native_key = native.get("key")
                if not native_key or not self.reader.has_frame_key(native_key):
                    if slot.get("allow_missing", False) or not native.get(
                        "required", True
                    ):
                        continue
                    raise KeyError(
                        f"Source {source['name']!r} is missing configured "
                        f"statistics key {native_key!r}"
                    )
                self.key_mappings.append((native_key, canonical["key"]))
            reference_key = slot.get("reference_transform_key")
            if reference_key:
                if not self.reader.has_frame_key(reference_key):
                    raise KeyError(f"Missing reference transform feature {reference_key!r}")
                # Preserve shared-reference identity so the statistics codec
                # can use the same raw-source wrist shortcut as training.
                if reference_key not in reference_mappings:
                    reference_mappings[reference_key] = f"__slot__.{slot['name']}.reference_transform"
                    self.key_mappings.append((reference_key, reference_mappings[reference_key]))
                canonical_key = reference_mappings[reference_key]
                canonical_slot["reference_transform_key"] = canonical_key
        self.wrist_extrinsic_mappings = {}
        if source_slot_config.get("wrist_camera_relative", False) and wrist_extrinsic_specs:
            for side, spec in wrist_extrinsic_specs.items():
                native_key = spec.get("key")
                if native_key and self.reader.has_frame_key(native_key):
                    self.wrist_extrinsic_mappings[side] = (
                        native_key,
                        spec.get("convention", "T_camera_tcp"),
                        spec.get("tcp_offset"),
                    )

    def read_episode(self, episode_index: int) -> dict[str, np.ndarray]:
        length = self.episode_lengths[int(episode_index)]
        indices = range(length)
        frame = {}
        # Share one projection/filter/row-validation pass across all native
        # columns instead of scanning the same episode once per column.
        requested_keys = [native for native, _ in self.key_mappings]
        wrist_mappings = getattr(self, "wrist_extrinsic_mappings", {})
        for native_key, _, _ in wrist_mappings.values():
            requested_keys.append(native_key)
        native_cache = self.reader.read_frame_columns(
            episode_index, indices, requested_keys
        )
        for native_key, canonical_key in self.key_mappings:
            values = native_cache[native_key]
            if any(value is None for value in values):
                raise ValueError(
                    f"Null value in Verse action/statistics feature {native_key!r}, "
                    f"episode {episode_index}"
                )
            frame[canonical_key] = np.asarray(values, dtype=np.float32)
        for side, (native_key, convention, tcp_offset) in wrist_mappings.items():
            frame[f"__wrist_extrinsic__.{side}"] = parse_wrist_extrinsic_batch(
                native_cache[native_key],
                convention=convention,
                tcp_offset=tcp_offset,
            )
        return frame

    def close(self) -> None:
        self.reader.close()


def _build_verse_episode_readers(reader_specs: list[dict]) -> list[_VerseEpisodeReader]:
    """Build Lance readers inside each spawned statistics worker."""

    return [_VerseEpisodeReader(**spec) for spec in reader_specs]


def _canonical_slot_config(slot_config: dict) -> dict:
    canonical = copy.deepcopy(slot_config)
    for slot in canonical["slots"]:
        # Input coordinate conversion is source-specific, like native keys.
        # The per-reader codec keeps it; output semantics must still match.
        slot.pop("reference_transform_key", None)
        slot.pop("tcp_offset_eef_m", None)
        for kind in ("proprio", "action"):
            source = slot.get(kind)
            if source is not None:
                source["key"] = f"__slot__.{slot['name']}.{kind}"
    return canonical


def _slot_semantics_config(slot_config: dict) -> dict:
    """Compare shared slot behavior while allowing declared source layouts."""

    semantics = _canonical_slot_config(slot_config)
    for slot in semantics["slots"]:
        # Optional native fields do not change the shared output semantics.
        slot.pop("allow_missing", None)
        normalization = slot.get("normalization", {})
        if isinstance(normalization, dict) and normalization.get("scope") == "embodiment":
            # Inventory-owned population names may vary without changing labels.
            normalization.pop("group", None)
        if not slot.get("source_layout_override", False):
            continue
        slot.pop("target", None)
        slot["normalization"].pop("components", None)
        for kind in ("proprio", "action"):
            slot[kind].pop("indices", None)
    return semantics


def _source_manifest_fps(source: dict) -> float | None:
    data_dir = Path(source["data_dir"]).expanduser()
    configured = source.get("manifest_file")
    candidates = [configured] if configured else ["dataset.json", "info.json"]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if not path.is_absolute():
            path = data_dir / path
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            # Native-rate / explicit-step sampling also supports releases
            # with variable timing and no single dataset-wide frame rate.
            raw_fps = payload.get("target_fps")
            if raw_fps is None:
                return None
            fps = float(raw_fps)
            if np.isfinite(fps) and fps > 0:
                return fps
            raise ValueError(
                f"Verse source {source['name']!r} has invalid target_fps in {path}"
            )
    raise FileNotFoundError(
        f"Verse source {source['name']!r} has no dataset.json/info.json manifest"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-config", required=True)
    parser.add_argument("--dataset-group", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="CPU processes used to scan episodes; GPUs are not used.",
    )
    parser.add_argument(
        "--include-diagnostics",
        action="store_true",
        help="Also compute audit-only adjacent gaps and per-horizon magnitudes.",
    )
    parser.add_argument("--sample-ratio", type=float, default=None,
                        help="Fraction of whole episodes per source; omitted accepts valid sampled caches, otherwise scans all.")
    parser.add_argument("--sample-min-episodes", type=int, default=128)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--max-spool-gib", type=float, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--check-only", action="store_true",
                        help="Validate the existing cache without scanning or writing any statistics.")
    args = parser.parse_args()
    if args.check_only and args.force:
        parser.error("--check-only cannot be combined with --force")

    requested_policy = None
    if args.sample_ratio is not None:
        try:
            requested_policy = sampling_policy(args.sample_ratio, args.sample_min_episodes, args.sample_seed)
        except ValueError as error:
            parser.error(str(error))
    sampled = requested_policy is not None and requested_policy["mode"] != "all"
    if sampled and args.include_diagnostics:
        parser.error("Sampled statistics currently support normalization only; omit --include-diagnostics")
    if args.max_spool_gib is not None and (not math.isfinite(args.max_spool_gib) or args.max_spool_gib <= 0):
        parser.error("--max-spool-gib must be positive and finite")
    if args.num_workers < 1:
        parser.error("--num-workers must be at least 1")
    output = Path(args.output).expanduser()
    cached_statistics = None
    if output.is_file() and not args.force:
        try:
            cached_statistics = json.loads(output.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            print(
                f"Existing unified action statistics cannot be read ({error}); "
                f"{'checking only' if args.check_only else 'recomputing'}: {output}"
            )

    config_path = Path(args.dataset_config).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    group = config[args.dataset_group]
    unified_args = group.get("unified_action_args")
    if not unified_args:
        raise ValueError("Verse statistics require unified_action_args")
    sources, _ = load_dataset_sources(
        group["dataset_list_file"], config_dir=config_path.parent
    )
    sources = [source for source in sources if source["weight"] > 0]
    source_names = [str(source.get("name", "")).strip() for source in sources]
    if any(not name for name in source_names):
        raise ValueError("Every Verse statistics source needs a non-empty name")
    duplicate_names = sorted(
        name for name in set(source_names) if source_names.count(name) > 1
    )
    if duplicate_names:
        raise ValueError(
            f"Verse statistics source names must be unique: {duplicate_names}"
        )
    resolved_args = [
        resolve_unified_action_config(
            unified_args, source.get("unified_action_args"),
            tcp_offset_eef_m=source.get("tcp_offset_eef_m"),
        )
        for source in sources
    ]
    canonical_slot_config = _canonical_slot_config(
        resolved_args[0]["slot_config"]
    )
    for source, current_args in zip(sources, resolved_args, strict=True):
        for shared_key in ("action_horizon", "max_padding_fraction"):
            if current_args.get(shared_key) != resolved_args[0].get(shared_key):
                raise ValueError(
                    f"Source {source['name']!r} overrides {shared_key}; all "
                    "sources in one statistics group must share chunk sampling"
                )
        if _slot_semantics_config(current_args["slot_config"]) != _slot_semantics_config(
            resolved_args[0]["slot_config"]
        ):
            raise ValueError(
                f"Source {source['name']!r} changes unified slot semantics; "
                "dataset-list overrides may change native keys but all sources "
                "in one statistics group must share targets/relations/normalization"
            )
    action_horizon = unified_args.get("action_horizon")
    if action_horizon is None:
        action_horizon = next(
            item["horizon"]
            for item in normalize_sequence_config(group.get("sequence"))
            if item["type"] == "action"
        )
    action_horizon = int(action_horizon)
    max_padding_fraction = float(
        unified_args.get("max_padding_fraction", 1.0)
    )
    source_fps = {
        source["name"]: _source_manifest_fps(source) for source in sources
    }
    source_action_samplings = {
        source["name"]: resolve_action_sampling(
            source_args.get("action_sampling"),
            source_fps=source_fps[source["name"]],
        )
        for source, source_args in zip(sources, resolved_args, strict=True)
    }
    source_slot_configs = {
        source["name"]: source_args["slot_config"]
        for source, source_args in zip(sources, resolved_args, strict=True)
    }
    source_excluded_episode_ids = {
        source["name"]: list(excluded_episode_ids)
        for source in sources
        if (
            excluded_episode_ids := resolve_excluded_episode_ids(source)
        )
    }
    if cached_statistics is not None:
        if statistics_match_action_config(
            cached_statistics,
            action_horizon=action_horizon,
            max_padding_fraction=max_padding_fraction,
            slot_config=resolved_args[0]["slot_config"],
            source_slot_configs=source_slot_configs,
            source_action_samplings=source_action_samplings,
            source_excluded_episode_ids=source_excluded_episode_ids,
            require_diagnostics=args.include_diagnostics,
            statistics_sampling=requested_policy,
        ):
            print(f"Using existing unified action statistics: {output}")
            return
        print(
            "Existing unified action statistics do not match the current "
            "requested diagnostics, chunk-padding policy, slot layout, or episode "
            "exclusions; "
            f"{'checking only' if args.check_only else 'recomputing'}: "
            f"{output}"
        )
    if args.check_only:
        raise ValueError(f"Missing or incompatible unified action statistics cache: {output}")
    reader_specs = [
        {
            "source": source,
            "source_slot_config": source_args["slot_config"],
            "canonical_slot_config": canonical_slot_config,
            "video_backend": group.get("video_backend", "pyav"),
            "statistics_sampling": requested_policy,
            "wrist_extrinsic_specs": (
                extract_wrist_extrinsic_specs(
                    resolve_sequence_config(group.get("sequence"), source.get("sequence")),
                    legacy_wrist_camera=source.get("wrist_camera"),
                )
                if source_args["slot_config"].get("wrist_camera_relative", False)
                else None
            ),
        }
        for source, source_args in zip(sources, resolved_args, strict=True)
    ]
    readers = _build_verse_episode_readers(reader_specs)
    sample_metadata = {name: reader.statistics_sampling_metadata for name, reader in zip(source_names, readers)} if sampled else None
    if sample_metadata:
        print("Statistics episode sampling: " + json.dumps({
            name: {key: value for key, value in info.items() if key != "episode_ids"}
            for name, info in sample_metadata.items()
        }), flush=True)
    reader_metadata = []
    for source_name, reader in zip(source_names, readers, strict=True):
        fps = source_fps[source_name]
        reader_metadata.append(
            {
                "name": source_name,
                "fps": fps,
                "action_sampling": source_action_samplings[source_name],
            }
        )
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        # Keep incomplete/canonical results away from the reusable final cache.
        with tempfile.TemporaryDirectory(prefix="uam-stats-build-", dir=output.parent) as build_dir:
            statistics = compute_statistics(
                readers,
                slot_config=canonical_slot_config,
                action_horizon=action_horizon,
                max_padding_fraction=max_padding_fraction,
                output_path=Path(build_dir) / "action_stats.json",
                num_workers=args.num_workers,
                reader_metadata=reader_metadata,
                worker_reader_factory=_build_verse_episode_readers,
                worker_reader_factory_args=(reader_specs,),
                multiprocessing_start_method="spawn",
                include_diagnostics=args.include_diagnostics,
                reader_sampling_weights=[sample_metadata[name]["inclusion_weight"] for name in source_names] if sampled else None,
                max_spool_bytes=None if args.max_spool_gib is None else int(args.max_spool_gib * 1024**3),
            )
    finally:
        for reader in readers:
            reader.close()
    counts = {
        name: sum(values["count"])
        for name, values in statistics["groups"].items()
    }
    counts.update(
        {
            f"{dataset_name}/{group_name}": sum(values["count"])
            for dataset_name, groups in statistics["dataset_groups"].items()
            for group_name, values in groups.items()
        }
    )
    counts.update({f"embodiment/{name}": sum(group["count"])
                   for name, group in statistics.get("embodiment_groups", {}).items()})
    statistics["slot_config"] = resolved_args[0]["slot_config"]
    statistics["source_slot_configs"] = source_slot_configs
    statistics["source_action_samplings"] = source_action_samplings
    statistics["source_excluded_episode_ids"] = source_excluded_episode_ids
    if sampled:
        statistics["statistics_sampling"] = {"policy": requested_policy, "sources": sample_metadata}
    temp_output = output.with_suffix(output.suffix + ".tmp")
    temp_output.write_text(json.dumps(statistics, indent=2), encoding="utf-8")
    os.replace(temp_output, output)
    print(f"Wrote unified action statistics to {output}: {counts}")


if __name__ == "__main__":
    main()
