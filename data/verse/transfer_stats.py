"""Transfer frozen pretrained Versal action statistics to a post-training dataset.

Reads only dataset metadata (no trajectory scanning) and binds the user's
post-training source slot config and action sampling metadata to the pretrained
checkpoint's canonical 38/20 normalization quantiles (eef_xyz, eef_rot6d,
eef_xyz_camera, eef_rot6d_camera).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

import yaml

from data.action_sampling_contract import training_action_sampling_origin
from data.action_space import (
    UnifiedSlotCodec,
    resolve_action_sampling,
    resolve_unified_action_config,
    select_statistics_for_dataset,
)
from data.verse.reader import VerseFlowLanceReader
from data.verse.sources import load_dataset_sources, resolve_excluded_episode_ids
from train.checkpoint_io import checkpoint_lock, write_json


REQUIRED_NORMALIZATION_GROUPS = (
    "eef_xyz",
    "eef_rot6d",
    "eef_xyz_camera",
    "eef_rot6d_camera",
)


def _load_pretrained_stats(path: Path) -> tuple[dict, bytes]:
    if path.is_dir():
        candidate = path / "action_stats.json"
        if not candidate.is_file():
            candidate = path.parent / "action_stats.json"
        path = candidate
    if not path.is_file():
        raise FileNotFoundError(f"Pretrained action_stats.json not found at {path}")
    raw_bytes = path.read_bytes()
    payload = json.loads(raw_bytes)
    groups = payload.get("groups") or {}
    missing = [g for g in REQUIRED_NORMALIZATION_GROUPS if g not in groups]
    if missing:
        raise ValueError(
            f"Pretrained statistics at {path} are missing required groups: {missing}"
        )
    return payload, raw_bytes


def build_transferred_statistics(
    *,
    pretrained_stats: dict,
    pretrained_stats_sha256: str,
    dataset_config_path: Path,
    dataset_group: str = "verse_posttrain",
) -> dict:
    raw_yaml = yaml.safe_load(os.path.expandvars(dataset_config_path.read_text(encoding="utf-8")))
    if dataset_group not in raw_yaml:
        raise KeyError(f"Dataset group {dataset_group!r} not found in {dataset_config_path}")
    group = raw_yaml[dataset_group]
    sources, _ = load_dataset_sources(group["dataset_list_file"], dataset_config_path.parent)

    source_slot_configs = {}
    source_action_samplings = {}
    source_excluded = {}
    horizon = int(group["unified_action_args"]["action_horizon"])
    max_padding = float(group["unified_action_args"].get("max_padding_fraction", 1.0))

    for source in sources:
        name = source["name"]
        unified = resolve_unified_action_config(
            group["unified_action_args"],
            source.get("unified_action_args"),
            tcp_offset_eef_m=source.get("tcp_offset_eef_m"),
        )
        reader = VerseFlowLanceReader(
            source["data_dir"],
            manifest_file=source.get("manifest_file"),
            lance_versions=source.get("lance_versions"),
            decoder_cache_size=1,
            validate_release=source.get("validate_release", True),
        )
        source_slot_configs[name] = unified["slot_config"]
        source_action_samplings[name] = resolve_action_sampling(
            unified.get("action_sampling"),
            source_fps=reader.info.get("target_fps"),
        )
        excluded = list(resolve_excluded_episode_ids(source, reader.episode_ids))
        if excluded:
            source_excluded[name] = excluded

    base_slot_config = (
        copy.deepcopy(source_slot_configs[sources[0]["name"]])
        if len(sources) == 1
        else resolve_unified_action_config(group["unified_action_args"], None)["slot_config"]
    )
    transferred = {
        "version": int(pretrained_stats.get("version", 1)),
        "normalization": pretrained_stats.get("normalization", "q01_q99_to_minus_one_one_unclipped"),
        "aggregation": pretrained_stats.get("aggregation", "all_chunks_all_valid_horizon_positions"),
        "normalization_aggregation": copy.deepcopy(pretrained_stats.get("normalization_aggregation", {})),
        "action_horizon": horizon,
        "max_padding_fraction": max_padding,
        "action_sampling_origin": pretrained_stats.get(
            "action_sampling_origin", "previous_action_with_initial_state_v3"
        ),
        "wrist_hand_xyz_representation": pretrained_stats.get(
            "wrist_hand_xyz_representation", "absolute"
        ),
        "slot_config": base_slot_config,
        "groups": copy.deepcopy(pretrained_stats["groups"]),
        "dataset_groups": {},
        "source_slot_configs": source_slot_configs,
        "source_action_samplings": source_action_samplings,
        "source_excluded_episode_ids": source_excluded,
        "posttrain_normalization_transfer": {
            "pretrained_statistics_sha256": pretrained_stats_sha256,
            "target_sources": sorted(source_slot_configs),
        },
    }

    # Validate every target source codec before publishing.
    for source in sources:
        name = source["name"]
        UnifiedSlotCodec(
            **source_slot_configs[name],
            sampling_origin=training_action_sampling_origin(transferred),
            statistics=select_statistics_for_dataset(transferred, name),
        )
    return transferred


def publish_statistics(output: Path, statistics: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_lock(output.parent):
        if output.exists():
            existing = json.loads(output.read_text(encoding="utf-8"))
            if existing == statistics:
                print(f"Verified existing transferred statistics: {output}")
                return
            raise ValueError(f"Existing statistics differ; refusing to overwrite {output}")
        write_json(output, statistics)
    print(f"Wrote transferred pretrained normalization statistics to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pretrained-stats",
        type=Path,
        required=True,
        help="Path to pretrained checkpoint directory or its action_stats.json.",
    )
    parser.add_argument("--dataset-config", type=Path, required=True)
    parser.add_argument("--dataset-group", default="verse_posttrain")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true", help="Overwrite existing output if it differs.")
    args = parser.parse_args()

    pretrained_stats, raw_bytes = _load_pretrained_stats(args.pretrained_stats)
    transferred = build_transferred_statistics(
        pretrained_stats=pretrained_stats,
        pretrained_stats_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        dataset_config_path=args.dataset_config,
        dataset_group=args.dataset_group,
    )
    if args.force and args.output.exists():
        args.output.unlink()
    publish_statistics(args.output, transferred)


if __name__ == "__main__":
    main()
