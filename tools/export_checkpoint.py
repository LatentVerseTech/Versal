#!/usr/bin/env python3
"""Export a Versal training checkpoint into a sanitized, self-contained BF16 release folder.

This utility strips ALL optimizer shards, training logs, dataset inventories,
dataset names, episode counts, and sampling metadata so the resulting directory
is safe to upload directly to HuggingFace and can be used standalone for both
inference and post-training.

Example:
    python tools/export_checkpoint.py \
        --model-name versal9b \
        --checkpoint /path/to/run/0500000 \
        --base-model /path/to/Qwen3.5-9B \
        --output /path/to/release/versal9b
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
from safetensors import safe_open

from inference.loader import MODEL_PRESETS
from tools.model_card import render_model_card
from train.checkpoint_io import stream_safetensors


REQUIRED_STATS_GROUPS = (
    "eef_xyz",
    "eef_rot6d",
    "eef_xyz_camera",
    "eef_rot6d_camera",
)

VLA_BASE_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "chat_template.jinja",
)

VERSAL16B_BASE_FILES = (
    "config.json",
    "llm_config.json",
    "vit_config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "ae.safetensors",
)


def sanitize_action_stats(raw_stats: dict[str, Any]) -> dict[str, Any]:
    """Keep ONLY canonical numeric normalization groups & compact 38/20 slot schema.

    Strips every source name, dataset count, sampling policy, and episode ID.
    """
    groups = raw_stats.get("groups") or {}
    missing = [g for g in REQUIRED_STATS_GROUPS if g not in groups]
    if missing:
        raise ValueError(f"Missing required normalization groups in action_stats.json: {missing}")

    clean_groups = {}
    for g in REQUIRED_STATS_GROUPS:
        entry = groups[g]
        clean_groups[g] = {
            k: entry[k]
            for k in ("q01", "q99", "min", "max", "mean", "std")
            if k in entry
        }

    return {
        "version": int(raw_stats.get("version", 1)),
        "normalization": raw_stats.get("normalization", "q01_q99_to_minus_one_one_unclipped"),
        "aggregation": raw_stats.get("aggregation", "all_chunks_all_valid_horizon_positions"),
        "normalization_aggregation": raw_stats.get("normalization_aggregation", {}),
        "action_horizon": int(raw_stats.get("action_horizon", 50)),
        "max_padding_fraction": float(raw_stats.get("max_padding_fraction", 1.0)),
        "action_sampling_origin": raw_stats.get(
            "action_sampling_origin", "previous_action_with_initial_state_v3"
        ),
        "wrist_hand_xyz_representation": raw_stats.get(
            "wrist_hand_xyz_representation", "absolute"
        ),
        "slot_config": raw_stats["slot_config"],
        "groups": clean_groups,
        "dataset_groups": {},
    }


def _resolve_input_shards(ckpt_path: Path) -> list[Path]:
    if ckpt_path.is_file():
        if ckpt_path.name.endswith(".index.json"):
            weight_map = json.loads(ckpt_path.read_text(encoding="utf-8"))["weight_map"]
            return [ckpt_path.parent / name for name in dict.fromkeys(weight_map.values())]
        return [ckpt_path]
    single = ckpt_path / "model.safetensors"
    if single.is_file():
        return [single]
    index = ckpt_path / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        return [ckpt_path / name for name in dict.fromkeys(weight_map.values())]
    raise FileNotFoundError(f"Missing model.safetensors (or model.safetensors.index.json) in {ckpt_path}")


def export_bf16_weights(
    src_shards: list[Path],
    output_dir: Path,
    *,
    dtype: str = "bf16",
    max_shard_gb: float = 4.0,
) -> tuple[int, int, int]:
    """Convert checkpoint tensors to BF16 (or keep FP32) and stream to single or sharded safetensors.

    Returns ``(num_tensors, num_shards, total_bytes)``.
    """
    target = torch.bfloat16 if dtype == "bf16" else torch.float32
    max_shard_bytes = int(max_shard_gb * (1024 ** 3)) if max_shard_gb and max_shard_gb > 0 else 0

    # First pass: inspect metadata to plan shards with minimal peak memory.
    entries: list[tuple[Path, str, int]] = []
    total_bytes = 0
    for shard_path in src_shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                sl = handle.get_slice(key)
                shape = sl.get_shape()
                src_dtype_str = sl.get_dtype()
                n_elems = 1
                for dim in shape:
                    n_elems *= int(dim)
                if src_dtype_str in ("F32", "F16", "BF16", "F64"):
                    elem_bytes = 2 if target == torch.bfloat16 else 4
                elif src_dtype_str in ("I64", "U64"):
                    elem_bytes = 8
                elif src_dtype_str in ("I32", "U32"):
                    elem_bytes = 4
                elif src_dtype_str in ("I16", "U16"):
                    elem_bytes = 2
                else:
                    elem_bytes = 1
                nbytes = n_elems * elem_bytes
                entries.append((shard_path, key, nbytes))
                total_bytes += nbytes

    if not max_shard_bytes or total_bytes <= max_shard_bytes:
        groups = [entries]
    else:
        groups = []
        current: list[tuple[Path, str, int]] = []
        current_bytes = 0
        for item in entries:
            if current and current_bytes + item[2] > max_shard_bytes:
                groups.append(current)
                current = []
                current_bytes = 0
            current.append(item)
            current_bytes += item[2]
        if current:
            groups.append(current)

    num_shards = len(groups)
    weight_map: dict[str, str] = {}
    actual_total_bytes = 0

    for shard_idx, group in enumerate(groups, start=1):
        fname = (
            "model.safetensors"
            if num_shards == 1
            else f"model-{shard_idx:05d}-of-{num_shards:05d}.safetensors"
        )
        tensors: dict[str, torch.Tensor] = {}
        by_src: dict[Path, list[str]] = {}
        for src_path, key, _ in group:
            by_src.setdefault(src_path, []).append(key)
        for src_path, keys in by_src.items():
            with safe_open(str(src_path), framework="pt", device="cpu") as handle:
                for key in keys:
                    tensor = handle.get_tensor(key)
                    if torch.is_floating_point(tensor) and tensor.dtype != target:
                        tensor = tensor.to(target)
                    tensors[key] = tensor.contiguous()
                    weight_map[key] = fname
        dst_path = output_dir / fname
        stream_safetensors(tensors, dst_path)
        actual_total_bytes += dst_path.stat().st_size
        tensors.clear()
        gc.collect()

    if num_shards > 1:
        index_payload = {
            "metadata": {"total_size": actual_total_bytes},
            "weight_map": weight_map,
        }
        (output_dir / "model.safetensors.index.json").write_text(
            json.dumps(index_payload, indent=2), encoding="utf-8"
        )

    return len(entries), num_shards, actual_total_bytes


def export_release(
    *,
    model_name: str,
    checkpoint: Path,
    base_model: Path,
    output: Path,
    stats_path: Path | None = None,
    dtype: str = "bf16",
    max_shard_gb: float = 4.0,
    overwrite: bool = False,
) -> Path:
    if model_name not in MODEL_PRESETS:
        raise ValueError(f"model_name must be one of {sorted(MODEL_PRESETS)}, got {model_name!r}")

    src_shards = _resolve_input_shards(checkpoint)
    ckpt_dir = checkpoint.parent if checkpoint.is_file() else checkpoint
    run_dir = ckpt_dir.parent.parent if ckpt_dir.parent.name == "checkpoints" else ckpt_dir.parent

    if stats_path is None:
        stats_path = ckpt_dir / "action_stats.json"
        if not stats_path.is_file():
            stats_path = run_dir / "action_stats.json"
    if not stats_path.is_file():
        raise FileNotFoundError(f"Missing action_stats.json near {ckpt_dir}")

    if output.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {output} (use --overwrite)")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    # 1. Copy required tokenizer / architecture / VAE assets from base_model.
    base_files = VERSAL16B_BASE_FILES if model_name == "versal16b" else VLA_BASE_FILES
    for fname in base_files:
        src = base_model / fname
        if src.is_file():
            shutil.copy2(src, output / fname)
        elif fname in ("config.json", "llm_config.json", "vit_config.json", "ae.safetensors"):
            raise FileNotFoundError(f"Missing required base asset: {src}")

    # 2. Write sanitized action_stats.json (zero dataset names or scale counts).
    raw_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    clean_stats = sanitize_action_stats(raw_stats)
    (output / "action_stats.json").write_text(
        json.dumps(clean_stats, indent=2), encoding="utf-8"
    )

    # 3. Write clean versal_config.json.
    cfg = json.loads(json.dumps(MODEL_PRESETS[model_name]))
    cfg["weights_dtype"] = dtype
    (output / "versal_config.json").write_text(
        json.dumps(cfg, indent=2), encoding="utf-8"
    )

    # 4. Write CC BY-NC 4.0 Model Card (README.md) and LICENSE.
    (output / "README.md").write_text(render_model_card(model_name), encoding="utf-8")
    repo_license = Path(_REPO_ROOT) / "LICENSE"
    if repo_license.is_file():
        shutil.copy2(repo_license, output / "LICENSE")

    # 5. Export weights to BF16 (or FP32) safetensors (single or HF sharded).
    n_tensors, n_shards, total_bytes = export_bf16_weights(
        src_shards, output, dtype=dtype, max_shard_gb=max_shard_gb
    )
    size_gb = total_bytes / (1024 ** 3)
    print(
        f"Exported {model_name} ({n_tensors} tensors, {n_shards} shard(s), {size_gb:.2f} GiB {dtype}) -> {output}"
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", choices=["versal4b", "versal9b", "versal16b"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint dir or model.safetensors.")
    parser.add_argument("--base-model", type=Path, required=True, help="Base HF model directory.")
    parser.add_argument("--output", type=Path, required=True, help="Output release directory.")
    parser.add_argument("--stats", type=Path, default=None, help="Optional explicit action_stats.json path.")
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument(
        "--max-shard-gb",
        type=float,
        default=4.0,
        help="Max shard size in GiB (standard HF sharded safetensors; set 0 for single file).",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    export_release(
        model_name=args.model_name,
        checkpoint=args.checkpoint,
        base_model=args.base_model,
        output=args.output,
        stats_path=args.stats,
        dtype=args.dtype,
        max_shard_gb=args.max_shard_gb,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
