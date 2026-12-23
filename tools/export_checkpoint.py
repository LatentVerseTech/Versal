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


def export_bf16_weights(src_safetensors: Path, dst_safetensors: Path, *, dtype: str = "bf16") -> int:
    """Convert checkpoint tensors to BF16 (or keep FP32) and stream to safetensors."""
    target = torch.bfloat16 if dtype == "bf16" else torch.float32
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(src_safetensors), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        for key in keys:
            tensor = handle.get_tensor(key)
            if torch.is_floating_point(tensor) and tensor.dtype != target:
                tensor = tensor.to(target)
            tensors[key] = tensor.contiguous()
    stream_safetensors(tensors, dst_safetensors)
    count = len(tensors)
    tensors.clear()
    gc.collect()
    return count


def export_release(
    *,
    model_name: str,
    checkpoint: Path,
    base_model: Path,
    output: Path,
    stats_path: Path | None = None,
    dtype: str = "bf16",
    overwrite: bool = False,
) -> Path:
    if model_name not in MODEL_PRESETS:
        raise ValueError(f"model_name must be one of {sorted(MODEL_PRESETS)}, got {model_name!r}")

    ckpt_file = checkpoint if checkpoint.is_file() else checkpoint / "model.safetensors"
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Missing model.safetensors: {ckpt_file}")
    ckpt_dir = ckpt_file.parent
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

    # 4. Export weights to BF16 (or FP32) model.safetensors.
    n_tensors = export_bf16_weights(ckpt_file, output / "model.safetensors", dtype=dtype)
    size_gb = (output / "model.safetensors").stat().st_size / (1024 ** 3)
    print(
        f"Exported {model_name} ({n_tensors} tensors, {size_gb:.2f} GiB {dtype}) -> {output}"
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
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    export_release(
        model_name=args.model_name,
        checkpoint=args.checkpoint,
        base_model=args.base_model,
        output=args.output,
        stats_path=args.stats,
        dtype=args.dtype,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
