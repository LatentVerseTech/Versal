"""Unified Versal model loader and inference engine (versal4b, versal9b, versal16b)."""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from accelerate import dispatch_model, init_empty_weights
from accelerate.utils import find_tied_parameters, retie_parameters, set_module_tensor_to_device
from PIL import Image
from safetensors import safe_open
from transformers import Qwen2VLProcessor

from data.action_space import (
    UnifiedSlotCodec,
    _as_int_list,
    eef_slot_to_camera,
    rot6d_to_matrix,
    select_statistics_for_dataset,
)
from data.data_utils import add_special_tokens
from data.transforms import ImageTransform
from data.verse.wrist_calibration import encode_wrist_extrinsic_3_6d, parse_wrist_intrinsic_4d
from modeling.autoencoder import load_ae
from modeling.bagelvla.vla_utils import ActionFlowSampler, configure_action_expert
from modeling.qwen2 import Qwen2Tokenizer

from .inferencer import InterleaveInferencer
from .speed import configure as configure_speed, task_graph_scope


# Canonical compact 38/20 nojoint inference sequences for all three Versal models.
VERSAL_VLA_ACTION_SEQUENCE = [
    {"name": "vit_0", "type": "vit_image", "attention_mode": "full", "optional": False},
    {"name": "vit_1", "type": "vit_image", "attention_mode": "full", "optional": False},
    {"name": "vit_2", "type": "vit_image", "attention_mode": "full", "optional": True},
    {"name": "vit_3", "type": "vit_image", "attention_mode": "full", "optional": True},
    {"name": "instruction", "type": "text", "attention_mode": "causal"},
    {"name": "intrinsic", "type": "intrinsic", "attention_mode": "full"},
    {"name": "wrist_extrinsic_right", "type": "wrist_extrinsic", "side": "right", "attention_mode": "full", "optional": True},
    {"name": "wrist_extrinsic_left", "type": "wrist_extrinsic", "side": "left", "attention_mode": "full", "optional": True},
    {"name": "wrist_intrinsic_right", "type": "wrist_intrinsic", "side": "right", "attention_mode": "full", "optional": True},
    {"name": "wrist_intrinsic_left", "type": "wrist_intrinsic", "side": "left", "attention_mode": "full", "optional": True},
    {"name": "proprio", "type": "proprio", "attention_mode": "full"},
    {"name": "action", "type": "action", "horizon": 50, "attention_mode": "full", "loss": True},
]

VERSAL16B_ACTION_SEQUENCE = [
    {"name": "vit_1", "type": "vit_image", "attention_mode": "full", "optional": False},
    {"name": "vit_2", "type": "vit_image", "attention_mode": "full", "optional": True},
    {"name": "vit_3", "type": "vit_image", "attention_mode": "full", "optional": True},
    {"name": "instruction", "type": "text", "attention_mode": "causal"},
    {"name": "current_image_vae", "type": "vae_image", "condition": True, "loss": False, "vae_type": "clean", "attention_mode": "full", "position_advance": 1},
    {"name": "future_image_target", "type": "vae_image", "condition": False, "loss": True, "noise_type": "noised_image", "attention_mode": "noise", "position_advance": 0},
    {"name": "future_image_noise", "type": "vae_image", "condition": True, "loss": False, "vae_type": "pure_noise", "attention_mode": "full", "position_advance": 1},
    {"name": "intrinsic", "type": "intrinsic", "attention_mode": "full"},
    {"name": "wrist_extrinsic_right", "type": "wrist_extrinsic", "side": "right", "attention_mode": "full", "optional": True},
    {"name": "wrist_extrinsic_left", "type": "wrist_extrinsic", "side": "left", "attention_mode": "full", "optional": True},
    {"name": "wrist_intrinsic_right", "type": "wrist_intrinsic", "side": "right", "attention_mode": "full", "optional": True},
    {"name": "wrist_intrinsic_left", "type": "wrist_intrinsic", "side": "left", "attention_mode": "full", "optional": True},
    {"name": "proprio", "type": "proprio", "attention_mode": "full"},
    {"name": "action", "type": "action", "horizon": 50, "attention_mode": "full", "loss": True},
]

VERSAL16B_WM_SEQUENCE = [
    {"name": "vit_1", "type": "vit_image", "attention_mode": "full", "optional": False},
    {"name": "vit_2", "type": "vit_image", "attention_mode": "full", "optional": True},
    {"name": "vit_3", "type": "vit_image", "attention_mode": "full", "optional": True},
    {"name": "instruction", "type": "text", "attention_mode": "causal"},
    {"name": "current_image_vae", "type": "vae_image", "condition": True, "loss": False, "vae_type": "clean", "attention_mode": "full", "position_advance": 1},
    {"name": "future_image_target", "type": "vae_image", "condition": False, "loss": True, "noise_type": "noised_image", "attention_mode": "noise", "position_advance": 0},
]

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "versal4b": {
        "model_name": "versal4b",
        "model_family": "uam_qwen35",
        "layer_module": "Qwen35MoTDecoderLayer",
        "visual_gen": False,
        "visual_und": True,
        "action_pred": True,
        "tie_word_embeddings": True,
        "llm_qk_norm": True,
        "moe_act": True,
        "action_dim": 38,
        "proprio_dim": 20,
        "intrinsic_dim": 4,
        "use_proprio": True,
        "use_intrinsic": True,
        "use_wrist_extrinsic": True,
        "wrist_extrinsic_dim": 9,
        "use_wrist_intrinsic": True,
        "wrist_intrinsic_dim": 4,
        "action_hidden_size": 1024,
        "action_intermediate_size": 4096,
        "action_adaln": True,
        "action_flow_sampling": "beta",
        "max_action_lens": 50,
        "vit_patch_size": 32,
        "vit_max_num_patch_per_side": 70,
        "interpolate_pos": False,
        "connector_act": "gelu_pytorch_tanh",
        "timestep_shift": 1.0,
        "default_cfg_text_scale": 4.0,
        "default_action_steps": 10,
        "vit_image_transform_args": {
            "image_stride": 32,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "max_image_area": 65536,
        },
        "action_sequence": VERSAL_VLA_ACTION_SEQUENCE,
    },
    "versal9b": {
        "model_name": "versal9b",
        "model_family": "uam_qwen35",
        "layer_module": "Qwen35MoTDecoderLayer",
        "visual_gen": False,
        "visual_und": True,
        "action_pred": True,
        "tie_word_embeddings": True,
        "llm_qk_norm": True,
        "moe_act": True,
        "action_dim": 38,
        "proprio_dim": 20,
        "intrinsic_dim": 4,
        "use_proprio": True,
        "use_intrinsic": True,
        "use_wrist_extrinsic": True,
        "wrist_extrinsic_dim": 9,
        "use_wrist_intrinsic": True,
        "wrist_intrinsic_dim": 4,
        "action_hidden_size": 1024,
        "action_intermediate_size": 4096,
        "action_adaln": True,
        "action_flow_sampling": "beta",
        "max_action_lens": 50,
        "vit_patch_size": 32,
        "vit_max_num_patch_per_side": 70,
        "interpolate_pos": False,
        "connector_act": "gelu_pytorch_tanh",
        "timestep_shift": 1.0,
        "default_cfg_text_scale": 4.0,
        "default_action_steps": 10,
        "vit_image_transform_args": {
            "image_stride": 32,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "max_image_area": 65536,
        },
        "action_sequence": VERSAL_VLA_ACTION_SEQUENCE,
    },
    "versal16b": {
        "model_name": "versal16b",
        "model_family": "bagelvla",
        "layer_module": "Qwen2MoTDecoderLayer",
        "visual_gen": True,
        "visual_und": True,
        "action_pred": True,
        "tie_word_embeddings": False,
        "llm_qk_norm": True,
        "moe_act": True,
        "action_dim": 38,
        "proprio_dim": 20,
        "intrinsic_dim": 4,
        "use_proprio": True,
        "use_intrinsic": True,
        "use_wrist_extrinsic": True,
        "wrist_extrinsic_dim": 9,
        "use_wrist_intrinsic": True,
        "wrist_intrinsic_dim": 4,
        "action_hidden_size": 0,
        "action_intermediate_size": 3584,
        "action_adaln": True,
        "action_flow_sampling": "beta",
        "max_action_lens": 50,
        "max_latent_size": 32,
        "latent_patch_size": 2,
        "vit_patch_size": 14,
        "vit_max_num_patch_per_side": 70,
        "vit_select_layer": -2,
        "vit_rope": False,
        "interpolate_pos": False,
        "connector_act": "gelu_pytorch_tanh",
        "timestep_shift": 1.0,
        "default_cfg_text_scale": 4.0,
        "default_cfg_img_scale": 1.0,
        "default_action_steps": 10,
        "default_wm_steps": 30,
        "image_transform_args": {
            "image_stride": 16,
            "max_image_area": 65536,
        },
        "vit_image_transform_args": {
            "image_stride": 14,
            "max_image_area": 65536,
        },
        "action_sequence": VERSAL16B_ACTION_SEQUENCE,
        "wm_sequence": VERSAL16B_WM_SEQUENCE,
    },
}


def _tied_aliases_omitted(model: torch.nn.Module, expected_keys: set[str], ckpt_keys: set[str]) -> set[str]:
    omitted = set()
    for module_name, module in model.named_modules():
        config = getattr(module, "config", None)
        tied_keys = getattr(module, "_tied_weights_keys", None) or ()
        if not bool(getattr(config, "tie_word_embeddings", False)) or not tied_keys:
            continue
        get_input_embeddings = getattr(module, "get_input_embeddings", None)
        if not callable(get_input_embeddings):
            continue
        input_embeddings = get_input_embeddings()
        input_module_name = next(
            (name for name, child in module.named_modules() if name and child is input_embeddings),
            None,
        )
        if input_module_name is None:
            continue
        prefix = f"{module_name}." if module_name else ""
        canonical_key = f"{prefix}{input_module_name}.weight"
        if canonical_key not in ckpt_keys:
            continue
        for rel_key in tied_keys:
            full_key = f"{prefix}{rel_key}"
            if full_key in expected_keys and full_key not in ckpt_keys:
                omitted.add(full_key)
    return omitted


def _retie_configured_modules(model: torch.nn.Module) -> None:
    for _, module in reversed(list(model.named_modules())):
        config = getattr(module, "config", None)
        if not bool(getattr(config, "tie_word_embeddings", False)):
            continue
        if not (getattr(module, "_tied_weights_keys", None) or ()):
            continue
        tie_weights = getattr(module, "tie_weights", None)
        if callable(tie_weights):
            tie_weights()


def _resolve_safetensors_shards(ckpt_file: Path) -> list[Path]:
    if ckpt_file.name.endswith(".index.json"):
        weight_map = json.loads(ckpt_file.read_text(encoding="utf-8"))["weight_map"]
        return [ckpt_file.parent / name for name in dict.fromkeys(weight_map.values())]
    return [ckpt_file]


def stream_load_safetensors_bf16(model: torch.nn.Module, ckpt_file: Path) -> None:
    """Stream single or sharded safetensors weights onto CPU in BF16 with strict key validation."""
    shard_files = _resolve_safetensors_shards(ckpt_file)
    expected_keys = set(model.state_dict().keys())
    tied_params = find_tied_parameters(model)

    ckpt_keys: set[str] = set()
    for shard in shard_files:
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            ckpt_keys.update(handle.keys())

    tied_params = [
        sorted(
            group,
            key=lambda k: (k not in ckpt_keys, not k.endswith("model.embed_tokens.weight"), k),
        )
        for group in tied_params
    ]
    missing = expected_keys - ckpt_keys - _tied_aliases_omitted(model, expected_keys, ckpt_keys)
    unexpected = ckpt_keys - expected_keys
    if missing or unexpected:
        parts = []
        if missing:
            parts.append(f"missing={sorted(missing)[:10]} (total {len(missing)})")
        if unexpected:
            parts.append(f"unexpected={sorted(unexpected)[:10]} (total {len(unexpected)})")
        raise RuntimeError("Strict checkpoint load failed: " + "; ".join(parts))

    loaded = 0
    for shard in shard_files:
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                value = handle.get_tensor(name)
                target_dtype = torch.bfloat16 if torch.is_floating_point(value) else None
                set_module_tensor_to_device(model, name, "cpu", value=value, dtype=target_dtype)
                del value
                loaded += 1
                if loaded % 128 == 0:
                    gc.collect()

    retie_parameters(model, tied_params)
    _retie_configured_modules(model)
    gc.collect()


def resolve_checkpoint_bundle(
    model_dir: str | Path,
    *,
    base_model_path: str | Path | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Resolve weights, config, tokenizer/base assets, and action_stats from a directory."""
    path = Path(model_dir).expanduser().resolve()
    if path.is_file():
        ckpt_file = path
    elif (path / "model.safetensors").is_file():
        ckpt_file = path / "model.safetensors"
    elif (path / "model.safetensors.index.json").is_file():
        ckpt_file = path / "model.safetensors.index.json"
    else:
        raise FileNotFoundError(
            f"Could not find model.safetensors or model.safetensors.index.json in {path}"
        )
    ckpt_dir = ckpt_file.parent

    # Case 1: Self-contained released Versal directory (contains versal_config.json).
    versal_cfg_path = ckpt_dir / "versal_config.json"
    if versal_cfg_path.is_file():
        cfg = json.loads(versal_cfg_path.read_text(encoding="utf-8"))
        base_dir = Path(base_model_path).expanduser().resolve() if base_model_path else ckpt_dir
        stats_path = ckpt_dir / "action_stats.json"
        return {
            "ckpt_file": ckpt_file,
            "base_dir": base_dir,
            "config": cfg,
            "stats_path": stats_path if stats_path.is_file() else None,
        }

    # Case 2: Raw training checkpoint directory (run_dir / <step> / model.safetensors).
    run_dir = ckpt_dir.parent.parent if ckpt_dir.parent.name == "checkpoints" else ckpt_dir.parent
    model_args_path = run_dir / "model_args.json"
    training_args_path = run_dir / "training_args.json"
    if not model_args_path.is_file():
        raise FileNotFoundError(
            f"Neither versal_config.json (in {ckpt_dir}) nor model_args.json (in {run_dir}) found."
        )
    model_args = json.loads(model_args_path.read_text(encoding="utf-8"))
    training_args = (
        json.loads(training_args_path.read_text(encoding="utf-8"))
        if training_args_path.is_file()
        else {}
    )
    family = model_args.get("model_family", "bagelvla")
    if model_name is None:
        if family == "bagelvla":
            model_name = "versal16b"
        else:
            src_hint = str(base_model_path or model_args.get("model_path", "")).lower()
            model_name = "versal9b" if "9b" in src_hint else "versal4b"
    preset = json.loads(json.dumps(MODEL_PRESETS[model_name]))
    for k in (
        "action_dim", "proprio_dim", "intrinsic_dim", "use_proprio", "use_intrinsic",
        "use_wrist_extrinsic", "wrist_extrinsic_dim", "use_wrist_intrinsic", "wrist_intrinsic_dim",
        "action_hidden_size", "action_intermediate_size", "action_adaln", "action_flow_sampling",
        "max_action_lens", "tie_word_embeddings", "llm_qk_norm", "layer_module",
        "max_latent_size", "latent_patch_size", "vit_patch_size", "vit_max_num_patch_per_side",
        "vit_select_layer", "vit_rope", "interpolate_pos", "connector_act",
    ):
        if k in model_args:
            preset[k] = model_args[k]
    if "timestep_shift" in training_args:
        preset["timestep_shift"] = float(training_args["timestep_shift"])
    if "visual_gen" in training_args:
        preset["visual_gen"] = bool(training_args["visual_gen"])

    base_dir = Path(
        base_model_path or model_args.get("model_path") or model_args.get("llm_path")
    ).expanduser().resolve()
    stats_path = ckpt_dir / "action_stats.json"
    if not stats_path.is_file():
        stats_path = run_dir / "action_stats.json"
    return {
        "ckpt_file": ckpt_file,
        "base_dir": base_dir,
        "config": preset,
        "stats_path": stats_path if stats_path.is_file() else None,
    }


def _build_codec(stats_path: Path | None) -> UnifiedSlotCodec | None:
    if stats_path is None or not stats_path.is_file():
        return None
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    slot_config = stats.get("slot_config")
    if not slot_config:
        return None
    return UnifiedSlotCodec(**slot_config, statistics=select_statistics_for_dataset(stats, None))


class VersalEngine:
    """High-performance inference engine for versal4b, versal9b, and versal16b.

    Defaults to ``cfg_text_scale=4.0`` for both action generation and Versal-16B
    future-frame image generation, with CUDA-graph acceleration enabled by default.
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str | int = "cuda:0",
        speed_mode: str | None = None,
        base_model_path: str | Path | None = None,
        model_name: str | None = None,
    ):
        if speed_mode not in (None, "flash", "standard"):
            raise ValueError("speed_mode must be 'flash' or 'standard'")
        t0 = time.perf_counter()
        bundle = resolve_checkpoint_bundle(
            model_dir, base_model_path=base_model_path, model_name=model_name
        )
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.ckpt_file: Path = bundle["ckpt_file"]
        self.base_dir: Path = bundle["base_dir"]
        self.config: dict[str, Any] = bundle["config"]
        self.model_name: str = self.config["model_name"]
        self.family: str = self.config["model_family"]
        self.supports_image_gen: bool = bool(self.config.get("visual_gen", False))
        self.codec = _build_codec(bundle["stats_path"])

        if isinstance(device, int):
            device = f"cuda:{device}"
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        else:
            speed_mode = "baseline"

        self.vae_model = None
        if self.family == "uam_qwen35":
            self._load_versal_vla()
        elif self.family == "bagelvla":
            self._load_versal16b()
        else:
            raise ValueError(f"Unsupported model_family: {self.family!r}")

        self._flash_actions = None
        use_flash = speed_mode in (None, "flash") and self.family == "uam_qwen35"
        self.speed_info = configure_speed(
            self.model, family=self.family, vae=self.vae_model,
            mode="baseline" if self.device.type != "cuda" else "standard",
        )
        if use_flash:
            from .flash import FlashActions

            self._flash_actions = FlashActions(self.inferencer, self.model_name)
            self.speed_info.update(mode="flash", fallback_reason=self._flash_actions.issue)
        self.load_seconds = round(time.perf_counter() - t0, 2)

    def _load_versal_vla(self) -> None:
        from modeling.uam_qwen35 import (
            Bagel,
            BagelConfig,
            Qwen2Config,
            Qwen2ForCausalLM,
            SiglipVisionConfig,
            SiglipVisionModel,
        )
        from modeling.uam_qwen35.inference import Qwen35InterleaveInferencer

        c = self.config
        text_kwargs = {
            k: c[k]
            for k in (
                "action_dim", "proprio_dim", "intrinsic_dim", "use_proprio", "use_intrinsic",
                "use_wrist_extrinsic", "wrist_extrinsic_dim", "use_wrist_intrinsic", "wrist_intrinsic_dim",
                "action_intermediate_size", "action_hidden_size", "action_adaln", "moe_act",
                "tie_word_embeddings",
            )
            if k in c
        }
        top_kwargs = {
            k: c[k]
            for k in (
                "max_action_lens", "vit_max_num_patch_per_side", "interpolate_pos",
                "connector_act", "timestep_shift", "visual_und", "action_pred",
            )
            if k in c
        }
        llm_config = Qwen2Config.from_pretrained(str(self.base_dir), **text_kwargs)
        vit_config = SiglipVisionConfig.from_pretrained(str(self.base_dir))
        tokenizer = Qwen2VLProcessor.from_pretrained(str(self.base_dir)).tokenizer
        tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

        with init_empty_weights():
            model = Bagel(
                Qwen2ForCausalLM(llm_config),
                SiglipVisionModel(vit_config),
                BagelConfig(llm_config=llm_config, vit_config=vit_config, **top_kwargs),
                ActionFlowSampler(c.get("action_flow_sampling", "beta")),
            )
            model.language_model.resize_token_embeddings(len(tokenizer))

        model.language_model._tied_weights_keys = ["lm_head.weight"]
        stream_load_safetensors_bf16(model, self.ckpt_file)
        if model.language_model.config.tie_word_embeddings:
            model.language_model.lm_head.weight = model.language_model.model.embed_tokens.weight

        self.model = model.to(self.device).eval()
        vit_transform = ImageTransform(**c["vit_image_transform_args"])
        self.inferencer = Qwen35InterleaveInferencer(
            model=self.model,
            vae_model=None,
            tokenizer=tokenizer,
            vae_transform=None,
            vit_transform=vit_transform,
            new_token_ids=new_token_ids,
            use_proprio=llm_config.use_proprio,
            use_intrinsic=llm_config.use_intrinsic,
            use_wrist_extrinsic=llm_config.use_wrist_extrinsic,
            use_wrist_intrinsic=llm_config.use_wrist_intrinsic,
        )
        self.inferencer.vqa_vit_attention_mode = "full"

    def _load_versal16b(self) -> None:
        from modeling.bagelvla import (
            Bagel,
            BagelConfig,
            Qwen2Config,
            Qwen2ForCausalLM,
            SiglipVisionConfig,
            SiglipVisionModel,
        )

        c = self.config
        llm_config = Qwen2Config.from_json_file(str(self.base_dir / "llm_config.json"))
        llm_config.qk_norm = bool(c.get("llm_qk_norm", True))
        llm_config.tie_word_embeddings = bool(c.get("tie_word_embeddings", False))
        llm_config.layer_module = c.get("layer_module", "Qwen2MoTDecoderLayer")
        llm_config.freeze_und = False
        llm_config.moe_act = bool(c.get("moe_act", True))
        llm_config.action_dim = int(c.get("action_dim", 38))
        llm_config.use_proprio = bool(c.get("use_proprio", True))
        llm_config.proprio_dim = int(c.get("proprio_dim", 20))
        llm_config.use_intrinsic = bool(c.get("use_intrinsic", True))
        llm_config.intrinsic_dim = int(c.get("intrinsic_dim", 4))
        llm_config.use_wrist_extrinsic = bool(c.get("use_wrist_extrinsic", True))
        llm_config.wrist_extrinsic_dim = int(c.get("wrist_extrinsic_dim", 9))
        llm_config.use_wrist_intrinsic = bool(c.get("use_wrist_intrinsic", True))
        llm_config.wrist_intrinsic_dim = int(c.get("wrist_intrinsic_dim", 4))
        llm_config.action_intermediate_size = int(c.get("action_intermediate_size", 3584))
        configure_action_expert(llm_config, c)

        vit_config = SiglipVisionConfig.from_json_file(str(self.base_dir / "vit_config.json"))
        vit_config.num_hidden_layers = (
            vit_config.num_hidden_layers + 1 + int(c.get("vit_select_layer", -2))
        )
        vit_config.rope = bool(c.get("vit_rope", False))

        vae_path = self.base_dir / "ae.safetensors"
        if not vae_path.is_file():
            raise FileNotFoundError(f"Missing FLUX VAE weights: {vae_path}")
        vae_model, vae_config = load_ae(local_path=str(vae_path))
        if self.device.type == "cuda":
            vae_model = vae_model.to(device=self.device, dtype=torch.float32)
        self.vae_model = vae_model.eval()

        bagel_config = BagelConfig(
            visual_gen=bool(c.get("visual_gen", True)),
            visual_und=bool(c.get("visual_und", True)),
            action_pred=bool(c.get("action_pred", True)),
            llm_config=llm_config,
            vit_config=vit_config,
            vae_config=vae_config,
            latent_patch_size=int(c.get("latent_patch_size", 2)),
            max_latent_size=int(c.get("max_latent_size", 32)),
            max_action_lens=int(c.get("max_action_lens", 50)),
            vit_max_num_patch_per_side=int(c.get("vit_max_num_patch_per_side", 70)),
            connector_act=c.get("connector_act", "gelu_pytorch_tanh"),
            interpolate_pos=bool(c.get("interpolate_pos", False)),
            timestep_shift=float(c.get("timestep_shift", 1.0)),
        )
        tokenizer = Qwen2Tokenizer.from_pretrained(str(self.base_dir))
        tokenizer, new_token_ids, num_new_tokens = add_special_tokens(tokenizer)

        with init_empty_weights():
            model = Bagel(
                Qwen2ForCausalLM(llm_config),
                SiglipVisionModel(vit_config),
                bagel_config,
                action_flow_sampler=ActionFlowSampler(c.get("action_flow_sampling", "beta")),
            )
            model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

        if num_new_tokens > 0:
            model.language_model.resize_token_embeddings(len(tokenizer))
            model.config.llm_config.vocab_size = len(tokenizer)
            model.language_model.config.vocab_size = len(tokenizer)

        stream_load_safetensors_bf16(model, self.ckpt_file)
        if self.device.type == "cuda":
            device_index = self.device.index if self.device.index is not None else 0
            self.model = dispatch_model(
                model,
                device_map={"": device_index},
                offload_buffers=False,
                force_hooks=True,
            ).eval()
        else:
            self.model = model.to(self.device).eval()

        vae_transform = ImageTransform(**c["image_transform_args"])
        vit_transform = ImageTransform(**c["vit_image_transform_args"])
        self.inferencer = InterleaveInferencer(
            model=self.model,
            vae_model=self.vae_model,
            tokenizer=tokenizer,
            vae_transform=vae_transform,
            vit_transform=vit_transform,
            new_token_ids=new_token_ids,
            use_proprio=llm_config.use_proprio,
            use_intrinsic=llm_config.use_intrinsic,
            use_wrist_extrinsic=llm_config.use_wrist_extrinsic,
            use_wrist_intrinsic=llm_config.use_wrist_intrinsic,
        )

    @staticmethod
    def encode_intrinsic(intrinsic: np.ndarray | list, image_size: tuple[int, int] | None = None) -> np.ndarray:
        """Encode camera pinhole intrinsics into Versal's normalized_pinhole_4d token.

        Convention (identical to training ``data/interleave_datasets/verse_dataset.py``):
            ``[fx / W, fy / H, 2 * cx / W - 1, 2 * cy / H - 1]``
        """
        arr = np.asarray(intrinsic, dtype=np.float32)
        if arr.size == 4:
            return arr.reshape(4)
        k = arr.reshape(3, 3)
        if image_size is None:
            raise ValueError("image_size=(width, height) is required when passing a 3x3 intrinsic matrix")
        w, h = float(image_size[0]), float(image_size[1])
        return np.array(
            [k[0, 0] / w, k[1, 1] / h, 2.0 * k[0, 2] / w - 1.0, 2.0 * k[1, 2] / h - 1.0],
            dtype=np.float32,
        )

    def denormalize_action(self, actions_normalized: np.ndarray) -> np.ndarray:
        """Invert q01/q99 normalization across all 38 compact action dimensions.

        Unlike ``codec.denormalize_action`` (which masks slots whose dataset ``key`` is
        ``None``), this method denormalizes every configured slot (both right and left
        arms, both wrist-frame ``0..19`` and camera-frame ``20..37`` branches) using
        the checkpoint's frozen ``action_stats.json``.
        """
        if self.codec is None:
            raise RuntimeError(
                "No action_stats.json loaded with this checkpoint; cannot denormalize actions."
            )
        output = np.asarray(actions_normalized, dtype=np.float32).copy()
        if output.shape[-1] != self.codec.total_dim:
            raise ValueError(
                f"Expected action dim {self.codec.total_dim}, got shape {tuple(output.shape)}"
            )
        for slot in self.codec.slots:
            target = _as_int_list(slot["target"])
            output[..., target] = self.codec.denormalize_slot(output[..., target], slot)
        return output

    def decode_action_chunk(
        self,
        actions_normalized: np.ndarray,
        proprio_camera: np.ndarray | list,
        *,
        branch: str = "camera",
        wrist_extrinsic: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Denormalize a ``[H, 38]`` prediction and reconstruct absolute camera-frame TCP poses.

        Args:
            actions_normalized: Raw model output ``[H, 38]`` in normalized ``[-1, 1]`` space.
            proprio_camera: Unnormalized current proprioception ``[20]`` in primary camera frame
                (``right_xyz[0:3], right_rot6d[3:9], right_gripper[9], left_xyz[10:13],
                left_rot6d[13:19], left_gripper[19]``).
            branch: ``"camera"`` (recommended default; decodes camera-frame delta slots ``20..37``
                directly without requiring wrist extrinsics) or ``"wrist"`` (decodes wrist-frame
                delta slots ``0..19``; requires ``wrist_extrinsic`` when ``wrist_camera_relative=True``).
            wrist_extrinsic: Optional ``{"right": 4x4 T_camera_tcp, "left": 4x4 T_camera_tcp}``.
        """
        if branch not in ("camera", "wrist"):
            raise ValueError(f"branch must be 'camera' or 'wrist', got {branch!r}")
        denorm = self.denormalize_action(actions_normalized)
        proprio_arr = np.asarray(proprio_camera, dtype=np.float32).reshape(-1)
        slots_by_name = {s["name"]: s for s in self.codec.slots}
        wcr = bool(getattr(self.codec, "wrist_camera_relative", False))
        suffix = "__camera" if branch == "camera" else ""
        result: dict[str, Any] = {"actions_denormalized": denorm, "branch": branch}
        for side in ("right", "left"):
            xyz_slot = slots_by_name[f"{side}_arm_eef_xyz{suffix}"]
            rot_slot = slots_by_name[f"{side}_arm_eef_rot6d{suffix}"]
            grip_slot = slots_by_name[f"{side}_gripper"]
            xyz_val = denorm[..., _as_int_list(xyz_slot["target"])]
            rot_val = denorm[..., _as_int_list(rot_slot["target"])]
            grip_val = denorm[..., _as_int_list(grip_slot["target"])]
            abs_xyz = eef_slot_to_camera(
                xyz_val, xyz_slot, proprio_arr, slots_by_name,
                action_eef_reference_frame=branch,
                wrist_camera_relative=wcr,
                wrist_extrinsics=wrist_extrinsic,
            )
            abs_rot6d = eef_slot_to_camera(
                rot_val, rot_slot, proprio_arr, slots_by_name,
                action_eef_reference_frame=branch,
                wrist_camera_relative=wcr,
                wrist_extrinsics=wrist_extrinsic,
            )
            result[side] = {
                "xyz_camera": abs_xyz.astype(np.float32),
                "rot6d_camera": abs_rot6d.astype(np.float32),
                "rotmat_camera": rot6d_to_matrix(abs_rot6d),
                "gripper": np.clip(np.squeeze(grip_val, axis=-1), 0.0, 1.0).astype(np.float32),
            }
        return result

    @torch.no_grad()
    def predict_action(
        self,
        *,
        images: dict[str, Image.Image | None] | list[Image.Image | None],
        prompt: str,
        intrinsic: np.ndarray | list,
        proprio: np.ndarray | list,
        wrist_extrinsic: dict[str, Any] | None = None,
        wrist_intrinsic: dict[str, Any] | None = None,
        cfg_text_scale: float = 4.0,
        num_timesteps: int = 10,
        timestep_shift: float | None = None,
        cfg_interval: tuple[float, float] = (0.0, 1.0),
        cfg_renorm_min: float = 0.0,
        cfg_renorm_type: str = "text_channel",
        seed: int | None = None,
        action_dim_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run 50-step compact 38-dim action chunk inference (default cfg=4.0)."""
        sequence = self.config["action_sequence"]
        if isinstance(images, (list, tuple)):
            vit_names = [s["name"] for s in sequence if s["type"] == "vit_image"]
            if self.family == "uam_qwen35" and len(images) == 3:
                # Convenience: [top, right_wrist, left_wrist] -> vit_0=top (subtask_start), vit_1=top, vit_2, vit_3
                images_by_name = {
                    "vit_0": images[0],
                    "vit_1": images[0],
                    "vit_2": images[1],
                    "vit_3": images[2],
                }
            else:
                images_by_name = {
                    name: images[i] if i < len(images) else None
                    for i, name in enumerate(vit_names)
                }
        else:
            images_by_name = dict(images)
            if self.family == "uam_qwen35" and "vit_0" not in images_by_name and "vit_1" in images_by_name:
                images_by_name["vit_0"] = images_by_name["vit_1"]

        if self.family == "bagelvla" and images_by_name.get("vit_1") is not None:
            # VAE conditioning and the future noise grid follow the current head view.
            images_by_name.setdefault("current_image_vae", images_by_name["vit_1"])
            images_by_name.setdefault("future_image_noise", images_by_name["vit_1"])

        primary_img = images_by_name.get("vit_1") or next((v for v in images_by_name.values() if v is not None), None)
        if primary_img is None:
            raise ValueError("At least one primary camera image (vit_1) is required.")

        intrinsic_vec = self.encode_intrinsic(intrinsic, image_size=primary_img.size)
        proprio_vec = np.asarray(proprio, dtype=np.float32).reshape(-1)
        expected_proprio = int(self.config.get("proprio_dim", 20))
        if proprio_vec.shape[0] != expected_proprio:
            raise ValueError(f"Expected proprio length {expected_proprio}, got {proprio_vec.shape[0]}")

        encoded_we = None
        if wrist_extrinsic:
            encoded_we = {}
            for side, val in wrist_extrinsic.items():
                if val is None:
                    continue
                arr = np.asarray(val, dtype=np.float32)
                encoded_we[side] = arr.reshape(9) if arr.size == 9 else encode_wrist_extrinsic_3_6d(arr.reshape(4, 4))

        encoded_wi = None
        if wrist_intrinsic:
            encoded_wi = {}
            for side, val in wrist_intrinsic.items():
                if side not in ("right", "left"):
                    raise ValueError("Wrist intrinsics must be keyed by right or left")
                if val is None:
                    continue
                wrist = images_by_name.get({"right": "vit_2", "left": "vit_3"}[side])
                size = wrist.size if wrist is not None else None
                if isinstance(val, dict):
                    size = val.get("image_size", size)
                    val = val.get("intrinsic", val.get("K"))
                arr = np.asarray(val, dtype=np.float32).reshape(-1)
                encoded = arr if arr.size == 4 else parse_wrist_intrinsic_4d(arr, image_size=size)
                if encoded is None:
                    raise ValueError(f"Invalid {side} wrist intrinsic or missing wrist image size")
                encoded_wi[side] = encoded

        horizon = int(self.config.get("max_action_lens", 50))
        action_dim = int(self.config.get("action_dim", 38))
        action_noise = None
        if seed is not None:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            action_noise = torch.randn((horizon, action_dim), generator=gen, dtype=torch.float32)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with task_graph_scope(self.model, "act"):
            flash = self._flash_actions
            predict = flash or self.inferencer.interleave_inference_action_sequence
            action_tensor = predict(
                images_by_name=images_by_name,
                text=prompt,
                sequence_config=sequence,
                intrinsic=intrinsic_vec,
                proprio=proprio_vec,
                wrist_extrinsic=encoded_we,
                wrist_intrinsic=encoded_wi,
                action_shape=(horizon, action_dim),
                cfg_text_scale=float(cfg_text_scale),
                cfg_interval=cfg_interval,
                timestep_shift=float(
                    self.config.get("timestep_shift", 1.0) if timestep_shift is None else timestep_shift
                ),
                num_timesteps=int(num_timesteps),
                cfg_renorm_min=float(cfg_renorm_min),
                cfg_renorm_type=cfg_renorm_type,
                action_noise=action_noise,
                action_dim_mask=action_dim_mask,
                **({"vae_seed": seed} if self.family == "bagelvla" else {}),
                show_tqdm=False,
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if flash:
            self.speed_info.update(active=flash.last_backend, fallback_reason=flash.last_reason)
        actions_norm = action_tensor.detach().float().cpu().numpy()
        return {
            "actions_normalized": actions_norm,
            "shape": list(actions_norm.shape),
            "speed_mode": self.speed_info.get("active", self.speed_info["mode"]),
            "latency_ms": round(latency_ms, 2),
            "cfg_text_scale": float(cfg_text_scale),
            "num_timesteps": int(num_timesteps),
            "model_name": self.model_name,
        }

    @torch.no_grad()
    def generate_image(
        self,
        *,
        images: dict[str, Image.Image | None] | list[Image.Image | None],
        prompt: str,
        cfg_text_scale: float = 4.0,
        cfg_img_scale: float = 1.0,
        num_timesteps: int = 30,
        timestep_shift: float | None = None,
        cfg_interval: tuple[float, float] = (0.0, 1.0),
        cfg_renorm_min: float = 0.0,
        cfg_renorm_type: str = "text_channel",
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run Versal-16B future-frame / subgoal image generation (default cfg=4.0)."""
        if not self.supports_image_gen:
            raise ValueError(
                f"Model {self.model_name!r} does not include a visual generator; "
                "use 'versal16b' for image generation."
            )
        wm_sequence = self.config["wm_sequence"]
        if isinstance(images, dict):
            vit_inputs = [
                images.get("vit_1"),
                images.get("vit_2"),
                images.get("vit_3"),
            ]
            sequence_images = {}
            for key in ("vit_1", "vit_2", "vit_3", "current_image_vae"):
                if key in images and images[key] is not None:
                    sequence_images[key] = images[key]
            if "current_image_vae" not in sequence_images and images.get("vit_1") is not None:
                sequence_images["current_image_vae"] = images["vit_1"]
        else:
            padded = list(images)[:3] + [None] * max(0, 3 - len(images))
            vit_inputs = padded
            sequence_images = None

        if not any(img is not None for img in vit_inputs):
            raise ValueError("At least one input image (primary view) is required.")

        if seed is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with task_graph_scope(self.model, "wm"):
            outputs = self.inferencer.interleave_inference_wo_action(
                input_lists=vit_inputs + [prompt],
                understanding_output=False,
                cfg_text_scale=float(cfg_text_scale),
                cfg_img_scale=float(cfg_img_scale),
                cfg_interval=list(cfg_interval),
                timestep_shift=float(
                    self.config.get("timestep_shift", 1.0) if timestep_shift is None else timestep_shift
                ),
                num_timesteps=int(num_timesteps),
                cfg_renorm_min=float(cfg_renorm_min),
                cfg_renorm_type=cfg_renorm_type,
                image_noise_mode="noise",
                sequence_config=wm_sequence,
                sequence_images=sequence_images,
                show_tqdm=False,
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "image": outputs[0],
            "latency_ms": round(latency_ms, 2),
            "cfg_text_scale": float(cfg_text_scale),
            "cfg_img_scale": float(cfg_img_scale),
            "num_timesteps": int(num_timesteps),
            "timestep_shift": float(
                self.config.get("timestep_shift", 1.0) if timestep_shift is None else timestep_shift
            ),
            "model_name": self.model_name,
        }

    @torch.no_grad()
    def generate_text(
        self,
        *,
        images: list[Image.Image],
        prompt: str,
        max_new_tokens: int = 256,
        do_sample: bool = False,
        temperature: float = 0.3,
    ) -> dict[str, Any]:
        """Run visual question answering / text understanding."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with task_graph_scope(self.model, "vqa"):
            outputs = self.inferencer.interleave_inference_wo_action(
                input_lists=list(images) + [prompt],
                understanding_output=True,
                max_think_token_n=int(max_new_tokens),
                do_sample=bool(do_sample),
                text_temperature=float(temperature),
                show_tqdm=False,
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return {
            "text": outputs[0],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "model_name": self.model_name,
        }

    def status(self) -> dict[str, Any]:
        mem_alloc_mb = 0.0
        mem_res_mb = 0.0
        if self.device.type == "cuda":
            mem_alloc_mb = round(torch.cuda.memory_allocated(self.device) / (1024 ** 2), 1)
            mem_res_mb = round(torch.cuda.memory_reserved(self.device) / (1024 ** 2), 1)
        return {
            "loaded": True,
            "model_name": self.model_name,
            "model_family": self.family,
            "model_dir": str(self.model_dir),
            "device": str(self.device),
            "supports_image_gen": self.supports_image_gen,
            "supports_action": True,
            "default_cfg_text_scale": float(self.config.get("default_cfg_text_scale", 4.0)),
            "speed": self.speed_info,
            "load_seconds": self.load_seconds,
            "gpu_memory_allocated_mb": mem_alloc_mb,
            "gpu_memory_reserved_mb": mem_res_mb,
        }

    def unload(self) -> None:
        dev = self.device
        if self._flash_actions is not None:
            self._flash_actions.close()
            self._flash_actions = None
        for attr in ("inferencer", "model", "vae_model"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
