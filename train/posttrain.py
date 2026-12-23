# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Converged FSDP post-training entrypoint for Versal (versal4b, versal9b, versal16b).

Supports compact 38/20 dense nojoint action prediction (versal4b, versal9b) and
joint World Model + action prediction (versal16b) with all validated CUDA/Triton
training kernels preserved.
"""

from __future__ import annotations

import functools
import gc
import importlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from time import time
from typing import Any, Dict

import torch
import torch.distributed as dist
import wandb
import yaml
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.utils.data import DataLoader
from transformers import HfArgumentParser, set_seed
from transformers.optimization import get_constant_schedule_with_warmup

from data.action_sampling_contract import load_resume_action_statistics
from data.data_utils import add_special_tokens
from data.dataset_base_act import DataConfig, PackedDataset, collate_wrapper
from data.verse.config_snapshot import snapshot_dataset_configs
from modeling.action_repeat_sampling import validate_action_repeat_sampling
from modeling.autoencoder import encode_grouped_vae_images, load_ae
from modeling.bagelvla.vla_utils import ActionFlowSampler
from modeling.qwen2 import Qwen2Tokenizer
from train.action_training import all_ranks_finite, apply_action_defaults, cosine_multiplier
from train.checkpoint_io import (
    begin_checkpoint,
    checkpoint_lock,
    latest_complete_checkpoint,
    publish_checkpoint,
    rank_zero_call,
    write_json,
)
from train.fsdp_utils_act import (
    FSDPCheckpoint,
    FSDPConfig,
    fsdp_clip_grad_norm,
    fsdp_ema_setup,
    fsdp_ema_update,
    fsdp_wrapper,
    grad_checkpoint_check_fn,
)
from train.runtime_gc import TrainingGarbageCollector, preserve_gc_thresholds
from train.train_utils import create_logger


_MODEL_BACKEND_MODULES = {
    "bagelvla": "modeling.bagelvla",
    "uam_qwen35": "modeling.uam_qwen35",
}
_MODEL_BACKEND_EXPORTS = (
    "BagelConfig",
    "Bagel",
    "Qwen2Config",
    "Qwen2ForCausalLM",
    "SiglipVisionConfig",
    "SiglipVisionModel",
)


def _load_model_backend(model_family: str):
    if model_family not in _MODEL_BACKEND_MODULES:
        supported = ", ".join(sorted(_MODEL_BACKEND_MODULES))
        raise ValueError(f"Unsupported --model_family {model_family!r}; choose one of: {supported}")
    backend = importlib.import_module(_MODEL_BACKEND_MODULES[model_family])
    missing = [name for name in _MODEL_BACKEND_EXPORTS if not hasattr(backend, name)]
    if missing:
        raise ImportError(f"Model backend {model_family!r} missing exports: {', '.join(missing)}")
    return backend


def _load_backend_fsdp_layer_classes(backend):
    wrap_names = ("Qwen2DecoderLayer", "Qwen2MoTDecoderLayer", "SiglipEncoderLayer", "SiglipVisionTransformer")
    ckpt_names = ("Qwen2DecoderLayer", "Qwen2MoTDecoderLayer", "SiglipEncoderLayer")
    wrap_classes = tuple(dict.fromkeys(getattr(backend, name) for name in wrap_names))
    ckpt_classes = tuple(dict.fromkeys(getattr(backend, name) for name in ckpt_names))
    return wrap_classes, ckpt_classes


def _action_slot_target_dims(target):
    if target is None:
        return []
    if isinstance(target, int):
        return [target]
    if isinstance(target, str):
        target = target.strip()
        if not target:
            return []
        if "-" in target:
            start, end = target.split("-", 1)
            return list(range(int(start), int(end) + 1))
        return [int(target)]
    dims = []
    for item in target:
        dims.extend(_action_slot_target_dims(item))
    return dims


def collect_action_slot_log_specs(grouped_datasets):
    definitions: dict[str, set[tuple[int, ...]]] = {}
    dimension_names: dict[int, set[str]] = {}
    for grouped_dataset in grouped_datasets:
        for source in getattr(grouped_dataset, "sources", ()):
            codec = source.get("unified_action_codec")
            if codec is None:
                continue
            for slot in codec.slots:
                name = str(slot["name"])
                dims = tuple(_action_slot_target_dims(slot.get("target")))
                if not dims:
                    continue
                definitions.setdefault(name, set()).add(dims)
                for dim in dims:
                    dimension_names.setdefault(dim, set()).add(name)
    specs = []
    for name, target_layouts in definitions.items():
        if len(target_layouts) != 1:
            continue
        dims = next(iter(target_layouts))
        if any(dimension_names[dim] != {name} for dim in dims):
            continue
        specs.append((name, dims))
    return sorted(specs, key=lambda item: (min(item[1]), item[0], item[1]))


def align_action_loss_mask(
    action_loss_dim_mask,
    packed_action_timesteps,
    action_flow_sampler,
    timestep_shift,
    elementwise_action_loss,
):
    if action_loss_dim_mask is None:
        return None
    mask = action_loss_dim_mask
    if action_flow_sampler.action_flow_sampling != "no_flowmatching":
        processed = action_flow_sampler.process_timestep(
            timestep=packed_action_timesteps, timestep_shift=timestep_shift
        )
        mask = mask[processed > 0]
    if tuple(mask.shape) != tuple(elementwise_action_loss.shape):
        raise ValueError(
            f"Action loss/mask shape mismatch: loss={tuple(elementwise_action_loss.shape)}, "
            f"mask={tuple(mask.shape)}"
        )
    return mask


def action_slot_loss_parts(elementwise_action_loss, action_loss_mask, slot_specs):
    loss = elementwise_action_loss.detach().to(dtype=torch.float32)
    mask = (
        torch.ones_like(loss, dtype=torch.float32)
        if action_loss_mask is None
        else action_loss_mask.detach().to(device=loss.device, dtype=torch.float32)
    )
    numerators = loss.new_zeros(len(slot_specs))
    counts = loss.new_zeros(len(slot_specs))
    for index, (_, dims) in enumerate(slot_specs):
        dim_indexes = torch.as_tensor(dims, device=loss.device, dtype=torch.long)
        slot_mask = mask.index_select(1, dim_indexes)
        slot_loss = loss.index_select(1, dim_indexes)
        numerators[index] = torch.where(slot_mask > 0, slot_loss, torch.zeros_like(slot_loss)).sum()
        counts[index] = slot_mask.sum()
    return numerators, counts


@dataclass
class ModelArguments:
    model_family: str = field(default="uam_qwen35", metadata={"help": "'uam_qwen35' (versal4b/9b) or 'bagelvla' (versal16b)."})
    model_path: str = field(default="", metadata={"help": "Path to released Versal checkpoint dir or base HF model."})
    llm_path: str = field(default="", metadata={"help": "Optional explicit LLM path (defaults to model_path)."})
    vit_path: str = field(default="", metadata={"help": "Optional explicit ViT path (defaults to model_path)."})
    vae_path: str = field(default="", metadata={"help": "Optional explicit FLUX VAE path for versal16b."})
    llm_qk_norm: bool = field(default=True)
    tie_word_embeddings: bool = field(default=True)
    layer_module: str = field(default="Qwen35MoTDecoderLayer")
    moe_act: bool = field(default=True)
    action_dim: int = field(default=38)
    action_flow_sampling: str = field(default="beta")
    use_proprio: bool = field(default=True)
    proprio_dim: int = field(default=20)
    use_intrinsic: bool = field(default=True)
    intrinsic_dim: int = field(default=4)
    use_wrist_extrinsic: bool = field(default=True)
    wrist_extrinsic_dim: int = field(default=9)
    use_wrist_intrinsic: bool = field(default=True)
    wrist_intrinsic_dim: int = field(default=4)
    action_intermediate_size: int = field(default=0)
    action_hidden_size: int = field(default=0)
    action_adaln: bool = field(default=True)
    max_action_lens: int = field(default=50)
    max_latent_size: int = field(default=32)
    latent_patch_size: int = field(default=2)
    vit_patch_size: int = field(default=32)
    vit_max_num_patch_per_side: int = field(default=70)
    connector_act: str = field(default="gelu_pytorch_tanh")
    interpolate_pos: bool = field(default=False)
    vit_select_layer: int = field(default=-2)
    vit_rope: bool = field(default=False)
    text_cond_dropout_prob: float = field(default=0.1)
    vae_cond_dropout_prob: float = field(default=0.0)
    vit_cond_dropout_prob: float = field(default=0.0)


@dataclass
class DataArguments:
    dataset_config_file: str = field(default="configs/datasets/posttrain_versal_vla.yaml")
    data_seed: int = field(default=42)
    num_workers: int = field(default=8)
    prefetch_factor: int = field(default=4)
    persistent_workers: bool = field(default=True)
    non_blocking_transfer: bool = field(default=True)
    max_num_tokens_per_sample: int = field(default=5500)
    max_num_tokens: int = field(default=5500)
    prefer_buffer_before: int = field(default=5000)
    max_buffer_size: int = field(default=50)


@dataclass
class TrainingArguments:
    results_dir: str = field(default="outputs/posttrain")
    checkpoint_dir: str = field(default="outputs/posttrain/checkpoints")
    wandb_project: str = field(default="versal")
    wandb_name: str = field(default="posttrain")
    wandb_dir: str = field(default="outputs/wandb")
    wandb_resume: str = field(default="allow")
    wandb_offline: bool = field(default=True)
    global_seed: int = field(default=4396)
    auto_resume: bool = field(default=True)
    resume_from: str = field(default=None)
    resume_model_only: bool = field(default=True)
    finetune_from_ema: bool = field(default=False)
    finetune_from_hf: bool = field(default=False)
    copy_init_moe: bool = field(default=False)
    log_every: int = field(default=10)
    save_every: int = field(default=2000)
    total_steps: int = field(default=20000)
    warmup_steps: int = field(default=500)
    lr_scheduler: str = field(default="cosine")
    lr: float = field(default=1e-5)
    vlm_lr: float = field(default=None)
    wm_lr: float = field(default=None)
    action_lr: float = field(default=1e-4)
    min_lr: float = field(default=1e-6)
    beta1: float = field(default=0.9)
    beta2: float = field(default=0.95)
    eps: float = field(default=1e-15)
    ema: float = field(default=0.0)
    max_grad_norm: float = field(default=1.0)
    timestep_shift: float = field(default=1.0)
    action_noise_repeats: int = field(default=8)
    action_repeat_sampling: str = field(default="combined")
    mse_weight: float = field(default=1.0)
    ce_weight: float = field(default=1.0)
    act_mse_weight: float = field(default=1.0)
    ce_loss_reweighting: bool = field(default=False)
    expected_num_tokens: int = field(default=5000)
    use_flex: bool = field(default=True)
    activation_checkpointing: bool = field(default=False)
    memory_cleanup_every: int = field(default=0)
    torch_compile: bool = field(default=False)
    torch_compile_backend: str = field(default="inductor")
    torch_compile_mode: str = field(default="default")
    torch_compile_dynamic: bool = field(default=True)
    num_replicate: int = field(default=1)
    num_shard: int = field(default=1)
    sharding_strategy: str = field(default="FULL_SHARD")
    backward_prefetch: str = field(default="BACKWARD_PRE")
    cpu_offload: bool = field(default=False)
    freeze_llm: bool = field(default=False)
    freeze_vit: bool = field(default=False)
    freeze_vae: bool = field(default=True)
    freeze_und: bool = field(default=False)
    visual_gen: bool = field(default=False)
    visual_und: bool = field(default=True)
    action_pred: bool = field(default=True)
    use_ce_loss: bool = field(default=False)
    use_mse_loss: bool = field(default=True)


def has_custom_lr_groups(training_args) -> bool:
    return any(getattr(training_args, name) is not None for name in ("vlm_lr", "wm_lr", "action_lr"))


def resolve_group_lrs(training_args) -> dict[str, float]:
    base_lr = float(training_args.lr)
    return {
        "vlm": base_lr if training_args.vlm_lr is None else float(training_args.vlm_lr),
        "wm": base_lr if training_args.wm_lr is None else float(training_args.wm_lr),
        "action": base_lr if training_args.action_lr is None else float(training_args.action_lr),
    }


def infer_lr_group(param_name: str) -> str:
    clean = param_name.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
    if any(
        tok in clean
        for tok in (
            "_moe_act", ".act.", "act2llm", "llm2act", "proprio2llm",
            "intrinsic2llm", "wrist_extrinsic", "wrist_intrinsic",
            "action_time_input", "action_pos_embed", "action_attn_adaln",
            "action_mlp_adaln", "action_final_adaln",
        )
    ):
        return "action"
    if any(tok in clean for tok in ("_moe_gen", ".gen.", "vae2llm", "llm2vae", "time_embedder", "latent_pos_embed")):
        return "wm"
    return "vlm"


def build_optimizer_param_groups(model, training_args):
    group_lrs = resolve_group_lrs(training_args)
    buckets = {name: [] for name in ("vlm", "wm", "action")}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        buckets[infer_lr_group(name)].append(param)
    param_groups = [
        {"name": name, "params": params, "lr": group_lrs[name]}
        for name, params in buckets.items()
        if params
    ]
    return param_groups, buckets, group_lrs


def validate_dataset_transform_strides(dataset_meta: Dict[str, Any], *, vit_stride=None, vae_stride=None):
    for name, group in dataset_meta.items():
        if not isinstance(group, dict):
            continue
        if vit_stride is not None and "vit_image_transform_args" in group:
            s = int(group["vit_image_transform_args"].get("image_stride", vit_stride))
            if s != int(vit_stride):
                raise ValueError(f"Dataset {name}: vit image_stride={s} != model vit_patch_size={vit_stride}")
        if vae_stride is not None and "image_transform_args" in group:
            s = int(group["image_transform_args"].get("image_stride", vae_stride))
            if s != int(vae_stride):
                raise ValueError(f"Dataset {name}: vae image_stride={s} != model vae_stride={vae_stride}")


def save_training_checkpoint(
    *,
    curr_step,
    completed_steps,
    training_args,
    data_status,
    fsdp_model,
    ema_model,
    optimizer,
    scheduler,
    logger,
    fsdp_config,
    inference_config=None,
):
    with checkpoint_lock(training_args.results_dir):
        staging = begin_checkpoint(training_args.checkpoint_dir, curr_step)
        FSDPCheckpoint.fsdp_save_ckpt(
            ckpt_dir=str(staging),
            train_steps=completed_steps,
            model=fsdp_model,
            ema_model=ema_model,
            optimizer=optimizer,
            scheduler=scheduler,
            logger=logger,
            fsdp_config=fsdp_config,
            data_status=data_status,
        )
        if inference_config is not None and dist.get_rank() == 0:
            from modeling.uam_qwen35.inference_config import write_inference_config
            write_inference_config(staging, inference_config)
        dist.barrier()
        if dist.get_rank() == 0:
            final_dir = publish_checkpoint(staging, curr_step, training_args.checkpoint_dir)
            logger.info(f"Published checkpoint: {final_dir}")
        dist.barrier()


def restore_training_state(*, resume_from, resume_model_only, optimizer, scheduler, fsdp_config):
    if resume_from is None or resume_model_only:
        return optimizer, scheduler, 0, None
    return FSDPCheckpoint.try_load_train_state(resume_from, optimizer, scheduler, fsdp_config)


@preserve_gc_thresholds()
def main() -> None:
    assert torch.cuda.is_available(), "CUDA is required for Versal post-training."
    dist.init_process_group("nccl")
    device = dist.get_rank() % torch.cuda.device_count()
    torch.cuda.set_device(device)

    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Fill llm_path / vit_path from model_path if omitted.
    if not model_args.llm_path:
        model_args.llm_path = model_args.model_path
    if not model_args.vit_path:
        model_args.vit_path = model_args.model_path

    # Detect self-contained Versal release folder (single or sharded safetensors).
    release_dir = Path(model_args.model_path)
    has_release_weights = (
        (release_dir / "model.safetensors").is_file()
        or (release_dir / "model.safetensors.index.json").is_file()
    )
    is_versal_release = (release_dir / "versal_config.json").is_file() and has_release_weights
    if is_versal_release and not training_args.resume_from:
        training_args.resume_from = str(release_dir)
        training_args.resume_model_only = True

    apply_action_defaults(model_args, training_args, sys.argv[1:])
    if training_args.action_pred:
        validate_action_repeat_sampling(
            training_args.action_repeat_sampling,
            training_args.action_noise_repeats,
            model_args.action_flow_sampling,
        )
    if training_args.visual_gen and not training_args.freeze_vae:
        raise ValueError("Set --freeze_vae True when --visual_gen True.")

    model_backend = _load_model_backend(model_args.model_family)
    BagelConfig = model_backend.BagelConfig
    Bagel = model_backend.Bagel
    Qwen2Config = model_backend.Qwen2Config
    Qwen2ForCausalLM = model_backend.Qwen2ForCausalLM
    SiglipVisionConfig = model_backend.SiglipVisionConfig
    SiglipVisionModel = model_backend.SiglipVisionModel

    fsdp_transformer_layer_cls = ()
    activation_checkpoint_layer_cls = ()
    if model_args.model_family == "uam_qwen35":
        model_backend.validate_training_args(model_args, training_args)
        fsdp_transformer_layer_cls, activation_checkpoint_layer_cls = _load_backend_fsdp_layer_classes(model_backend)

    if dist.get_rank() == 0:
        os.makedirs(training_args.results_dir, exist_ok=True)
        os.makedirs(training_args.checkpoint_dir, exist_ok=True)
        logger = create_logger(training_args.results_dir, dist.get_rank())
        wandb.init(
            project=training_args.wandb_project,
            dir=training_args.wandb_dir,
            name=training_args.wandb_name,
            resume=training_args.wandb_resume,
            mode="offline" if training_args.wandb_offline else "online",
        )
        wandb.config.update(training_args, allow_val_change=True)
        wandb.config.update(model_args, allow_val_change=True)
        wandb.config.update(data_args, allow_val_change=True)
        write_json(Path(training_args.results_dir) / "training_args.json", training_args.__dict__)
        write_json(Path(training_args.results_dir) / "model_args.json", model_args.__dict__)
        write_json(Path(training_args.results_dir) / "data_args.json", data_args.__dict__)
        copied = snapshot_dataset_configs(data_args.dataset_config_file, training_args.results_dir)
        logger.info(f"Saved dataset config snapshot: {copied}")
    else:
        logger = create_logger(None, dist.get_rank())
    dist.barrier()

    # Auto-resume check.
    if training_args.auto_resume:
        def find_resume_checkpoint():
            with checkpoint_lock(training_args.results_dir):
                return latest_complete_checkpoint(
                    [training_args.checkpoint_dir, training_args.results_dir],
                    logger=logger,
                    cleanup=True,
                )
        resume_from = rank_zero_call(find_resume_checkpoint)
        if resume_from is None:
            resume_from = training_args.resume_from
            resume_model_only = training_args.resume_model_only
            finetune_from_ema = training_args.finetune_from_ema if resume_model_only else False
        else:
            resume_model_only = False
            finetune_from_ema = False
    else:
        resume_from = training_args.resume_from
        resume_model_only = training_args.resume_model_only
        finetune_from_ema = training_args.finetune_from_ema if resume_model_only else False

    resume_action_statistics = load_resume_action_statistics(resume_from, model_only=resume_model_only)
    seed = training_args.global_seed * dist.get_world_size() + dist.get_rank()
    set_seed(seed)

    # Build model architecture (from config directly when loading a released Versal checkpoint).
    if training_args.finetune_from_hf or model_args.model_family == "bagelvla":
        llm_config = Qwen2Config.from_json_file(os.path.join(model_args.model_path, "llm_config.json"))
    else:
        llm_config = Qwen2Config.from_pretrained(model_args.llm_path)

    llm_config.layer_module = model_args.layer_module
    llm_config.qk_norm = model_args.llm_qk_norm
    llm_config.tie_word_embeddings = model_args.tie_word_embeddings
    llm_config.freeze_und = training_args.freeze_und
    llm_config.moe_act = model_args.moe_act
    llm_config.action_dim = model_args.action_dim
    llm_config.use_proprio = model_args.use_proprio
    llm_config.proprio_dim = model_args.proprio_dim
    llm_config.use_intrinsic = model_args.use_intrinsic
    llm_config.intrinsic_dim = model_args.intrinsic_dim
    llm_config.use_wrist_extrinsic = model_args.use_wrist_extrinsic
    llm_config.wrist_extrinsic_dim = model_args.wrist_extrinsic_dim
    llm_config.use_wrist_intrinsic = model_args.use_wrist_intrinsic
    llm_config.wrist_intrinsic_dim = model_args.wrist_intrinsic_dim
    llm_config.action_intermediate_size = model_args.action_intermediate_size
    llm_config.action_hidden_size = model_args.action_hidden_size or llm_config.hidden_size
    llm_config.action_adaln = model_args.action_adaln

    # When resuming from a full Versal checkpoint (release or training checkpoint), avoid
    # wasting time loading base HF weights that will be overwritten immediately.
    skip_base_weights = is_versal_release or (resume_from is not None and model_args.model_family == "bagelvla")
    if training_args.finetune_from_hf or skip_base_weights:
        language_model = Qwen2ForCausalLM(llm_config)
    else:
        language_model = Qwen2ForCausalLM.from_pretrained(model_args.llm_path, config=llm_config)

    if training_args.copy_init_moe:
        language_model.init_moe()

    vit_config = None
    vit_model = None
    if training_args.visual_und:
        if training_args.finetune_from_hf or model_args.model_family == "bagelvla":
            vit_config = SiglipVisionConfig.from_json_file(os.path.join(model_args.model_path, "vit_config.json"))
        else:
            vit_config = SiglipVisionConfig.from_pretrained(model_args.vit_path)
        if model_args.model_family == "bagelvla":
            vit_config.num_hidden_layers = vit_config.num_hidden_layers + 1 + model_args.vit_select_layer
            vit_config.rope = model_args.vit_rope
        if training_args.finetune_from_hf or skip_base_weights:
            vit_model = SiglipVisionModel(vit_config)
        else:
            vit_model = SiglipVisionModel.from_pretrained(model_args.vit_path, config=vit_config)

    vae_model = None
    vae_config = None
    if training_args.visual_gen:
        vae_file = model_args.vae_path or os.path.join(model_args.model_path, "ae.safetensors")
        vae_model, vae_config = load_ae(local_path=vae_file)

    config = BagelConfig(
        visual_gen=training_args.visual_gen,
        visual_und=training_args.visual_und,
        action_pred=training_args.action_pred,
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=vae_config,
        latent_patch_size=model_args.latent_patch_size,
        max_latent_size=model_args.max_latent_size,
        max_action_lens=model_args.max_action_lens,
        vit_max_num_patch_per_side=model_args.vit_max_num_patch_per_side,
        connector_act=model_args.connector_act,
        interpolate_pos=model_args.interpolate_pos,
        timestep_shift=training_args.timestep_shift,
        action_noise_repeats=training_args.action_noise_repeats,
        action_repeat_sampling=training_args.action_repeat_sampling,
    )
    action_flow_sampler = ActionFlowSampler(model_args.action_flow_sampling) if training_args.action_pred else None
    model = Bagel(language_model, vit_model, config, action_flow_sampler=action_flow_sampler)

    if training_args.visual_und and model_args.model_family == "bagelvla":
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config)

    tokenizer = Qwen2Tokenizer.from_pretrained(model_args.model_path if (training_args.finetune_from_hf or model_args.model_family == "bagelvla") else model_args.llm_path)
    tokenizer, new_token_ids, num_new_tokens = add_special_tokens(tokenizer)
    if num_new_tokens > 0:
        model.language_model.resize_token_embeddings(len(tokenizer))
        model.config.llm_config.vocab_size = len(tokenizer)
        model.language_model.config.vocab_size = len(tokenizer)

    if training_args.freeze_vae and vae_model is not None:
        for p in vae_model.parameters():
            p.requires_grad = False
    if training_args.freeze_llm:
        model.language_model.eval()
        for p in model.language_model.parameters():
            p.requires_grad = False
    if training_args.freeze_vit and vit_model is not None:
        model.vit_model.eval()
        for p in model.vit_model.parameters():
            p.requires_grad = False

    fsdp_config = FSDPConfig(
        sharding_strategy=training_args.sharding_strategy,
        backward_prefetch=training_args.backward_prefetch,
        cpu_offload=training_args.cpu_offload,
        num_replicate=training_args.num_replicate,
        num_shard=training_args.num_shard,
        transformer_layer_cls=fsdp_transformer_layer_cls,
        activation_checkpoint_layer_cls=activation_checkpoint_layer_cls,
    )
    model.float()

    disable_ema = os.environ.get("UAM_DISABLE_EMA", "1") == "1" or float(training_args.ema) <= 0.0
    if disable_ema:
        ema_model = None
        if os.environ.get("STAGE_MODEL_ON_GPU", "0") == "1":
            model.to(torch.device("cuda", device))
    else:
        from copy import deepcopy
        ema_model = deepcopy(model)

    if os.environ.get("SERIALIZE_CHECKPOINT_LOAD", "1") == "1" and dist.get_world_size() > 1 and resume_from is not None:
        for load_rank in range(dist.get_world_size()):
            if dist.get_rank() == load_rank:
                model, ema_model = FSDPCheckpoint.try_load_ckpt(
                    resume_from, logger, model, ema_model,
                    resume_from_ema=finetune_from_ema, require_complete=not resume_model_only,
                )
            dist.barrier()
    else:
        model, ema_model = FSDPCheckpoint.try_load_ckpt(
            resume_from, logger, model, ema_model,
            resume_from_ema=finetune_from_ema, require_complete=not resume_model_only,
        )

    use_custom_lr_groups = has_custom_lr_groups(training_args)
    fsdp_model = fsdp_wrapper(
        model, fsdp_config, use_orig_params=use_custom_lr_groups or training_args.torch_compile
    )
    if ema_model is not None:
        ema_model = fsdp_ema_setup(ema_model, fsdp_config, use_orig_params=use_custom_lr_groups)

    if training_args.activation_checkpointing:
        apply_activation_checkpointing(
            fsdp_model,
            checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
            check_fn=functools.partial(grad_checkpoint_check_fn, extra_layer_cls=fsdp_config.activation_checkpoint_layer_cls),
        )
        logger.info("Activation checkpointing enabled.")

    if training_args.torch_compile:
        torch._dynamo.config.capture_scalar_outputs = True
        fsdp_model.compile(
            backend=training_args.torch_compile_backend,
            mode=training_args.torch_compile_mode,
            dynamic=training_args.torch_compile_dynamic,
            fullgraph=False,
        )

    optimizer_params = fsdp_model.parameters()
    if use_custom_lr_groups:
        optimizer_params, _, group_lrs = build_optimizer_param_groups(fsdp_model, training_args)
        if dist.get_rank() == 0:
            summary = ", ".join(f"{name}: lr={group_lrs[name]:.3e}" for name in ("vlm", "wm", "action"))
            logger.info(f"Optimizer LR groups: {summary}")

    use_fused_adamw = os.environ.get("UAM_FUSED_ADAMW", "1") == "1" and os.environ.get("LOW_MEMORY_ADAMW", "0") != "1"
    adamw_kwargs = dict(lr=training_args.lr, betas=(training_args.beta1, training_args.beta2), eps=training_args.eps, weight_decay=0)
    if use_fused_adamw:
        adamw_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(optimizer_params, **adamw_kwargs)

    if training_args.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: cosine_multiplier(
                step, training_args.warmup_steps, training_args.total_steps, training_args.min_lr / training_args.lr
            ),
        )
    elif training_args.lr_scheduler == "constant":
        scheduler = get_constant_schedule_with_warmup(optimizer=optimizer, num_warmup_steps=training_args.warmup_steps)
    else:
        raise ValueError(f"Unsupported lr_scheduler: {training_args.lr_scheduler!r}")

    optimizer, scheduler, train_step, data_status = restore_training_state(
        resume_from=resume_from,
        resume_model_only=resume_model_only,
        optimizer=optimizer,
        scheduler=scheduler,
        fsdp_config=fsdp_config,
    )

    with open(data_args.dataset_config_file, "r", encoding="utf-8") as stream:
        dataset_meta = yaml.safe_load(os.path.expandvars(stream.read()))

    dataset_config = DataConfig(
        grouped_datasets=dataset_meta,
        config_dir=os.path.dirname(os.path.abspath(data_args.dataset_config_file)),
        resume_action_statistics=resume_action_statistics,
    )
    dataset_config.text_cond_dropout_prob = model_args.text_cond_dropout_prob
    if training_args.visual_und:
        dataset_config.vit_patch_size = model_args.vit_patch_size
        dataset_config.max_num_patch_per_side = model_args.vit_max_num_patch_per_side
        dataset_config.vit_cond_dropout_prob = model_args.vit_cond_dropout_prob
    vae_image_downsample = None
    if training_args.visual_gen:
        vae_image_downsample = model_args.latent_patch_size * vae_config.downsample
        dataset_config.vae_image_downsample = vae_image_downsample
        dataset_config.max_latent_size = model_args.max_latent_size
        dataset_config.vae_cond_dropout_prob = model_args.vae_cond_dropout_prob

    validate_dataset_transform_strides(
        dataset_meta,
        vit_stride=model_args.vit_patch_size if training_args.visual_und else None,
        vae_stride=vae_image_downsample if training_args.visual_gen else None,
    )

    if training_args.action_pred:
        for group_name, group in dataset_config.grouped_datasets.items():
            if not isinstance(group, dict) or not group.get("predict_action"):
                continue
            for key, model_value in (
                ("use_proprio", model_args.use_proprio),
                ("use_intrinsic", model_args.use_intrinsic),
                ("use_wrist_extrinsic", model_args.use_wrist_extrinsic),
                ("use_wrist_intrinsic", model_args.use_wrist_intrinsic),
            ):
                configured = group.get(key)
                if configured is not None and bool(configured) != bool(model_value):
                    raise ValueError(f"Dataset {group_name}: {key}={configured!r} != model {model_value!r}")
                group.setdefault(key, bool(model_value))

    packed_sequence_builder = getattr(model_backend, "build_packed_training_sequence", None)
    train_dataset = PackedDataset(
        dataset_config,
        tokenizer=tokenizer,
        special_tokens=new_token_ids,
        local_rank=dist.get_rank(),
        world_size=dist.get_world_size(),
        num_workers=data_args.num_workers,
        expected_num_tokens=training_args.expected_num_tokens,
        max_num_tokens_per_sample=data_args.max_num_tokens_per_sample,
        max_num_tokens=data_args.max_num_tokens,
        max_buffer_size=data_args.max_buffer_size,
        prefer_buffer_before=data_args.prefer_buffer_before,
        interpolate_pos=model_args.interpolate_pos,
        use_flex=training_args.use_flex,
        data_status=data_status,
        action_flow_sampler=action_flow_sampler,
        use_proprio=model_args.use_proprio,
        sequence_builder=packed_sequence_builder,
    )

    action_statistics_by_dataset = {
        ds.dataset_name: ds.action_statistics
        for ds in train_dataset.grouped_datasets
        if hasattr(ds, "action_statistics")
    }
    if dist.get_rank() == 0 and action_statistics_by_dataset:
        payload = (
            next(iter(action_statistics_by_dataset.values()))
            if len(action_statistics_by_dataset) == 1
            else action_statistics_by_dataset
        )
        write_json(Path(training_args.results_dir) / "action_stats.json", payload)

    qwen35_inference_config = None
    if model_args.model_family == "uam_qwen35":
        from modeling.uam_qwen35.inference_config import build_inference_config, write_inference_config
        qwen35_inference_config = build_inference_config(
            dataset_meta, data_args.dataset_config_file, model_args, training_args,
            action_statistics_by_dataset, datasets=train_dataset.grouped_datasets,
        )
        if dist.get_rank() == 0:
            write_inference_config(training_args.results_dir, qwen35_inference_config)

    action_slot_log_specs = collect_action_slot_log_specs(train_dataset.grouped_datasets)
    train_dataset.set_epoch(data_args.data_seed)

    dataloader_kwargs: dict[str, Any] = dict(
        dataset=train_dataset,
        batch_size=1,
        num_workers=data_args.num_workers,
        pin_memory=True,
        collate_fn=collate_wrapper(),
        drop_last=True,
    )
    if data_args.num_workers > 0:
        dataloader_kwargs["prefetch_factor"] = data_args.prefetch_factor
        dataloader_kwargs["persistent_workers"] = data_args.persistent_workers
        dataloader_kwargs["multiprocessing_context"] = "spawn"
    train_loader = DataLoader(**dataloader_kwargs)

    if training_args.visual_gen:
        vae_model.to(device).eval()
    fsdp_model.train()
    if ema_model is not None:
        ema_model.eval()

    start_time = time()
    log_step_timing = os.environ.get("UAM_LOG_STEP_TIMING", "1") == "1" and dist.get_rank() == 0
    timing_window = []
    data_wait_accum = 0.0
    iter_mark = time()
    made_training_progress = False
    training_gc = TrainingGarbageCollector(int(os.environ.get("UAM_TRAIN_GC_EVERY", "1000")), dist.barrier)
    logger.info(f"Post-training for {training_args.total_steps} steps, starting at {train_step}...")

    curr_step = train_step
    consecutive_nonfinite = 0
    for data in train_loader:
        if curr_step >= training_args.total_steps:
            break
        if log_step_timing:
            data_wait_accum += time() - iter_mark
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_start.record()

        training_gc.step(curr_step)
        optimizer.zero_grad(set_to_none=True)
        data = data.cuda(device, non_blocking=data_args.non_blocking_transfer).to_dict()
        data_indexes = data.pop("batch_data_indexes", None)
        ce_loss_weights = data.pop("ce_loss_weights", None)
        log_action_slots = bool(action_slot_log_specs) and (curr_step % training_args.log_every == 0)
        action_slot_log_parts = None

        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            if training_args.visual_gen and "padded_images" in data:
                with torch.no_grad():
                    padded_images = data.pop("padded_images")
                    vae_image_shapes = data.pop("vae_image_shapes")
                    vae_image_encode_mask = data.pop("vae_image_encode_mask")
                    data["padded_latent"] = encode_grouped_vae_images(
                        vae_model,
                        padded_images,
                        vae_image_shapes,
                        vae_image_encode_mask,
                        downsample=vae_config.downsample,
                        latent_channels=vae_config.z_channels,
                    )
            loss_dict = fsdp_model(**data)

        loss = loss_dict.pop("loss_anchor")
        ce = loss_dict["ce"]

        local_ce_tokens_n = float(len(data.get("ce_loss_indexes", ())))
        local_act_mse_tokens_n = float(len(data.get("action_loss_indexes", ()))) if training_args.action_pred else 0.0
        local_act_mse_dims_t = (
            data["action_loss_dim_mask"].sum().to(device=device, dtype=torch.float64)
            if (training_args.action_pred and "action_loss_dim_mask" in data)
            else torch.zeros((), device=device, dtype=torch.float64)
        )
        global_counts = torch.stack((
            torch.tensor(local_ce_tokens_n, device=device, dtype=torch.float64),
            torch.tensor(local_act_mse_tokens_n, device=device, dtype=torch.float64),
            local_act_mse_dims_t,
        ))
        dist.all_reduce(global_counts, op=dist.ReduceOp.SUM)
        total_ce_tokens = global_counts[0].to(torch.int64)
        total_act_mse_tokens = global_counts[1].to(torch.int64)
        total_act_mse_dims = global_counts[2].to(torch.float32)

        if ce is not None:
            if training_args.ce_loss_reweighting and ce_loss_weights is not None:
                total_w = ce_loss_weights.sum().clone()
                dist.all_reduce(total_w, op=dist.ReduceOp.SUM)
                ce = (ce * ce_loss_weights).sum() * dist.get_world_size() / total_w
            else:
                ce = ce.sum() * dist.get_world_size() / total_ce_tokens.clamp_min(1)
            loss_dict["ce"] = ce.detach()
            if training_args.use_ce_loss:
                loss = loss + ce * training_args.ce_weight
        else:
            loss_dict["ce"] = torch.tensor(0.0, device=device)

        if training_args.visual_gen:
            total_mse_tokens = torch.tensor(len(data.get("mse_loss_indexes", ())), device=device)
            dist.all_reduce(total_mse_tokens, op=dist.ReduceOp.SUM)
        else:
            total_mse_tokens = torch.tensor(0, device=device)

        if training_args.visual_gen and loss_dict["mse"] is not None and "mse_loss_indexes" in data:
            mse = loss_dict["mse"].mean(dim=-1).sum() * dist.get_world_size() / total_mse_tokens.clamp_min(1)
            loss_dict["mse"] = mse.detach()
            if training_args.use_mse_loss:
                loss = loss + mse * training_args.mse_weight
        else:
            loss_dict["mse"] = torch.tensor(0.0, device=device)

        if training_args.action_pred and loss_dict["act_mse"] is not None and "action_loss_indexes" in data:
            act_mse = loss_dict["act_mse"]
            if log_action_slots:
                action_slot_mask = align_action_loss_mask(
                    data.get("action_loss_dim_mask"),
                    data.get("packed_action_timesteps"),
                    action_flow_sampler,
                    training_args.timestep_shift,
                    act_mse,
                )
                action_slot_log_parts = action_slot_loss_parts(act_mse, action_slot_mask, action_slot_log_specs)
            if "action_loss_dim_mask" in data:
                act_mse = act_mse.sum() * dist.get_world_size() / total_act_mse_dims.clamp_min(1.0)
            else:
                act_mse = act_mse.mean(dim=-1).sum() * dist.get_world_size() / total_act_mse_tokens.clamp_min(1)
            loss_dict["act_mse"] = act_mse.detach()
            loss = loss + act_mse * training_args.act_mse_weight
        else:
            loss_dict["act_mse"] = torch.tensor(0.0, device=device)

        if not all_ranks_finite(loss):
            consecutive_nonfinite += 1
            if consecutive_nonfinite >= 10:
                raise FloatingPointError("Ten consecutive nonfinite training batches")
            logger.warning(f"Step {curr_step}: nonfinite loss; skipping update")
            iter_mark = time()
            continue

        if log_step_timing:
            ev_fwd = torch.cuda.Event(enable_timing=True)
            ev_fwd.record()
        loss.backward()
        if log_step_timing:
            ev_bwd = torch.cuda.Event(enable_timing=True)
            ev_bwd.record()
        total_norm = fsdp_clip_grad_norm(fsdp_model, training_args.max_grad_norm)
        if log_step_timing:
            ev_clip = torch.cuda.Event(enable_timing=True)
            ev_clip.record()

        if not all_ranks_finite(total_norm):
            optimizer.zero_grad(set_to_none=True)
            consecutive_nonfinite += 1
            if consecutive_nonfinite >= 10:
                raise FloatingPointError("Ten consecutive nonfinite gradients")
            logger.warning(f"Step {curr_step}: nonfinite gradients; skipping update")
            iter_mark = time()
            continue

        consecutive_nonfinite = 0
        optimizer.step()
        scheduler.step()
        if log_step_timing:
            ev_opt = torch.cuda.Event(enable_timing=True)
            ev_opt.record()
        if ema_model is not None:
            fsdp_ema_update(ema_model, fsdp_model, decay=training_args.ema)
        if log_step_timing:
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_end.record()
            timing_window.append((ev_start, ev_fwd, ev_bwd, ev_clip, ev_opt, ev_end))
        made_training_progress = True

        if curr_step % training_args.log_every == 0:
            torch.cuda.synchronize()
            end_time = time()
            steps_per_sec = training_args.log_every / max(end_time - start_time, 1e-6)
            message = f"(step={curr_step:07d}) "
            wandb_log = {}
            for key in ("mse", "ce", "act_mse"):
                value = loss_dict.get(key)
                if not isinstance(value, torch.Tensor) or value.numel() != 1:
                    continue
                avg_loss = value.detach().to(device=device, dtype=torch.float32).clone()
                dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
                avg_loss = avg_loss.item() / dist.get_world_size()
                message += f"Train Loss {key}: {avg_loss:.4f}, "
                wandb_log[key] = avg_loss

            if action_slot_log_parts is not None:
                totals = torch.stack(action_slot_log_parts, dim=1)
                dist.all_reduce(totals, op=dist.ReduceOp.SUM)
                slot_msgs = []
                for (slot_name, _), (num, cnt) in zip(action_slot_log_specs, totals):
                    if cnt.item() > 0:
                        val = (num / cnt).item()
                        wandb_log[f"action_slot/{slot_name}"] = val
                        slot_msgs.append(f"{slot_name}: {val:.4f}")
                if slot_msgs:
                    message += "Action Slot Loss [" + ", ".join(slot_msgs) + "], "

            message += f"Train Steps/Sec: {steps_per_sec:.2f}, "
            if log_step_timing and timing_window:
                n_t = len(timing_window)
                t_data = 1000.0 * data_wait_accum / n_t
                t_fwd = sum(e[0].elapsed_time(e[1]) for e in timing_window) / n_t
                t_bwd = sum(e[1].elapsed_time(e[2]) for e in timing_window) / n_t
                t_clip = sum(e[2].elapsed_time(e[3]) for e in timing_window) / n_t
                t_opt = sum(e[3].elapsed_time(e[4]) for e in timing_window) / n_t
                message += f"Step Timing(ms) [data: {t_data:.1f}, fwd: {t_fwd:.1f}, bwd: {t_bwd:.1f}, clip: {t_clip:.1f}, opt: {t_opt:.1f}], "
                wandb_log.update({
                    "timing/data_ms": t_data, "timing/fwd_ms": t_fwd,
                    "timing/bwd_ms": t_bwd, "timing/clip_ms": t_clip, "timing/opt_ms": t_opt,
                })
                timing_window.clear()
                data_wait_accum = 0.0
            logger.info(message)
            wandb_log["lr"] = optimizer.param_groups[0]["lr"]
            wandb_log["total_norm"] = total_norm.item()
            if dist.get_rank() == 0:
                wandb.log(wandb_log, step=curr_step)
            start_time = time()

        if data_status is None:
            data_status = {}
        for item in data_indexes:
            data_status.setdefault(item["dataset_name"], {})[item["worker_id"]] = item["data_indexes"]

        if training_args.memory_cleanup_every > 0 and curr_step % training_args.memory_cleanup_every == 0:
            del data, loss_dict, loss
            gc.collect()
            torch.cuda.empty_cache()

        if curr_step > 0 and curr_step % training_args.save_every == 0:
            data = loss_dict = loss = None
            save_training_checkpoint(
                curr_step=curr_step,
                completed_steps=curr_step + 1,
                training_args=training_args,
                data_status=data_status,
                fsdp_model=fsdp_model,
                ema_model=ema_model,
                optimizer=optimizer,
                scheduler=scheduler,
                logger=logger,
                fsdp_config=fsdp_config,
                inference_config=qwen35_inference_config,
            )

        curr_step += 1
        iter_mark = time()

    if made_training_progress:
        data = loss_dict = loss = None
        save_training_checkpoint(
            curr_step=curr_step,
            completed_steps=curr_step,
            training_args=training_args,
            data_status=data_status,
            fsdp_model=fsdp_model,
            ema_model=ema_model,
            optimizer=optimizer,
            scheduler=scheduler,
            logger=logger,
            fsdp_config=fsdp_config,
            inference_config=qwen35_inference_config,
        )

    logger.info("Done!")
    if dist.get_rank() == 0:
        wandb.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
