# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

import functools
import json
import os

import torch
import torch.distributed as dist
from torch import nn
import torch.distributed.fsdp._traversal_utils as traversal_utils
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import (
    CPUOffload,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    BackwardPrefetch,
    ShardingStrategy,
    FullStateDictConfig,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from safetensors.torch import load_file
from train.checkpoint_io import (
    all_rank_call, rank_zero_call, save_torch_state, stream_safetensors, write_json,
)

from modeling.bagelvla.modeling_utils import MLPconnector, TimestepEmbedder, PositionEmbedding
from modeling.bagelvla.qwen2_navit import (
    Qwen2DecoderLayer,
    Qwen2MoEDecoderLayer,
    Qwen2MoTDecoderLayer,
)
from modeling.bagelvla.siglip_navit import SiglipEncoderLayer, SiglipVisionTransformer


def _shape_numel(shape):
    numel = 1
    for dim in shape:
        numel *= dim
    return numel


def _unwrap_fsdp(module):
    while isinstance(module, FSDP):
        module = module.module
    return module


def _descend_module(root_module, module_path):
    module = _unwrap_fsdp(root_module)
    if not module_path:
        return module

    for name in module_path.split("."):
        module = _unwrap_fsdp(module)
        if isinstance(module, (nn.ModuleList, nn.Sequential)) and name.isdigit():
            module = module[int(name)]
        elif isinstance(module, nn.ModuleDict) and name in module:
            module = module[name]
        elif hasattr(module, name):
            module = getattr(module, name)
        elif hasattr(module, "module"):
            module = module.module
            if hasattr(module, name):
                module = getattr(module, name)
            else:
                return None
        else:
            return None
    return _unwrap_fsdp(module)


def _expected_param_shape(model, state_key):
    if "." not in state_key:
        return None

    module_path, param_name = state_key.rsplit(".", 1)
    module = _descend_module(model, module_path)
    if module is None:
        return None

    param = getattr(module, param_name, None)
    if torch.is_tensor(param) and param.ndim > 1:
        return tuple(param.shape)

    if param_name == "weight":
        if isinstance(module, nn.Linear):
            return (module.out_features, module.in_features)
        if isinstance(module, nn.Embedding):
            return (module.num_embeddings, module.embedding_dim)
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            return tuple(module.weight.shape)
        if isinstance(module, nn.LayerNorm):
            return tuple(module.normalized_shape)
    elif param_name == "bias":
        if isinstance(module, nn.Linear):
            return (module.out_features,)
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            return (module.out_channels,)
        if isinstance(module, nn.LayerNorm):
            return tuple(module.normalized_shape)

    if torch.is_tensor(param):
        return tuple(param.shape)
    return None


def _reshape_state_dict_like_model(state_dict, model, logger, label):
    reshaped = []
    for key, tensor in list(state_dict.items()):
        if not torch.is_tensor(tensor):
            continue

        expected_shape = _expected_param_shape(model, key)
        if expected_shape is None or tuple(tensor.shape) == expected_shape:
            continue

        if tensor.numel() != _shape_numel(expected_shape):
            continue

        state_dict[key] = tensor.reshape(expected_shape).contiguous()
        reshaped.append((key, tuple(tensor.shape), expected_shape))

    if reshaped and logger is not None:
        preview = ", ".join(
            f"{key}: {old_shape}->{new_shape}"
            for key, old_shape, new_shape in reshaped[:8]
        )
        suffix = "" if len(reshaped) <= 8 else f", ... +{len(reshaped) - 8} more"
        logger.info(f"Reshaped {len(reshaped)} {label} checkpoint tensors: {preview}{suffix}")


def _copy_full_params_into_state_dict(state_dict, model, logger, label):
    copied = []
    source_model = _unwrap_fsdp(model)
    named_params = {}
    for name, param in source_model.named_parameters():
        named_params[name] = param
        named_params[name.replace("._fsdp_wrapped_module", "")] = param
    named_buffers = {}
    for name, buffer in source_model.named_buffers():
        named_buffers[name] = buffer
        named_buffers[name.replace("._fsdp_wrapped_module", "")] = buffer

    for key, tensor in list(state_dict.items()):
        if not torch.is_tensor(tensor):
            continue

        expected_shape = _expected_param_shape(model, key)
        if expected_shape is None or tuple(tensor.shape) == expected_shape:
            continue

        source_tensor = named_params.get(key)
        if source_tensor is None:
            source_tensor = named_buffers.get(key)
        if source_tensor is None or tuple(source_tensor.shape) != expected_shape:
            continue

        state_dict[key] = source_tensor.detach().cpu().clone().contiguous()
        copied.append((key, tuple(tensor.shape), expected_shape))

    if copied and logger is not None:
        preview = ", ".join(
            f"{key}: {old_shape}->{new_shape}"
            for key, old_shape, new_shape in copied[:8]
        )
        suffix = "" if len(copied) <= 8 else f", ... +{len(copied) - 8} more"
        logger.info(f"Copied {len(copied)} full {label} tensors before saving: {preview}{suffix}")


def _state_dict_shape_mismatches(state_dict, model):
    mismatches = []
    for key, tensor in state_dict.items():
        if not torch.is_tensor(tensor):
            continue

        expected_shape = _expected_param_shape(model, key)
        if expected_shape is None or tuple(tensor.shape) == expected_shape:
            continue

        mismatches.append((key, tuple(tensor.shape), expected_shape))
    return mismatches


def _replace_mismatched_tensors_from_reference(
    state_dict,
    reference_state_dict,
    model,
    logger,
    label,
    reference_label,
):
    replaced = []
    for key, old_shape, expected_shape in _state_dict_shape_mismatches(state_dict, model):
        reference_tensor = reference_state_dict.get(key)
        if reference_tensor is None or tuple(reference_tensor.shape) != expected_shape:
            continue

        state_dict[key] = reference_tensor.contiguous()
        replaced.append((key, old_shape, expected_shape))

    if replaced and logger is not None:
        preview = ", ".join(
            f"{key}: {old_shape}->{new_shape}"
            for key, old_shape, new_shape in replaced[:8]
        )
        suffix = "" if len(replaced) <= 8 else f", ... +{len(replaced) - 8} more"
        logger.info(
            f"Replaced {len(replaced)} incompatible {label} tensors from "
            f"{reference_label}: {preview}{suffix}"
        )


def _assert_state_dict_shapes_like_model(state_dict, model, label):
    mismatches = _state_dict_shape_mismatches(state_dict, model)[:8]
    if mismatches:
        details = ", ".join(
            f"{key}: saved {saved_shape}, expected {expected_shape}"
            for key, saved_shape, expected_shape in mismatches
        )
        raise RuntimeError(
            f"Refusing to save {label} checkpoint with mismatched tensor shapes: {details}"
        )


def _shared_tensor_alias_key(tensor):
    """Return an exact-storage key for aliases rejected by safetensors.

    Only tensors with the same storage, offset, shape, stride and dtype are
    grouped.  Partial/shared views are intentionally left alone so this helper
    cannot silently change the meaning of a checkpoint.
    """
    if (
        not torch.is_tensor(tensor)
        or tensor.layout != torch.strided
        or tensor.numel() == 0
        or tensor.device.type == "meta"
    ):
        return None
    storage = tensor.untyped_storage()
    return (
        tensor.device.type,
        tensor.device.index,
        storage.data_ptr(),
        tensor.storage_offset(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
    )


def _shared_alias_preference(state_key):
    """Prefer the embedding spelling used by official tied-weight checkpoints."""
    if state_key.endswith("model.embed_tokens.weight"):
        return (0, state_key)
    if state_key.endswith("lm_head.weight"):
        return (2, state_key)
    return (1, state_key)


def _state_parameter(model, state_key):
    if "." not in state_key:
        return None
    module_path, parameter_name = state_key.rsplit(".", 1)
    module = _descend_module(model, module_path)
    if module is None:
        return None
    parameter = getattr(module, parameter_name, None)
    return parameter if isinstance(parameter, nn.Parameter) else None


def _parameters_are_tied(left, right):
    if left is None or right is None:
        return False
    if left is right:
        return True
    left_key = _shared_tensor_alias_key(left)
    right_key = _shared_tensor_alias_key(right)
    return left_key is not None and left_key == right_key


def _remove_shared_tensor_aliases(state_dict, model, logger, label):
    """Drop exact Qwen embedding aliases before ``safetensors.save_file``.

    Models with tied embeddings share ``lm_head.weight`` and ``model.embed_tokens.weight``.  Saving
    both names through ``save_file`` raises an error, while storing only the
    canonical embedding is lossless and matches the official checkpoint.
    """
    removed = []
    # A FULL_STATE_DICT implementation may clone the two state tensors onto
    # independent CPU storages even though the live model parameters are tied.
    # Consult the live model first so the checkpoint remains canonical and
    # compact in both cases.
    for output_key in list(state_dict):
        if not output_key.endswith("lm_head.weight"):
            continue
        prefix = output_key[: -len("lm_head.weight")]
        embedding_key = f"{prefix}model.embed_tokens.weight"
        if embedding_key not in state_dict:
            continue
        if _parameters_are_tied(
            _state_parameter(model, output_key),
            _state_parameter(model, embedding_key),
        ):
            del state_dict[output_key]
            removed.append((output_key, embedding_key))

    aliases = {}
    for key, tensor in state_dict.items():
        alias_key = _shared_tensor_alias_key(tensor)
        if alias_key is not None:
            aliases.setdefault(alias_key, []).append(key)

    for keys in aliases.values():
        if len(keys) < 2:
            continue
        # Keep the legacy checkpoint schema strict: only omit the Qwen-style
        # output-head alias whose canonical input embedding is also present.
        if not (
            any(key.endswith("model.embed_tokens.weight") for key in keys)
            and any(key.endswith("lm_head.weight") for key in keys)
        ):
            continue
        keep = min(keys, key=_shared_alias_preference)
        for key in keys:
            if key != keep:
                del state_dict[key]
                removed.append((key, keep))

    if removed and logger is not None:
        preview = ", ".join(f"{old}->{keep}" for old, keep in removed[:8])
        suffix = "" if len(removed) <= 8 else f", ... +{len(removed) - 8} more"
        logger.info(
            f"Removed {len(removed)} shared {label} tensor aliases before "
            f"safetensors save: {preview}{suffix}"
        )
    return removed


def _prepare_state_dict_for_safetensors(state_dict, model, logger, label):
    _reshape_state_dict_like_model(state_dict, model, logger, label)
    _copy_full_params_into_state_dict(state_dict, model, logger, label)
    _assert_state_dict_shapes_like_model(state_dict, model, label)
    _remove_shared_tensor_aliases(state_dict, model, logger, label)
    # FSDP CPU offload covers full parameters, but persistent buffers can
    # remain on CUDA (for example action_pos_embed.pos_embed). Normalize all
    # surviving entries for the streaming writer without cloning CPU weights.
    for key, tensor in state_dict.items():
        state_dict[key] = tensor.detach().to(device="cpu").contiguous()
    return state_dict


class FSDPConfig:
    def __init__(
        self,
        sharding_strategy,
        backward_prefetch,
        cpu_offload,
        num_replicate,
        num_shard=8,
        transformer_layer_cls=(),
        activation_checkpoint_layer_cls=(),
    ):
        self.sharding_strategy = sharding_strategy
        self.backward_prefetch = backward_prefetch
        self.cpu_offload = cpu_offload
        self.num_replicate = num_replicate
        self.num_shard = num_shard
        self.transformer_layer_cls = tuple(transformer_layer_cls)
        self.activation_checkpoint_layer_cls = tuple(activation_checkpoint_layer_cls)


def fsdp_wrapper(original_model, fsdp_config, ignored_modules=[], use_orig_params=False):
    if fsdp_config.sharding_strategy == 'HYBRID_SHARD':
        device_mesh = init_device_mesh(
            "cuda",
            mesh_shape=(fsdp_config.num_replicate, fsdp_config.num_shard),
            mesh_dim_names=("replicate", "shard")
        )
    else:
        device_mesh = None
    transformer_layer_cls = {
        Qwen2DecoderLayer,
        Qwen2MoEDecoderLayer,
        Qwen2MoTDecoderLayer,
        SiglipEncoderLayer,
        SiglipVisionTransformer,
        MLPconnector,
        TimestepEmbedder,
        PositionEmbedding,
    }
    transformer_layer_cls.update(fsdp_config.transformer_layer_cls)

    wrap_mode = os.environ.get("UAM_FSDP_WRAP", "layer")
    if wrap_mode not in ("layer", "root"):
        raise ValueError("UAM_FSDP_WRAP must be layer or root")

    return FSDP(
        original_model,
        auto_wrap_policy=None if wrap_mode == "root" else functools.partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls=transformer_layer_cls,
        ),
        ignored_modules=ignored_modules,
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=getattr(original_model, 'fsdp_buffer_dtype', torch.bfloat16),
            # Preserve reader-provided FP32 action targets/noise times. The
            # trainer autocasts projections, while the flow objective stays FP32.
            cast_root_forward_inputs=False,
        ),
        device_id=dist.get_rank() % torch.cuda.device_count(),
        sharding_strategy=ShardingStrategy[fsdp_config.sharding_strategy],
        backward_prefetch=BackwardPrefetch[fsdp_config.backward_prefetch],
        limit_all_gathers=os.environ.get("UAM_FSDP_LIMIT_ALL_GATHERS", "1") != "0",
        cpu_offload=CPUOffload(offload_params=fsdp_config.cpu_offload),
        device_mesh=device_mesh,
        use_orig_params=use_orig_params,
    )


def _validate_complete_resume(incompatible):
    # Fixed sinusoidal positions are deliberately regenerated by this loader.
    missing = set(incompatible.missing_keys) - {"latent_pos_embed.pos_embed", "vit_pos_embed.pos_embed"}
    unexpected = set(incompatible.unexpected_keys)
    if missing or unexpected:
        raise ValueError(
            "Full resume requires the same model architecture and a complete checkpoint; "
            f"missing={sorted(missing)[:8]}, unexpected={sorted(unexpected)[:8]}. "
            "Use a new run and --resume_model_only True for an intentional architecture change."
        )


class FSDPCheckpoint:
    @staticmethod
    def validate_optimizer_layout(resume_from):
        path = os.path.join(resume_from, "fsdp_layout.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as stream:
                saved_wrap = json.load(stream)["wrap"]
        else:
            saved_wrap = "layer"  # Historical local optimizer shards.
        current_wrap = os.environ.get("UAM_FSDP_WRAP", "layer")
        if saved_wrap != current_wrap:
            raise ValueError(
                f"Optimizer checkpoint uses FSDP wrap={saved_wrap}, but this run uses {current_wrap}. "
                f"Set UAM_FSDP_WRAP={saved_wrap} to resume optimizer state, or use "
                "--resume_model_only True to start a new optimizer with the new layout."
            )

    @staticmethod
    def fsdp_save_ckpt(
        ckpt_dir,
        train_steps,
        model,
        ema_model,
        optimizer,
        scheduler,
        data_status,
        logger,
        fsdp_config,
        save_path=None,
    ):
        save_path = save_path or os.path.join(ckpt_dir, f"{train_steps:07d}")
        def initialize():
            os.makedirs(save_path, exist_ok=True)
            write_json(os.path.join(save_path, "fsdp_layout.json"),
                       {"wrap": os.environ.get("UAM_FSDP_WRAP", "layer")})
        rank_zero_call(initialize)
        logger.info(f"Saving checkpoint to {save_path}.")

        def save_weights(module, filename, label):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            with FSDP.state_dict_type(
                module,
                StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(rank0_only=True, offload_to_cpu=True),
            ):
                state = module.state_dict()
            try:
                # Retain the existing full-parameter shape/alias repair. Write
                # AFTER this context releases its additional full CPU weights.
                with FSDP.summon_full_params(
                    module, writeback=False, rank0_only=True,
                    offload_to_cpu=(dist.get_world_size() > 1),
                ):
                    def prepare():
                        _prepare_state_dict_for_safetensors(state, module, logger, label)
                    rank_zero_call(prepare)
                rank_zero_call(lambda: stream_safetensors(state, os.path.join(save_path, filename)))
            finally:
                # EMA must be released before gathering the main model.
                state.clear()
                del state

        if ema_model is not None:
            save_weights(ema_model, "ema.safetensors", "EMA")
        save_weights(model, "model.safetensors", "model")

        def save_optimizer():
            with FSDP.state_dict_type(model, StateDictType.LOCAL_STATE_DICT):
                if fsdp_config.sharding_strategy == "FULL_SHARD":
                    shard_index = dist.get_rank()
                    total_shards = dist.get_world_size()
                elif fsdp_config.sharding_strategy == "HYBRID_SHARD":
                    shard_index = dist.get_rank() % fsdp_config.num_shard
                    total_shards = fsdp_config.num_shard
                else:
                    raise NotImplementedError(fsdp_config.sharding_strategy)
                if fsdp_config.sharding_strategy == "FULL_SHARD" or dist.get_rank() < total_shards:
                    save_torch_state(optimizer.state_dict(), os.path.join(
                        save_path, f"optimizer.{shard_index:05d}-of-{total_shards:05d}.pt"))
        all_rank_call(save_optimizer)

        def save_metadata():
            if scheduler is not None:
                save_torch_state(scheduler.state_dict(), os.path.join(save_path, "scheduler.pt"))
            if data_status is not None:
                save_torch_state(data_status, os.path.join(save_path, "data_status.pt"))
        rank_zero_call(save_metadata)

    @staticmethod
    def try_load_ckpt(resume_from, logger, model, ema_model=None, resume_from_ema=False,
                      require_complete=False):
        if resume_from is not None and not os.path.exists(resume_from):
            raise FileNotFoundError(f"Explicit resume checkpoint does not exist: {resume_from}")
        if resume_from is not None and os.path.exists(resume_from):
            logger.info(f"Loading checkpoint from {resume_from}.")
            if resume_from_ema:
                model_state_dict_path = os.path.join(resume_from, f"ema.safetensors")
            else:
                model_state_dict_path = os.path.join(resume_from, f"model.safetensors")
            if os.path.isfile(model_state_dict_path):
                model_state_dict = load_file(model_state_dict_path, device="cpu")
            elif os.path.isfile(f"{model_state_dict_path}.index.json"):
                with open(f"{model_state_dict_path}.index.json", "r", encoding="utf-8") as fh:
                    weight_map = json.load(fh)["weight_map"]
                model_state_dict = {}
                for shard_name in dict.fromkeys(weight_map.values()):
                    model_state_dict.update(
                        load_file(os.path.join(resume_from, shard_name), device="cpu")
                    )
            else:
                raise FileNotFoundError(
                    f"Missing checkpoint weights: {model_state_dict_path} or {model_state_dict_path}.index.json"
                )
            # NOTE position embeds are fixed sinusoidal embeddings, so we can just pop it off,
            # which makes it easier to adapt to different resolutions.
            model_state_dict.pop('latent_pos_embed.pos_embed', None)
            model_state_dict.pop('vit_pos_embed.pos_embed', None)
            _reshape_state_dict_like_model(model_state_dict, model, logger, "model")
            if not resume_from_ema and _state_dict_shape_mismatches(model_state_dict, model):
                ema_state_dict_path = os.path.join(resume_from, f"ema.safetensors")
                if os.path.exists(ema_state_dict_path):
                    ema_reference_state_dict = load_file(ema_state_dict_path, device="cpu")
                    ema_reference_state_dict.pop('latent_pos_embed.pos_embed', None)
                    ema_reference_state_dict.pop('vit_pos_embed.pos_embed', None)
                    _reshape_state_dict_like_model(
                        ema_reference_state_dict, model, logger, "EMA reference"
                    )
                    _replace_mismatched_tensors_from_reference(
                        model_state_dict,
                        ema_reference_state_dict,
                        model,
                        logger,
                        "model",
                        "EMA checkpoint",
                    )
                    del ema_reference_state_dict
            from train.action_training import validate_action_checkpoint
            validate_action_checkpoint(model_state_dict)
            msg = model.load_state_dict(model_state_dict, strict=False)
            if require_complete:
                _validate_complete_resume(msg)
            logger.info(msg)
            del model_state_dict

            if ema_model is not None:
                ema_state_dict_path = os.path.join(resume_from, f"ema.safetensors")
                if not os.path.exists(ema_state_dict_path):
                    logger.info(f"replicaing ema model from {model_state_dict_path}.")
                    ema_state_dict_path = model_state_dict_path
                ema_state_dict = load_file(ema_state_dict_path, device="cpu")
                # NOTE position embeds are fixed sinusoidal embeddings, so we can just pop it off,
                # which makes it easier to adapt to different resolutions.
                ema_state_dict.pop('latent_pos_embed.pos_embed', None)
                ema_state_dict.pop('vit_pos_embed.pos_embed', None)
                _reshape_state_dict_like_model(ema_state_dict, ema_model, logger, "EMA")
                validate_action_checkpoint(ema_state_dict)
                msg = ema_model.load_state_dict(ema_state_dict, strict=False)
                if require_complete:
                    _validate_complete_resume(msg)
                logger.info(msg)
                del ema_state_dict
        else:
            logger.info(f"Training from scratch.")
        return model, ema_model

    @staticmethod
    def try_load_train_state(resume_from, optimizer, scheduler, fsdp_config):
        if resume_from is not None and os.path.exists(resume_from):
            FSDPCheckpoint.validate_optimizer_layout(resume_from)
            if fsdp_config.sharding_strategy == "FULL_SHARD":
                shard_index = dist.get_rank()
                total_shards = dist.get_world_size()
            elif fsdp_config.sharding_strategy == "HYBRID_SHARD":
                shard_index = dist.get_rank() % fsdp_config.num_shard
                total_shards = fsdp_config.num_shard
            else:
                raise NotImplementedError

            optimizer_state_dict_path = os.path.join(
                resume_from, f"optimizer.{shard_index:05d}-of-{total_shards:05d}.pt"
            )
            optimizer_state_dict = torch.load(optimizer_state_dict_path, map_location="cpu", weights_only=True)
            optimizer.load_state_dict(optimizer_state_dict)
            del optimizer_state_dict

            scheduler_state_dict_path = os.path.join(resume_from, "scheduler.pt")
            scheduler_state_dict = torch.load(scheduler_state_dict_path, weights_only=True, map_location="cpu")
            scheduler.load_state_dict(scheduler_state_dict)
            del scheduler_state_dict

            training_state_path = os.path.join(resume_from, "training_state.json")
            if os.path.exists(training_state_path):
                with open(training_state_path, "r", encoding="utf-8") as stream:
                    training_state = json.load(stream)
                train_steps = int(training_state["completed_steps"])
            else:
                # Backward compatibility: historical directory names stored
                # the zero-based index of the last completed iteration.
                train_steps = int(os.path.basename(os.path.normpath(resume_from))) + 1
            """
            data_status = [
                {
                    dataset_name: {
                        worker_id: [parquet_idx, row_group_id, row_idx],
                    },
                },
            ]
            """
            data_status_path = os.path.join(resume_from, "data_status.pt")
            if os.path.exists(data_status_path):
                data_status = torch.load(data_status_path, weights_only=True, map_location="cpu")
                local_rank = dist.get_rank()
                if local_rank < len(data_status):
                    data_status = data_status[local_rank]
                else:
                    data_status = None
            else:
                data_status = None
        else:
            train_steps = 0
            data_status = None
        return optimizer, scheduler, train_steps, data_status


def grad_checkpoint_check_fn(module, extra_layer_cls=()):
    module_options = (
        Qwen2DecoderLayer,
        SiglipEncoderLayer,
        MLPconnector,
        Qwen2MoEDecoderLayer,
        Qwen2MoTDecoderLayer,
    ) + tuple(extra_layer_cls)
    return isinstance(module, module_options)


def fsdp_ema_setup(ema_model, fsdp_config, ignored_modules=[], use_orig_params=False):
    for param in ema_model.parameters():
        param.requires_grad = False

    ema_model = fsdp_wrapper(
        ema_model,
        fsdp_config,
        ignored_modules=ignored_modules,
        use_orig_params=use_orig_params,
    )
    return ema_model


@torch.no_grad()
def fsdp_ema_update(ema_model, model, decay=0.9999):
    ema_handles = traversal_utils._get_fsdp_handles(ema_model)
    new_handles = traversal_utils._get_fsdp_handles(model)
    assert len(ema_handles) == len(new_handles)
    ema_params = []
    new_params = []

    for ema_handle, new_handle in zip(ema_handles, new_handles):
        if ema_handle.flat_param is not None and new_handle.flat_param.requires_grad:
            ema_params.append(ema_handle.flat_param.data)
            new_params.append(new_handle.flat_param.data.to(dtype=ema_handle.flat_param.dtype))

    torch._foreach_mul_(ema_params, decay)
    torch._foreach_add_(ema_params, new_params, alpha=1 - decay)


@torch.no_grad()
def fsdp_clip_grad_norm(model, max_norm):
    """FP32 sharded-FSDP clipping with the same distributed L2 norm, using foreach.

    Supports both root-wrapped and uniform layer-wrapped sharded FSDP models
    when every handle shares the same sharded process group and there are no
    ignored or CPU-offloaded parameters. Other layouts fall back to PyTorch's
    general implementation.
    """
    handles = getattr(model, '_all_handles', ())
    shard_pg = getattr(model, 'process_group', None)
    uniform_sharded = (
        len(handles) >= 1
        and shard_pg is not None
        and all(h.uses_sharded_strategy and h.process_group is shard_pg for h in handles)
        and not any(getattr(m, '_ignored_params', ()) for m in model.modules())
    )
    if (os.environ.get('UAM_FSDP_FOREACH_CLIP', '1') != '1'
            or not uniform_sharded
            or not getattr(model, '_is_root', False)
            or model.cpu_offload.offload_params):
        return model.clip_grad_norm_(max_norm)
    grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    if not grads or any(grad.dtype != torch.float32 or not grad.is_cuda or grad.is_sparse for grad in grads):
        return model.clip_grad_norm_(max_norm)
    local_norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads, 2)))
    total_squared = local_norm.square()
    dist.all_reduce(total_squared, group=shard_pg)
    total_norm = total_squared.sqrt()
    coefficient = (float(max_norm) / (total_norm + 1e-6)).clamp(max=1.0)
    torch._foreach_mul_(grads, coefficient)
    return total_norm
