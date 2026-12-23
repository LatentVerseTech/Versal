# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

import random
import json
import copy
import os
import numpy as np
import torch

from .data_utils import (
    get_flattened_position_ids_interpolate,
    get_flattened_position_ids_extrapolate,
    len2weight,
    patchify,
    prepare_attention_mask_per_sample,
)
from .dataset_info import DATASET_INFO, DATASET_REGISTRY
from .verse.sources import load_dataset_sources
from .action_sampling_contract import resume_statistics_for_group
from .transforms import ImageTransform
from .video_utils import FrameSampler
from modeling.bagelvla.vla_utils import ActionFlowSampler
from typing import Optional


class DataConfig:

    def __init__(
        self,
        grouped_datasets,
        text_cond_dropout_prob=0.1,
        vit_cond_dropout_prob=0.4,
        vae_cond_dropout_prob=0.1,
        vae_image_downsample=16,
        max_latent_size=32,
        vit_patch_size=14,
        max_num_patch_per_side=70,
        config_dir=None,
        resume_action_statistics=None,
    ):
        self.grouped_datasets = grouped_datasets
        self.text_cond_dropout_prob = text_cond_dropout_prob
        self.vit_cond_dropout_prob = vit_cond_dropout_prob
        self.vit_patch_size = vit_patch_size
        self.max_num_patch_per_side = max_num_patch_per_side
        self.vae_cond_dropout_prob = vae_cond_dropout_prob
        self.vae_image_downsample = vae_image_downsample
        self.max_latent_size = max_latent_size
        self.config_dir = config_dir
        self.resume_action_statistics = resume_action_statistics or {}


class PackedDataset(torch.utils.data.IterableDataset):

    def __init__(
        self,
        data_config,
        tokenizer,
        special_tokens,
        local_rank,
        world_size,
        num_workers,
        expected_num_tokens=32768,
        max_num_tokens_per_sample=16384,
        max_num_tokens=36864,
        prefer_buffer_before=16384,
        max_buffer_size=50,
        interpolate_pos=False,
        use_flex=False,
        data_status=None,
        # added for action
        action_flow_sampler: Optional[ActionFlowSampler] = None,
        dual_denoise_mode=None,
        use_proprio=False,
        sequence_builder=None,
    ):
        super().__init__()
        self.expected_num_tokens = expected_num_tokens
        self.max_num_tokens_per_sample = max_num_tokens_per_sample
        self.prefer_buffer_before = prefer_buffer_before
        self.max_num_tokens = max_num_tokens
        self.max_buffer_size = max_buffer_size
        self.tokenizer = tokenizer
        self.local_rank = local_rank
        self.world_size = world_size
        self.num_workers = num_workers
        self.use_flex = use_flex
        self.special_tokens = dict(special_tokens)
        self.sequence_builder = sequence_builder
        for k, v in special_tokens.items():
            setattr(self, k, v)

        self.data_config = data_config
        grouped_datasets, is_mandatory, grouped_weights = self.build_datasets(data_config.grouped_datasets, data_status)
        self.grouped_datasets = grouped_datasets
        self.is_mandatory = is_mandatory
        self.grouped_weights = grouped_weights
        self.interpolate_pos = interpolate_pos
        if self.interpolate_pos:
            self.get_flattened_position_ids = get_flattened_position_ids_interpolate
        else:
            self.get_flattened_position_ids = get_flattened_position_ids_extrapolate

        self.action_flow_sampler = action_flow_sampler
        self.dual_denoise_mode = dual_denoise_mode
        self.use_proprio = use_proprio

    def prepare_sample_sequence(self, sample):
        """Apply an optional backend serializer before sizing or packing."""

        sequence_builder = getattr(self, 'sequence_builder', None)
        if sequence_builder is None:
            return sample
        return sequence_builder(
            sample,
            tokenizer=self.tokenizer,
            special_token_ids=self.special_tokens,
        )

    def build_datasets(self, datasets_metainfo, data_status):
        datasets = []
        is_mandatory = []
        grouped_weights = []
        for grouped_dataset_name, raw_dataset_args in datasets_metainfo.items():
            # Dataset constructors historically consume their config by popping
            # keys. Copy here so later setup and debugging still see the user's
            # original configuration.
            dataset_args = copy.deepcopy(raw_dataset_args)
            is_mandatory.append(dataset_args.pop('is_mandatory', False))
            grouped_weights.append(dataset_args.pop('weight', 0.0))

            dataset_type = dataset_args.pop('dataset_type', grouped_dataset_name)
            if 'resume_action_statistics' in dataset_args:
                raise ValueError('Resume action statistics come from the checkpoint, not YAML')
            if dataset_type == 'verse_dataset' and dataset_args.get('predict_action'):
                dataset_args['resume_action_statistics'] = resume_statistics_for_group(
                    getattr(self.data_config, 'resume_action_statistics', {}), grouped_dataset_name
                )
            if dataset_type == 'verse_dataset' and 'vit_attention_mode' in dataset_args:
                raise ValueError(
                    f"Verse dataset group {grouped_dataset_name!r} must configure "
                    "ViT masks only in sequence[*].attention_mode; the group-level "
                    "vit_attention_mode field is redundant"
                )

            # This dataset-level default is only for generic VQA/action image
            # builders that do not expose an ordered Verse sequence. Pop it
            # before construction to avoid widening every constructor.
            vit_attention_mode = dataset_args.pop('vit_attention_mode', 'full')
            if vit_attention_mode not in {'causal', 'full'}:
                raise ValueError(
                    f"Dataset group {grouped_dataset_name!r} has unsupported "
                    f"vit_attention_mode={vit_attention_mode!r}; choose causal or full"
                )

            if dataset_type == 'verse_dataset':
                if 'dual_denoise_mode' in dataset_args:
                    raise ValueError(
                        f"Verse dataset group {grouped_dataset_name!r} must not set "
                        "dual_denoise_mode; declare every condition/loss position "
                        "directly in sequence instead."
                    )
                if self.local_rank == 0:
                    print(
                        f"Verse dataset {grouped_dataset_name}: sequence is the "
                        "single source of conditioning, loss and attention layout; "
                        "dual_denoise_mode is not passed to VerseIterableDataset."
                    )

            if 'frame_sampler_args' in dataset_args.keys():
                frame_sampler = FrameSampler(**dataset_args.pop('frame_sampler_args'))  # None, use default
                dataset_args['frame_sampler'] = frame_sampler
            if 'image_transform_args' in dataset_args.keys():
                transform = ImageTransform(**dataset_args.pop('image_transform_args'))
                dataset_args['transform'] = transform
            if 'vit_image_transform_args' in dataset_args.keys():
                vit_transform = ImageTransform(**dataset_args.pop('vit_image_transform_args'))
                dataset_args['vit_transform'] = vit_transform

            dataset_list_file = dataset_args.pop('dataset_list_file', None)
            if dataset_list_file is not None:
                source_configs, resolved_list_file = load_dataset_sources(
                    dataset_list_file,
                    config_dir=self.data_config.config_dir,
                )
                dataset_args['source_configs'] = source_configs
                dataset_args['data_dir_list'] = [source['data_dir'] for source in source_configs]
                dataset_args['dataset_weights'] = [source['weight'] for source in source_configs]
                if 'num_used_data' not in dataset_args:
                    dataset_args['num_used_data'] = [source.get('num_used_data') for source in source_configs]
                if self.local_rank == 0:
                    for source in source_configs:
                        print(f"Preparing Dataset {grouped_dataset_name}/"
                              f"{source['name']} weight={source['weight']}")
                    print(f"Loaded dataset list: {resolved_list_file}")
            else:
                if 'dataset_names' not in dataset_args:
                    raise ValueError(f"Dataset group {grouped_dataset_name!r} needs either "
                                     "dataset_names or dataset_list_file")
                dataset_names = dataset_args.pop('dataset_names')
                dataset_args['data_dir_list'] = []
                for item in dataset_names:
                    if self.local_rank == 0:
                        print(f'Preparing Dataset {grouped_dataset_name}/{item}')
                    meta_info = DATASET_INFO[dataset_type][item]
                    dataset_args['data_dir_list'].append(meta_info['data_dir'])

                    if "parquet_info_path" in meta_info.keys():
                        if 'parquet_info' not in dataset_args.keys():
                            dataset_args['parquet_info'] = {}
                        with open(meta_info['parquet_info_path'], 'r') as f:
                            parquet_info = json.load(f)
                        dataset_args['parquet_info'].update(parquet_info)

                    if 'json_dir' in meta_info.keys():
                        # parquet/tar with json
                        if 'json_dir_list' not in dataset_args.keys():
                            dataset_args['json_dir_list'] = [meta_info['json_dir']]
                        else:
                            dataset_args['json_dir_list'].append(meta_info['json_dir'])

                    if 'jsonl_path' in meta_info.keys():
                        # jsonl with jpeg
                        if 'jsonl_path_list' not in dataset_args.keys():
                            dataset_args['jsonl_path_list'] = [meta_info['jsonl_path']]
                        else:
                            dataset_args['jsonl_path_list'].append(meta_info['jsonl_path'])

                    if 'json_path' in meta_info.keys():
                        # json/jsonl with jpeg
                        if 'json_path_list' not in dataset_args.keys():
                            dataset_args['json_path_list'] = [meta_info['json_path']]
                        else:
                            dataset_args['json_path_list'].append(meta_info['json_path'])

                    if 'image_prefix_dir' in meta_info.keys():
                        dataset_args['image_prefix_dir'] = meta_info['image_prefix_dir']

            resume_data_status = dataset_args.pop('resume_data_status', True)
            if data_status is not None and grouped_dataset_name in data_status.keys() and resume_data_status:
                data_status_per_group = data_status[grouped_dataset_name]
            else:
                data_status_per_group = None
            dataset = DATASET_REGISTRY[dataset_type](
                dataset_name=grouped_dataset_name,
                tokenizer=self.tokenizer,
                local_rank=self.local_rank,
                world_size=self.world_size,
                num_workers=self.num_workers,
                data_status=data_status_per_group,
                **dataset_args)
            dataset.vit_attention_mode = vit_attention_mode
            datasets.append(dataset)

        return datasets, is_mandatory, grouped_weights

    def set_epoch(self, seed):
        for dataset in self.grouped_datasets:
            dataset.set_epoch(seed)

    def set_sequence_status(self):
        sequence_status = dict(
            curr=0,
            sample_lens=list(),
            packed_position_ids=list(),
            nested_attention_masks=list(),
            split_lens=list(),
            attn_modes=list(),
            packed_text_ids=list(),
            packed_text_indexes=list(),
            packed_label_ids=list(),
            ce_loss_indexes=list(),
            ce_loss_weights=list(),
            vae_image_tensors=list(),
            vae_image_encode_mask=list(),
            packed_latent_position_ids=list(),
            vae_latent_shapes=list(),
            packed_vae_token_indexes=list(),
            packed_timesteps=list(),
            mse_loss_indexes=list(),
            packed_vit_tokens=list(),
            vit_token_seqlens=list(),
            packed_vit_position_ids=list(),
            packed_vit_token_indexes=list(),
            action_latent=list(),
            action_loss_dim_mask=list(),
            packed_action_indexes=list(),
            packed_action_position_ids=list(),
            packed_action_timesteps=list(),
            action_loss_indexes=list(),
            intrinsic_latent=list(),
            packed_intrinsic_indexes=list(),
            wrist_extrinsic_latent=list(),
            packed_wrist_extrinsic_indexes=list(),
            packed_wrist_extrinsic_sides=list(),
            wrist_intrinsic_latent=list(),
            packed_wrist_intrinsic_indexes=list(),
            packed_wrist_intrinsic_sides=list(),
            proprio_latent=list(),
            packed_proprio_indexes=list(),
            noised_image_tensors=list(),
        )
        return sequence_status

    def to_tensor(self, sequence_status):
        data = dict(
            sequence_length=sum(sequence_status['sample_lens']),
            sample_lens=sequence_status['sample_lens'],
            packed_text_ids=torch.tensor(sequence_status['packed_text_ids']),
            packed_text_indexes=torch.tensor(sequence_status['packed_text_indexes']),
            packed_position_ids=torch.tensor(sequence_status['packed_position_ids']),
        )
        if not self.use_flex:
            data['nested_attention_masks'] = sequence_status['nested_attention_masks']
        else:
            sequence_len = data['sequence_length']
            pad_len = self.max_num_tokens - sequence_len
            if pad_len < 0:
                raise ValueError(f"packed sequence length {sequence_len} exceeds max_num_tokens "
                                 f"{self.max_num_tokens}")
            data['split_lens'] = list(sequence_status['split_lens'])
            data['attn_modes'] = list(sequence_status['attn_modes'])
            data['sample_lens'] = list(data['sample_lens'])
            if pad_len:
                # FlexAttention uses a fixed Q/K length to avoid recompilation,
                # but padding must not attend to anything or be attended by real
                # tokens. It is therefore a fully masked synthetic document.
                data['split_lens'].append(pad_len)
                data['attn_modes'].append('padding')
                data['sample_lens'].append(pad_len)

        # if the model has a convnet vae (e.g., as visual tokenizer)
        if len(sequence_status['vae_image_tensors']) > 0:
            image_tensors = sequence_status.pop('vae_image_tensors')
            image_shapes = [tuple(item.shape[-2:]) for item in image_tensors]
            encode_mask = sequence_status['vae_image_encode_mask']
            if len(encode_mask) != len(image_tensors):
                raise ValueError(
                    "VAE image encode mask must align one-to-one with VAE images: "
                    f"{len(encode_mask)} masks for {len(image_tensors)} images"
                )
            image_sizes = [item.shape for item in image_tensors]
            max_image_size = [max(item) for item in list(zip(*image_sizes))]
            padded_images = torch.zeros(size=(len(image_tensors), *max_image_size))
            for i, image_tensor in enumerate(image_tensors):
                padded_images[i, :, :image_tensor.shape[1], :image_tensor.shape[2]] = image_tensor

            data['padded_images'] = padded_images
            data['vae_image_shapes'] = image_shapes
            data['vae_image_encode_mask'] = list(encode_mask)
            data['patchified_vae_latent_shapes'] = sequence_status['vae_latent_shapes']
            data['packed_latent_position_ids'] = torch.cat(sequence_status['packed_latent_position_ids'], dim=0)
            data['packed_vae_token_indexes'] = torch.tensor(sequence_status['packed_vae_token_indexes'])

        # if the model has a vit (e.g., as visual tokenizer)
        if len(sequence_status['packed_vit_tokens']) > 0:
            data['packed_vit_tokens'] = torch.cat(sequence_status['packed_vit_tokens'], dim=0)
            data['packed_vit_position_ids'] = torch.cat(sequence_status['packed_vit_position_ids'], dim=0)
            data['packed_vit_token_indexes'] = torch.tensor(sequence_status['packed_vit_token_indexes'])
            data['vit_token_seqlens'] = torch.tensor(sequence_status['vit_token_seqlens'])

        # if the model is required to perform visual generation
        if len(sequence_status['packed_timesteps']) > 0:
            data['packed_timesteps'] = torch.tensor(sequence_status['packed_timesteps'])
            data['mse_loss_indexes'] = torch.tensor(sequence_status['mse_loss_indexes'])

        # if the model is required to perform text generation
        if len(sequence_status['packed_label_ids']) > 0:
            data['packed_label_ids'] = torch.tensor(sequence_status['packed_label_ids'])
            data['ce_loss_indexes'] = torch.tensor(sequence_status['ce_loss_indexes'])
            data['ce_loss_weights'] = torch.tensor(sequence_status['ce_loss_weights'])

        if len(sequence_status['action_latent']) > 0:
            data['action_latent'] = torch.cat(sequence_status['action_latent'], dim=0)
            data['packed_action_indexes'] = torch.tensor(sequence_status['packed_action_indexes'])
            data['packed_action_position_ids'] = torch.cat(sequence_status['packed_action_position_ids'], dim=0)
            data['packed_action_timesteps'] = torch.tensor(sequence_status['packed_action_timesteps'])
            data['action_loss_indexes'] = torch.tensor(sequence_status['action_loss_indexes'])
            if len(sequence_status['action_loss_dim_mask']) > 0:
                data['action_loss_dim_mask'] = torch.cat(sequence_status['action_loss_dim_mask'], dim=0)

        if len(sequence_status['intrinsic_latent']) > 0:
            data['intrinsic_latent'] = torch.cat(sequence_status['intrinsic_latent'], dim=0)
            data['packed_intrinsic_indexes'] = torch.tensor(sequence_status['packed_intrinsic_indexes'])

        if len(sequence_status['wrist_extrinsic_latent']) > 0:
            data['wrist_extrinsic_latent'] = torch.cat(sequence_status['wrist_extrinsic_latent'], dim=0)
            data['packed_wrist_extrinsic_indexes'] = torch.tensor(sequence_status['packed_wrist_extrinsic_indexes'], dtype=torch.long)
            data['packed_wrist_extrinsic_sides'] = torch.tensor(sequence_status['packed_wrist_extrinsic_sides'], dtype=torch.long)

        if len(sequence_status['wrist_intrinsic_latent']) > 0:
            data['wrist_intrinsic_latent'] = torch.cat(sequence_status['wrist_intrinsic_latent'], dim=0)
            data['packed_wrist_intrinsic_indexes'] = torch.tensor(sequence_status['packed_wrist_intrinsic_indexes'], dtype=torch.long)
            data['packed_wrist_intrinsic_sides'] = torch.tensor(sequence_status['packed_wrist_intrinsic_sides'], dtype=torch.long)

        if len(sequence_status['proprio_latent']) > 0:
            data['proprio_latent'] = torch.cat(sequence_status['proprio_latent'], dim=0)
            data['packed_proprio_indexes'] = torch.tensor(sequence_status['packed_proprio_indexes'])

        if len(sequence_status['noised_image_tensors']) > 0:
            noised_image_tensors = sequence_status.pop('noised_image_tensors')
            image_sizes = [item.shape for item in noised_image_tensors]
            max_image_size = [max(item) for item in list(zip(*image_sizes))]
            padded_images_noised = torch.zeros(size=(len(noised_image_tensors), *max_image_size))
            for i, image_tensor in enumerate(noised_image_tensors):
                padded_images_noised[i] = image_tensor
            data['noised_image_tensors'] = padded_images_noised

        # Debug printing for rank 0
        # if self.local_rank == 0:
        #     self.print_debug_info(data, sequence_status)

        return data

    def print_debug_info(self, data, sequence_status=None):
        """Print and save a compact, readable packed-sequence debug report.

        The report is designed for mixed robot/VQA batches:
          - VLA / pi0 / vpp3: VIT/VAE/action/proprio segments and action loss.
          - wm_only: VIT/VAE segments and MSE loss, no action requirement.
          - VQA: VIT image + text CE loss, no VAE/action requirement.

        Set PACKED_DEBUG_DIR to control where the txt/json/mask files are saved.
        """

        def to_list(value):
            if value is None:
                return []
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().tolist()
            if isinstance(value, np.ndarray):
                return value.tolist()
            return list(value) if isinstance(value, (list, tuple)) else [value]

        def shape_of(value):
            if value is None:
                return None
            if isinstance(value, torch.Tensor):
                return list(value.shape)
            if hasattr(value, "shape"):
                return list(value.shape)
            return None

        def decode_ids(token_ids, max_chars=160):
            if not token_ids:
                return ""
            try:
                text = self.tokenizer.decode(token_ids)
            except Exception:
                pieces = []
                for token_id in token_ids:
                    try:
                        pieces.append(self.tokenizer.decode([token_id]))
                    except Exception:
                        pieces.append("<ERR>")
                text = "".join(pieces)
            text = text.replace("\n", "\\n")
            if len(text) > max_chars:
                text = text[:max_chars] + "..."
            return text

        def fmt_timestep(value):
            try:
                value = float(value)
            except Exception:
                return str(value)
            if value == float("-inf"):
                return "-inf(clean)"
            if value == float("inf"):
                return "inf(noise)"
            return f"{value:.4f}"

        def pct(n, total):
            return 0.0 if total == 0 else n * 100.0 / total

        def index_ranges(indexes):
            indexes = sorted(set(int(x) for x in indexes))
            if not indexes:
                return []
            ranges = []
            start = prev = indexes[0]
            for idx in indexes[1:]:
                if idx == prev + 1:
                    prev = idx
                    continue
                ranges.append([start, prev])
                start = prev = idx
            ranges.append([start, prev])
            return ranges

        def summarize_values(values, max_items=8):
            values = to_list(values)
            if not values:
                return "-"
            values = [str(item) for item in values]
            if len(values) <= max_items:
                return ",".join(values)
            half = max_items // 2
            return f"{','.join(values[:half])},...,{','.join(values[-half:])}"

        def flat_position_ids(position_ids):
            if isinstance(position_ids, torch.Tensor):
                position_ids = position_ids.detach().cpu().tolist()
            if isinstance(position_ids, np.ndarray):
                position_ids = position_ids.tolist()
            if not position_ids:
                return []
            if isinstance(position_ids[0], (list, tuple)):
                return [tuple(item) for item in position_ids]
            return list(position_ids)

        def env_flag(name, default):
            value = os.environ.get(name)
            if value is None:
                return default
            return value.lower() not in {"0", "false", "no", "off"}

        max_segments = int(os.environ.get("PACKED_DEBUG_MAX_SEGMENTS", "200"))
        max_pos_items = int(os.environ.get("PACKED_DEBUG_MAX_POS_ITEMS", "8"))
        save_raw_pos = env_flag("PACKED_DEBUG_SAVE_RAW_POS", False)
        save_mask = env_flag("PACKED_DEBUG_SAVE_MASK", True)

        sequence_length = int(data["sequence_length"])
        sample_lens = [int(x) for x in to_list(data.get("sample_lens", []))]
        sample_ranges = []
        cursor = 0
        for sample_idx, sample_len in enumerate(sample_lens):
            if sample_len <= 0 or cursor >= sequence_length:
                continue
            effective_len = min(sample_len, sequence_length - cursor)
            sample_ranges.append((sample_idx, cursor, cursor + effective_len - 1))
            cursor += effective_len
        padded_tail_len = max(0, sum(sample_lens) - sequence_length)

        batch_data_indexes = data.get("batch_data_indexes", []) or []
        packed_text_ids = [int(x) for x in to_list(data.get("packed_text_ids", []))]
        packed_text_indexes = [int(x) for x in to_list(data.get("packed_text_indexes", []))]
        vit_token_indexes = [int(x) for x in to_list(data.get("packed_vit_token_indexes", []))]
        vae_token_indexes = [int(x) for x in to_list(data.get("packed_vae_token_indexes", []))]
        action_token_indexes = [int(x) for x in to_list(data.get("packed_action_indexes", []))]
        intrinsic_token_indexes = [int(x) for x in to_list(data.get("packed_intrinsic_indexes", []))]
        proprio_token_indexes = [int(x) for x in to_list(data.get("packed_proprio_indexes", []))]
        ce_loss_indexes = [int(x) for x in to_list(data.get("ce_loss_indexes", []))]
        mse_loss_indexes = [int(x) for x in to_list(data.get("mse_loss_indexes", []))]
        action_loss_indexes = [int(x) for x in to_list(data.get("action_loss_indexes", []))]
        packed_position_ids = flat_position_ids(data.get("packed_position_ids", []))
        packed_latent_position_ids = flat_position_ids(data.get("packed_latent_position_ids", []))
        packed_vit_position_ids = flat_position_ids(data.get("packed_vit_position_ids", []))
        packed_action_position_ids = flat_position_ids(data.get("packed_action_position_ids", []))
        packed_timesteps = to_list(data.get("packed_timesteps", []))
        packed_action_timesteps = to_list(data.get("packed_action_timesteps", []))
        packed_label_ids = [int(x) for x in to_list(data.get("packed_label_ids", []))]
        ce_loss_weights = to_list(data.get("ce_loss_weights", []))
        vit_token_seqlens = [int(x) for x in to_list(data.get("vit_token_seqlens", []))]
        vae_latent_shapes = data.get("patchified_vae_latent_shapes", [])
        vae_image_shapes = data.get("vae_image_shapes", [])
        vae_image_encode_mask = data.get("vae_image_encode_mask", [])

        text_pos_to_idx = {pos: i for i, pos in enumerate(packed_text_indexes)}
        vit_pos_to_idx = {pos: i for i, pos in enumerate(vit_token_indexes)}
        vit_pos_set = set(vit_token_indexes)
        vae_pos_to_idx = {pos: i for i, pos in enumerate(vae_token_indexes)}
        action_pos_to_idx = {pos: i for i, pos in enumerate(action_token_indexes)}
        intrinsic_pos_set = set(intrinsic_token_indexes)
        proprio_pos_set = set(proprio_token_indexes)
        ce_pos_to_label = {
            pos: packed_label_ids[i] for i, pos in enumerate(ce_loss_indexes) if i < len(packed_label_ids)
        }
        ce_pos_to_weight = {pos: ce_loss_weights[i] for i, pos in enumerate(ce_loss_indexes) if i < len(ce_loss_weights)}
        ce_pos_set = set(ce_loss_indexes)
        mse_pos_set = set(mse_loss_indexes)
        action_loss_pos_set = set(action_loss_indexes)

        def sample_for_pos(pos):
            for sample_idx, start, end in sample_ranges:
                if start <= pos <= end:
                    return sample_idx
            return None

        def token_info(pos):
            if pos in text_pos_to_idx:
                text_idx = text_pos_to_idx[pos]
                token_id = packed_text_ids[text_idx]
                return "TEXT", text_idx, token_id
            if pos in vit_pos_set:
                return "VIT", vit_pos_to_idx[pos], None
            if pos in vae_pos_to_idx:
                return "VAE", vae_pos_to_idx[pos], None
            if pos in action_pos_to_idx:
                return "ACTION", action_pos_to_idx[pos], None
            if pos in intrinsic_pos_set:
                return "INTRINSIC", None, None
            if pos in proprio_pos_set:
                return "PROPRIO", None, None
            return "UNKNOWN", None, None

        def segment_position_summary(start, end, token_type):
            seq_pos_ids = packed_position_ids[start:end + 1] if packed_position_ids else []
            type_pos_ids = []
            type_pos_key = "-"
            for pos in range(start, end + 1):
                if token_type == "VAE" and pos in vae_pos_to_idx:
                    type_pos_key = "latent"
                    idx = vae_pos_to_idx[pos]
                    if idx < len(packed_latent_position_ids):
                        type_pos_ids.append(packed_latent_position_ids[idx])
                elif token_type == "VIT" and pos in vit_pos_to_idx:
                    type_pos_key = "vit"
                    idx = vit_pos_to_idx[pos]
                    if idx < len(packed_vit_position_ids):
                        type_pos_ids.append(packed_vit_position_ids[idx])
                elif token_type == "ACTION" and pos in action_pos_to_idx:
                    type_pos_key = "action"
                    idx = action_pos_to_idx[pos]
                    if idx < len(packed_action_position_ids):
                        type_pos_ids.append(packed_action_position_ids[idx])

            return {
                "seq_pos": summarize_values(seq_pos_ids, max_items=max_pos_items),
                "type_pos_key": type_pos_key,
                "type_pos": summarize_values(type_pos_ids, max_items=max_pos_items),
                "seq_pos_raw": seq_pos_ids,
                "type_pos_raw": type_pos_ids,
            }

        def loss_info(pos):
            losses = []
            if pos in ce_pos_set:
                losses.append("CE")
            if pos in mse_pos_set:
                losses.append("MSE")
            if pos in action_loss_pos_set:
                losses.append("ACT_MSE")
            return "+".join(losses) if losses else "-"

        def note_for_pos(pos, token_type, token_extra):
            if token_type == "VAE" and token_extra is not None and token_extra < len(packed_timesteps):
                return f"t={fmt_timestep(packed_timesteps[token_extra])}"
            if token_type == "ACTION" and token_extra is not None and token_extra < len(packed_action_timesteps):
                return f"t={fmt_timestep(packed_action_timesteps[token_extra])}"
            return ""

        def segment_key(pos):
            token_type, token_extra, token_id = token_info(pos)
            loss_type = loss_info(pos)
            sample_idx = sample_for_pos(pos)
            if token_type == "TEXT":
                # Group text by sample/loss only so full prompts/answers are readable.
                return sample_idx, token_type, loss_type, ""
            return sample_idx, token_type, loss_type, note_for_pos(pos, token_type, token_extra)

        segments = []
        if sequence_length > 0:
            start = 0
            prev_key = segment_key(0)
            for pos in range(1, sequence_length):
                key = segment_key(pos)
                if key != prev_key:
                    segments.append((start, pos - 1, prev_key))
                    start = pos
                    prev_key = key
            segments.append((start, sequence_length - 1, prev_key))

        segment_rows = []
        for start, end, key in segments:
            sample_idx, token_type, loss_type, notes = key
            text_token_ids = []
            label_token_ids = []
            label_weights = []
            for pos in range(start, end + 1):
                if pos in text_pos_to_idx:
                    text_token_ids.append(packed_text_ids[text_pos_to_idx[pos]])
                if pos in ce_pos_to_label:
                    label_token_ids.append(ce_pos_to_label[pos])
                    if pos in ce_pos_to_weight:
                        label_weights.append(float(ce_pos_to_weight[pos]))

            position_summary = segment_position_summary(start, end, token_type)

            content = ""
            target = ""
            if token_type == "TEXT":
                content = decode_ids(text_token_ids)
                if label_token_ids:
                    target = decode_ids(label_token_ids)
            elif token_type == "VIT":
                content = "image patches for visual understanding"
            elif token_type == "VAE":
                content = "image latents for world model"
                target = "future/target image" if loss_type == "MSE" else "conditional vae"
            elif token_type == "ACTION":
                content = "action tokens"
                target = "action target" if loss_type == "ACT_MSE" else ""
            elif token_type == "INTRINSIC":
                content = "camera intrinsic token"
            elif token_type == "PROPRIO":
                content = "proprio tokens"

            segment_rows.append({
                "sample":
                    sample_idx,
                "range": [start, end],
                "len":
                    end - start + 1,
                "type":
                    token_type,
                "loss":
                    loss_type,
                "seq_pos":
                    position_summary["seq_pos"],
                "type_pos_key":
                    position_summary["type_pos_key"],
                "type_pos":
                    position_summary["type_pos"],
                "seq_pos_raw":
                    position_summary["seq_pos_raw"],
                "type_pos_raw":
                    position_summary["type_pos_raw"],
                "notes":
                    notes,
                "content":
                    content,
                "target":
                    target,
                "ce_weight": ([min(label_weights), max(label_weights)]
                              if label_weights and min(label_weights) != max(label_weights) else
                              (label_weights[0] if label_weights else None)),
            })

        sample_rows = []
        for sample_idx, start, end in sample_ranges:
            meta = batch_data_indexes[sample_idx] if sample_idx < len(batch_data_indexes) else {}
            sample_segments = [row for row in segment_rows if row["sample"] == sample_idx]
            sample_rows.append({
                "sample": sample_idx,
                "range": [start, end],
                "len": end - start + 1,
                "dataset": meta.get("dataset_name", ""),
                "mode": meta.get("dual_denoise_mode", ""),
                "predict_action": meta.get("predict_action", None),
                "has_mse": meta.get("has_mse", None),
                "episode": meta.get("episode_index", None),
                "frame": meta.get("frame_index", None),
                "sample_id": meta.get("sample_id", None),
                "lang": meta.get("lang", ""),
                "types": sorted({row["type"] for row in sample_segments}),
                "losses": sorted({row["loss"] for row in sample_segments if row["loss"] != "-"}),
            })

        def tensor_rows_for_sample(value, token_indexes, start, end, squeeze_single=False):
            row_indexes = [
                row_idx for row_idx, token_index in enumerate(token_indexes)
                if start <= token_index <= end
            ]
            if value is None or not row_indexes:
                return None, None
            if isinstance(value, torch.Tensor):
                selected = value.detach().cpu()[row_indexes]
            else:
                selected = np.asarray(value)[row_indexes]
            if squeeze_single and len(selected) == 1:
                selected = selected[0]
            return list(selected.shape), selected.tolist()

        # Save one action sample exactly as it is passed into model.forward.
        # action_latent is the clean ground-truth chunk before flow noise is
        # sampled inside the model.
        action_sample_model_inputs = None
        for row in sample_rows:
            start, end = row["range"]
            action_shape, action_chunk_gt = tensor_rows_for_sample(
                data.get("action_latent"), action_token_indexes, start, end
            )
            if action_chunk_gt is None:
                continue
            state_shape, state = tensor_rows_for_sample(
                data.get("proprio_latent"), proprio_token_indexes,
                start, end, squeeze_single=True,
            )
            intrinsic_shape, intrinsic = tensor_rows_for_sample(
                data.get("intrinsic_latent"), intrinsic_token_indexes,
                start, end, squeeze_single=True,
            )
            action_sample_model_inputs = {
                "sample": row["sample"],
                "dataset": row["dataset"],
                "episode": row["episode"],
                "frame": row["frame"],
                "sample_id": row["sample_id"],
                "lang": row["lang"],
                "intrinsic_shape": intrinsic_shape,
                "intrinsic": intrinsic,
                "state_shape": state_shape,
                "state": state,
                "action_chunk_gt_shape": action_shape,
                "action_chunk_gt": action_chunk_gt,
                "action_chunk_gt_semantics": (
                    "clean action_latent before model-internal flow noise"
                ),
            }
            break

        token_counts = {
            "text": len(packed_text_indexes),
            "vit": len(vit_token_indexes),
            "vae": len(vae_token_indexes),
            "action": len(action_token_indexes),
            "intrinsic": len(intrinsic_token_indexes),
            "proprio": len(proprio_token_indexes),
            "unknown": sum(1 for pos in range(sequence_length) if token_info(pos)[0] == "UNKNOWN"),
        }
        loss_counts = {
            "ce": len(ce_loss_indexes),
            "mse": len(mse_loss_indexes),
            "act_mse": len(action_loss_indexes),
        }
        no_loss_positions = (
            sequence_length - len(set(ce_loss_indexes) | set(mse_loss_indexes) | set(action_loss_indexes)))
        shapes = {
            "padded_images": shape_of(data.get("padded_images")),
            "packed_vit_tokens": shape_of(data.get("packed_vit_tokens")),
            "action_latent": shape_of(data.get("action_latent")),
            "intrinsic_latent": shape_of(data.get("intrinsic_latent")),
            "proprio_latent": shape_of(data.get("proprio_latent")),
            "noised_image_tensors": shape_of(data.get("noised_image_tensors")),
        }
        position_summaries = {
            "packed_position_ids": {
                "shape": shape_of(data.get("packed_position_ids")),
                "len": len(packed_position_ids),
                "summary": summarize_values(packed_position_ids, max_items=max_pos_items),
            },
            "packed_latent_position_ids": {
                "shape": shape_of(data.get("packed_latent_position_ids")),
                "len": len(packed_latent_position_ids),
                "summary": summarize_values(packed_latent_position_ids, max_items=max_pos_items),
            },
            "packed_vit_position_ids": {
                "shape": shape_of(data.get("packed_vit_position_ids")),
                "len": len(packed_vit_position_ids),
                "summary": summarize_values(packed_vit_position_ids, max_items=max_pos_items),
            },
            "packed_action_position_ids": {
                "shape": shape_of(data.get("packed_action_position_ids")),
                "len": len(packed_action_position_ids),
                "summary": summarize_values(packed_action_position_ids, max_items=max_pos_items),
            },
        }

        debug_dir = os.environ.get("PACKED_DEBUG_DIR", "outputs/debug_packed_sequence")
        os.makedirs(debug_dir, exist_ok=True)
        debug_tag = os.environ.get("PACKED_DEBUG_TAG", self.dual_denoise_mode or "packed")
        overwrite_debug = env_flag("PACKED_DEBUG_OVERWRITE", False)
        debug_count = getattr(self, "_debug_print_count", 0)
        self._debug_print_count = debug_count + 1
        if overwrite_debug:
            debug_prefix = os.path.join(debug_dir, f"rank{self.local_rank}_{debug_tag}")
        else:
            debug_prefix = os.path.join(debug_dir, f"rank{self.local_rank}_{debug_tag}_{debug_count:04d}")
        txt_path = f"{debug_prefix}.txt"
        json_path = f"{debug_prefix}.json"
        mask_path = f"{debug_prefix}_mask.png"

        lines = []
        lines.append("=" * 140)
        lines.append("PACKED DATASET DEBUG REPORT")
        lines.append("=" * 140)
        lines.append(f"sequence_length={sequence_length}, samples={len(sample_rows)}, "
                     f"use_flex={self.use_flex}, dual_denoise_mode={self.dual_denoise_mode}, "
                     f"use_proprio={self.use_proprio}")
        lines.append(f"sample_lens={sample_lens}, padded_tail_len={padded_tail_len}")
        lines.append("")
        lines.append("Token / Loss Summary")
        lines.append("-" * 140)
        for name, count in token_counts.items():
            lines.append(f"  {name:<8}: {count:>6} ({pct(count, sequence_length):5.1f}%)")
        lines.append(f"  {'no_loss':<8}: {no_loss_positions:>6} ({pct(no_loss_positions, sequence_length):5.1f}%)")
        for name, count in loss_counts.items():
            lines.append(f"  loss/{name:<4}: {count:>6} ({pct(count, sequence_length):5.1f}%)")
        lines.append("")
        lines.append(f"shapes={json.dumps(shapes, ensure_ascii=False)}")
        lines.append(f"vit_token_seqlens={vit_token_seqlens}")
        lines.append(f"vae_latent_shapes={vae_latent_shapes}")
        lines.append(f"vae_image_shapes={vae_image_shapes}")
        lines.append(f"vae_image_encode_mask={vae_image_encode_mask}")
        lines.append(f"vae_timestep_ranges={index_ranges(vae_token_indexes)}")
        lines.append(f"action_ranges={index_ranges(action_token_indexes)}")
        lines.append(f"ce_ranges={index_ranges(ce_loss_indexes)}")
        lines.append(f"mse_ranges={index_ranges(mse_loss_indexes)}")
        lines.append(f"act_mse_ranges={index_ranges(action_loss_indexes)}")
        lines.append("")
        lines.append("Position ID Summary")
        lines.append("-" * 140)
        for name, info in position_summaries.items():
            lines.append(f"{name}: shape={info['shape']}, len={info['len']}, "
                         f"values={info['summary']}")
        lines.append("")
        lines.append("Samples")
        lines.append("-" * 140)
        lines.append(f"{'#':<4} {'range':<15} {'len':<6} {'dataset':<18} {'mode':<10} "
                     f"{'act':<5} {'mse':<5} {'losses':<18} {'meta/lang'}")
        for row in sample_rows:
            sample_range = f"{row['range'][0]}-{row['range'][1]}"
            meta = (f"ep={row['episode']} frame={row['frame']} id={row['sample_id']} "
                    f"{row['lang']}")
            lines.append(f"{row['sample']:<4} {sample_range:<15} {row['len']:<6} "
                         f"{row['dataset']:<18} {str(row['mode']):<10} "
                         f"{str(row['predict_action']):<5} {str(row['has_mse']):<5} "
                         f"{','.join(row['losses']):<18} {meta}")
        lines.append("")
        lines.append("Action Sample Model Inputs")
        lines.append("-" * 140)
        if action_sample_model_inputs is None:
            lines.append("No action sample in this packed batch.")
        else:
            action_debug = action_sample_model_inputs
            lines.append(
                f"sample={action_debug['sample']} dataset={action_debug['dataset']} "
                f"episode={action_debug['episode']} frame={action_debug['frame']} "
                f"id={action_debug['sample_id']} lang={action_debug['lang']}"
            )
            lines.append(
                f"intrinsic shape={action_debug['intrinsic_shape']}: "
                f"{json.dumps(action_debug['intrinsic'], ensure_ascii=False)}"
            )
            lines.append(
                f"state shape={action_debug['state_shape']}: "
                f"{json.dumps(action_debug['state'], ensure_ascii=False)}"
            )
            lines.append(
                f"action_chunk_gt shape={action_debug['action_chunk_gt_shape']}:"
            )
            for action_step, action_values in enumerate(
                action_debug["action_chunk_gt"]
            ):
                lines.append(
                    f"  [{action_step:03d}] "
                    f"{json.dumps(action_values, ensure_ascii=False)}"
                )
        lines.append("")
        lines.append("Compressed Sequence Segments")
        lines.append("-" * 140)
        lines.append(f"{'range':<15} {'s':<4} {'len':<6} {'type':<8} {'loss':<8} "
                     f"{'seq_pos':<18} {'type_pos':<18} {'notes':<16} {'content / target'}")

        def format_segment_row(row):
            seg_range = f"{row['range'][0]}-{row['range'][1]}"
            content = row["content"]
            if row["target"]:
                content = f"{content} => {row['target']}"
            if row["ce_weight"] is not None:
                content = f"{content} [ce_w={row['ce_weight']}]"
            return (f"{seg_range:<15} {str(row['sample']):<4} {row['len']:<6} "
                    f"{row['type']:<8} {row['loss']:<8} {row['seq_pos']:<18} "
                    f"{(row['type_pos_key'] + ':' + row['type_pos']) if row['type_pos_key'] != '-' else '-':<18} "
                    f"{row['notes']:<16} {content}")

        display_segment_rows = segment_rows
        omitted_segments = 0
        if max_segments > 0 and len(segment_rows) > max_segments:
            head_n = max_segments // 2
            tail_n = max_segments - head_n
            display_segment_rows = segment_rows[:head_n] + segment_rows[-tail_n:]
            omitted_segments = len(segment_rows) - len(display_segment_rows)

        for idx, row in enumerate(display_segment_rows):
            if omitted_segments and idx == max_segments // 2:
                lines.append(f"... omitted {omitted_segments} middle segments ...")
            lines.append(format_segment_row(row))

        if self.use_flex:
            lines.append("")
            lines.append("FLEX Attention Layout")
            lines.append("-" * 140)
            lines.append(f"split_lens={to_list(data.get('split_lens', []))}")
            lines.append(f"attn_modes={to_list(data.get('attn_modes', []))}")
        else:
            lines.append("")
            lines.append("Nested Attention Mask")
            lines.append("-" * 140)
            nested_masks = data.get("nested_attention_masks", [])
            lines.append(f"num_masks={len(nested_masks)}")
            lines.append(f"mask_shapes={[shape_of(mask) for mask in nested_masks]}")
            if not save_mask:
                lines.append("mask_visualization=disabled by PACKED_DEBUG_SAVE_MASK=0")
            elif nested_masks:
                lines.append("mask_visualization=skipped")

        report = "\n".join(lines)
        print("\n" + report + "\n")

        json_segment_rows = []
        for row in segment_rows:
            json_row = dict(row)
            if not save_raw_pos:
                json_row.pop("seq_pos_raw", None)
                json_row.pop("type_pos_raw", None)
            json_segment_rows.append(json_row)

        debug_payload = {
            "sequence_length": sequence_length,
            "sample_lens": sample_lens,
            "padded_tail_len": padded_tail_len,
            "debug_options": {
                "max_segments": max_segments,
                "max_pos_items": max_pos_items,
                "save_raw_pos": save_raw_pos,
                "save_mask": save_mask,
                "omitted_segments_in_txt": omitted_segments,
            },
            "use_flex": self.use_flex,
            "dual_denoise_mode": self.dual_denoise_mode,
            "use_proprio": self.use_proprio,
            "token_counts": token_counts,
            "loss_counts": loss_counts,
            "no_loss_positions": no_loss_positions,
            "shapes": shapes,
            "position_summaries": position_summaries,
            "vit_token_seqlens": vit_token_seqlens,
            "vae_latent_shapes": vae_latent_shapes,
            "vae_image_shapes": vae_image_shapes,
            "vae_image_encode_mask": vae_image_encode_mask,
            "ranges": {
                "text": index_ranges(packed_text_indexes),
                "vit": index_ranges(vit_token_indexes),
                "vae": index_ranges(vae_token_indexes),
                "action": index_ranges(action_token_indexes),
                "intrinsic": index_ranges(intrinsic_token_indexes),
                "proprio": index_ranges(proprio_token_indexes),
                "ce": index_ranges(ce_loss_indexes),
                "mse": index_ranges(mse_loss_indexes),
                "act_mse": index_ranges(action_loss_indexes),
            },
            "action_sample_model_inputs": action_sample_model_inputs,
            "samples": sample_rows,
            "segments": json_segment_rows,
            "batch_data_indexes": batch_data_indexes,
        }
        with open(txt_path, "w") as f:
            f.write(report + "\n")
        with open(json_path, "w") as f:
            json.dump(debug_payload, f, indent=2, ensure_ascii=False)

        print(f"Packed debug report saved to: {txt_path}")
        print(f"Packed debug json saved to:   {json_path}")
        if not self.use_flex and save_mask:
            print(f"Packed attention mask prefix:  {mask_path}")
        return report

    def __iter__(self):
        # The iterator exclusively owns this accumulator until to_tensor/yield.
        # Incoming samples still get a deep copy (buffer/cache reuse is allowed).
        owned_state = os.environ.get('UAM_PACK_OWNED_STATE', '1') != '0'
        total_weights = sum(self.grouped_weights)
        assert total_weights > 0.0
        group_cumprobs = [sum(self.grouped_weights[:i + 1]) / total_weights for i in range(len(self.grouped_weights))]
        sequence_status = self.set_sequence_status()
        batch_data_indexes = []

        dataset_iters = [iter(dataset) for dataset in self.grouped_datasets]

        buffer = []
        while True:
            # Ensure at least one sample from each group
            if sequence_status['curr'] == 0:
                for group_index, group_iter in enumerate(dataset_iters):
                    if self.is_mandatory[group_index]:
                        while True:
                            sample = self.prepare_sample_sequence(next(group_iter))
                            # print('num_tokens:',sample['num_tokens'])
                            # if a sample is too long, skip it
                            num_tokens = sample['num_tokens'] + 2 * len(sample['sequence_plan'])
                            if num_tokens < self.max_num_tokens_per_sample:
                                sequence_status = self.pack_sequence(sample, sequence_status, _state_owned=owned_state)
                                batch_data_indexes.append(sample['data_indexes'])
                                break
                            else:
                                print(f"skip a sample with length {num_tokens}")
                                continue

            if sequence_status['curr'] < self.prefer_buffer_before and len(buffer) > 0:
                sample = buffer.pop(0)
                sample_from_buffer = True
            else:
                # sample normally across all groups
                n = random.random()
                group_index = 0
                for i, cumprob in enumerate(group_cumprobs):
                    if n < cumprob:
                        group_index = i
                        break
                sample = next(dataset_iters[group_index])
                # print('num_tokens:',sample['num_tokens'])
                sample_from_buffer = False

            sample = self.prepare_sample_sequence(sample)

            # if a sample is too long, skip it
            num_tokens = sample['num_tokens'] + 2 * len(sample['sequence_plan'])
            if num_tokens > self.max_num_tokens_per_sample:
                print(f"skip a sample with length {num_tokens}")
                continue

            if sequence_status['curr'] + num_tokens > self.max_num_tokens:
                if len(buffer) < self.max_buffer_size and not sample_from_buffer:
                    buffer.append(sample)
                else:
                    print(f"Yielding data with length {sum(sequence_status['sample_lens'])}")
                    data = self.to_tensor(sequence_status)
                    data['batch_data_indexes'] = batch_data_indexes
                    yield data
                    sequence_status = self.set_sequence_status()
                    batch_data_indexes = []
                continue

            sequence_status = self.pack_sequence(sample, sequence_status, _state_owned=owned_state)
            batch_data_indexes.append(sample['data_indexes'])

            if sequence_status['curr'] >= self.expected_num_tokens:
                data = self.to_tensor(sequence_status)
                data['batch_data_indexes'] = batch_data_indexes
                yield data
                sequence_status = self.set_sequence_status()
                batch_data_indexes = []

    def pack_sequence(self, original_sample, original_sequence_status, *, _state_owned=False):
        original_sample = self.prepare_sample_sequence(original_sample)
        sample = copy.deepcopy(original_sample)
        # Preserve the public snapshot-isolation contract. Only __iter__ opts
        # into updating its private, non-escaping accumulator in place.
        sequence_status = original_sequence_status if _state_owned else copy.deepcopy(original_sequence_status)
        sample_metadata = original_sample.get('data_indexes')
        dropout_log = None
        if isinstance(sample_metadata, dict):
            dropout_log = sample_metadata.setdefault('_log_dropout', {})

        def record_dropout(item, dropped):
            log_name = item.get('log_name')
            if dropout_log is not None and log_name:
                dropout_log[log_name] = bool(dropped)

        image_tensor_list = sample['image_tensor_list']
        text_ids_list = sample['text_ids_list']
        sequence_plan = sample['sequence_plan']
        # if 'action_tensor_list' in sample:
        action_tensor_list = sample['action_tensor_list']
        action_loss_dim_mask_list = sample.get('action_loss_dim_mask_list', [])
        intrinsic_tensor_list = sample.get('intrinsic_tensor_list', [])
        wrist_extrinsic_tensor_list = sample.get('wrist_extrinsic_tensor_list', [])
        wrist_intrinsic_tensor_list = sample.get('wrist_intrinsic_tensor_list', [])
        proprio_tensor_list = sample['proprio_tensor_list']
        noised_image_tensor_list = sample['noised_image_tensor_list']

        split_lens, attn_modes = list(), list()
        curr = sequence_status['curr']
        curr_rope_id = 0
        sample_lens = 0
        # print(sequence_plan)

        for item in sequence_plan:
            split_start = item.get('split_start', True)
            if split_start:
                curr_split_len = 0

            if item['type'] == 'text':
                text_ids = text_ids_list.pop(0)
                dropped = (item['enable_cfg'] == 1 and random.random() < self.data_config.text_cond_dropout_prob)
                record_dropout(item, dropped)
                if dropped:
                    continue
                override = item.get('packed_text_override')
                if override is None:
                    input_ids = [self.bos_token_id] + list(text_ids) + [self.eos_token_id]
                    ce_input_offsets = []
                    ce_label_ids = []
                    ce_loss_weights = []
                    if item['loss'] == 1:
                        num_labels = len(text_ids) + 1
                        ce_input_offsets.extend(range(num_labels))
                        ce_label_ids.extend(list(text_ids) + [self.eos_token_id])
                        ce_loss_weights.extend([len2weight(num_labels)] * num_labels)
                    if item['special_token_loss'] == 1:
                        ce_input_offsets.append(len(input_ids) - 1)
                        ce_label_ids.append(item['special_token_label'])
                        ce_loss_weights.append(1.0)
                else:
                    input_ids = [int(token_id) for token_id in override['input_ids']]
                    ce_input_offsets = [
                        int(offset) for offset in override.get('ce_input_offsets', ())
                    ]
                    ce_label_ids = [
                        int(token_id) for token_id in override.get('ce_label_ids', ())
                    ]
                    configured_weights = override.get('ce_loss_weights')
                    if configured_weights is None:
                        configured_weights = [None] * len(ce_input_offsets)
                    if len(configured_weights) != len(ce_input_offsets):
                        raise ValueError(
                            "packed_text_override CE weights must align with offsets"
                        )
                    default_weight_count = sum(
                        weight is None for weight in configured_weights
                    )
                    default_weight = (
                        len2weight(default_weight_count)
                        if default_weight_count
                        else 1.0
                    )
                    ce_loss_weights = [
                        default_weight if weight is None else float(weight)
                        for weight in configured_weights
                    ]

                if len(ce_input_offsets) != len(ce_label_ids):
                    raise ValueError(
                        "packed text CE offsets and labels must have equal length"
                    )
                if any(
                    offset < 0 or offset >= len(input_ids)
                    for offset in ce_input_offsets
                ):
                    raise ValueError("packed text CE offset is outside input_ids")
                if len(set(ce_input_offsets)) != len(ce_input_offsets):
                    raise ValueError("packed text CE offsets must be unique")

                sequence_status['packed_text_ids'].extend(input_ids)
                sequence_status['packed_text_indexes'].extend(
                    range(curr, curr + len(input_ids))
                )
                sequence_status['ce_loss_indexes'].extend(
                    curr + offset for offset in ce_input_offsets
                )
                sequence_status['ce_loss_weights'].extend(ce_loss_weights)
                sequence_status['packed_label_ids'].extend(ce_label_ids)
                curr += len(input_ids)
                curr_split_len += len(input_ids)

                # update sequence status
                attn_modes.append(item.get('attention_mode', 'causal'))
                sequence_status['packed_position_ids'].extend(range(curr_rope_id, curr_rope_id + curr_split_len))
                curr_rope_id += curr_split_len

            elif item['type'] == 'vit_image':
                has_payload = item.get('has_payload', True)
                image_tensor = image_tensor_list.pop(0) if has_payload else None
                dropped = item.get('force_dropout', False) or (item['enable_cfg'] == 1 and
                                                               random.random() < self.data_config.vit_cond_dropout_prob)
                record_dropout(item, dropped)
                if dropped:
                    # A dropped or unavailable view still consumes its RoPE
                    # time slot, so all following modality positions stay fixed.
                    curr_rope_id += 1
                    continue
                if image_tensor is None:
                    raise ValueError("Unmasked ViT sequence item has no image payload")
                # seq_plan(item): {'type': 'vit_image', 'enable_cfg': 0, 'loss': 0, 'special_token_loss': 0, 'special_token_label': None}
                # print("seq_plan:", item)
                # print("curr:", curr)

                # add a <|startofimage|> token
                sequence_status['packed_text_ids'].append(self.start_of_image)
                sequence_status['packed_text_indexes'].append(curr)
                curr += 1
                curr_split_len += 1

                # preprocess image
                vit_tokens = patchify(image_tensor, self.data_config.vit_patch_size)
                num_img_tokens = vit_tokens.shape[0]
                sequence_status['packed_vit_token_indexes'].extend(range(curr, curr + num_img_tokens))
                curr += num_img_tokens
                curr_split_len += num_img_tokens

                sequence_status['packed_vit_tokens'].append(vit_tokens)
                sequence_status['vit_token_seqlens'].append(num_img_tokens)
                sequence_status['packed_vit_position_ids'].append(
                    self.get_flattened_position_ids(
                        image_tensor.size(1),
                        image_tensor.size(2),
                        self.data_config.vit_patch_size,
                        max_num_patches_per_side=self.data_config.max_num_patch_per_side))

                # add a <|endofimage|> token
                sequence_status['packed_text_ids'].append(self.end_of_image)
                sequence_status['packed_text_indexes'].append(curr)
                if item['special_token_loss'] == 1:  # <|endofimage|> may have loss
                    sequence_status['ce_loss_indexes'].append(curr)
                    sequence_status['ce_loss_weights'].append(1.0)
                    sequence_status['packed_label_ids'].append(item['special_token_label'])
                curr += 1
                curr_split_len += 1

                # update sequence status
                attn_modes.append(item.get('attention_mode', 'full'))
                sequence_status['packed_position_ids'].extend([curr_rope_id] * curr_split_len)
                curr_rope_id += 1

            elif item['type'] == 'vae_image':
                image_tensor = image_tensor_list.pop(0)
                dropped = (item['enable_cfg'] == 1 and random.random() < self.data_config.vae_cond_dropout_prob)
                record_dropout(item, dropped)
                if dropped:
                    # FIXME fix vae dropout in video2video setting.
                    curr_rope_id += 1
                    continue
                # seq_plan(item): {'type': 'vae_image', 'enable_cfg': 0, 'loss': 1, 'special_token_loss': 0, 'special_token_label': None}
                # seq_plan(item): {'type': 'vae_image', 'enable_cfg': 1, 'loss': 0, 'special_token_loss': 0, 'special_token_label': None}
                # print("seq_plan:", item)

                # add a <|startofimage|> token
                sequence_status['packed_text_ids'].append(self.start_of_image)
                sequence_status['packed_text_indexes'].append(curr)

                if item['special_token_loss'] == 1:
                    sequence_status['ce_loss_indexes'].append(curr)
                    sequence_status['ce_loss_weights'].append(1.0)
                    sequence_status['packed_label_ids'].append(item['special_token_label'])

                curr += 1
                curr_split_len += 1

                # preprocess image
                sequence_status['vae_image_tensors'].append(image_tensor)
                vae_type = item.get('vae_type', 'clean')
                if vae_type == 'pure_noise' and item['loss'] == 1:
                    raise ValueError("pure_noise VAE slots cannot carry image loss")
                sequence_status['vae_image_encode_mask'].append(vae_type != 'pure_noise')
                sequence_status['packed_latent_position_ids'].append(
                    self.get_flattened_position_ids(
                        image_tensor.size(1),
                        image_tensor.size(2),
                        self.data_config.vae_image_downsample,
                        max_num_patches_per_side=self.data_config.max_latent_size))
                H, W = image_tensor.shape[1:]
                h = H // self.data_config.vae_image_downsample
                w = W // self.data_config.vae_image_downsample
                sequence_status['vae_latent_shapes'].append((h, w))

                num_img_tokens = w * h
                sequence_status['packed_vae_token_indexes'].extend(range(curr, curr + num_img_tokens))
                if item['loss'] == 1:
                    sequence_status['mse_loss_indexes'].extend(range(curr, curr + num_img_tokens))
                    assert item['vae_type'] in ["noised_image", "frame0"]
                    if item['vae_type'] == "frame0":
                        noised_image_tensor = noised_image_tensor_list.pop(0)
                        assert H == noised_image_tensor.shape[1] and W == noised_image_tensor.shape[2]
                        sequence_status['noised_image_tensors'].append(noised_image_tensor)
                    if split_start:
                        timestep = np.random.randn()
                else:
                    # 注意这里的t除了会控制denoise用的输入加权权重，还会作为额外的condition输入到模型，因此要考虑推理时的t取值，保证一致性
                    if item['vae_type'] == "clean":
                        timestep = float(
                            '-inf'
                        )  # after sigmoid, timestep=0, in forward() the vae latent will not be added randn noise
                    elif item['vae_type'] == "pure_noise":
                        timestep = float(
                            'inf'
                        )  # after sigmoid, timestep=1, in forward() the vae latent will be replaced randn noise
                    elif item['vae_type'] == "frame0":
                        timestep = float(
                            "inf"
                        )  # after sigmoid, timestep=1, 用来标识这里是手动拼的vpp部分，要把这个地方的noise换成frame0+noise,这里用t=1的原因是在推理action时看到的应该是frame0，denoise的第0步
                    else:
                        raise ValueError(f"Unknown vae_type: {item['vae_type']}")

                sequence_status['packed_timesteps'].extend([timestep] * num_img_tokens)
                curr += num_img_tokens
                curr_split_len += num_img_tokens

                # add a <|endofimage|> token
                sequence_status['packed_text_ids'].append(self.end_of_image)
                sequence_status['packed_text_indexes'].append(curr)
                # <|endofimage|> may have loss
                if item['special_token_loss'] == 1:
                    sequence_status['ce_loss_indexes'].append(curr)
                    sequence_status['ce_loss_weights'].append(1.0)
                    sequence_status['packed_label_ids'].append(item['special_token_label'])
                curr += 1
                curr_split_len += 1

                # update sequence status
                if split_start:
                    if item['loss'] == 1 and 'frame_delta' not in item.keys():
                        if self.dual_denoise_mode == "pad":
                            default_attention_mode = "full"
                        else:
                            default_attention_mode = "noise"
                    else:
                        default_attention_mode = "full"
                    attn_modes.append(
                        item.get('attention_mode', default_attention_mode)
                    )
                sequence_status['packed_position_ids'].extend([curr_rope_id] * (num_img_tokens + 2))
                if 'position_advance' in item:
                    curr_rope_id += int(item['position_advance'])
                elif 'frame_delta' in item.keys():
                    curr_rope_id += item['frame_delta']
                elif item['loss'] == 0:
                    curr_rope_id += 1
                elif item['loss'] == 1 and self.dual_denoise_mode == "pad":
                    curr_rope_id += 1

            elif item['type'] == 'intrinsic':
                intrinsic_tensor = intrinsic_tensor_list.pop(0)
                if len(intrinsic_tensor) != 1:
                    raise ValueError("intrinsic must occupy exactly one token")
                sequence_status['intrinsic_latent'].append(intrinsic_tensor)
                sequence_status['packed_intrinsic_indexes'].append(curr)
                sequence_status['packed_position_ids'].append(curr_rope_id)
                curr += 1
                curr_split_len += 1
                curr_rope_id += 1
                if split_start:
                    attn_modes.append(item.get('attention_mode', 'noise'))

            elif item['type'] == 'wrist_extrinsic':
                has_payload = item.get('has_payload', True)
                wrist_extrinsic_tensor = wrist_extrinsic_tensor_list.pop(0) if has_payload else None
                dropped = item.get('force_dropout', False)
                record_dropout(item, dropped)
                if dropped:
                    curr_rope_id += 1
                    continue
                if wrist_extrinsic_tensor is None or len(wrist_extrinsic_tensor) != 1:
                    raise ValueError("wrist_extrinsic must occupy exactly one token")
                side_name = item.get('side')
                if side_name not in ('right', 'left'):
                    raise ValueError(f"wrist_extrinsic requires side in ('right', 'left'), got {side_name!r}")
                sequence_status['wrist_extrinsic_latent'].append(wrist_extrinsic_tensor)
                sequence_status['packed_wrist_extrinsic_indexes'].append(curr)
                sequence_status['packed_wrist_extrinsic_sides'].append(0 if side_name == 'right' else 1)
                sequence_status['packed_position_ids'].append(curr_rope_id)
                curr += 1
                curr_split_len += 1
                curr_rope_id += 1
                if split_start:
                    attn_modes.append(item.get('attention_mode', 'full'))

            elif item['type'] == 'wrist_intrinsic':
                has_payload = item.get('has_payload', True)
                wrist_intrinsic_tensor = wrist_intrinsic_tensor_list.pop(0) if has_payload else None
                dropped = item.get('force_dropout', False)
                record_dropout(item, dropped)
                if dropped:
                    curr_rope_id += 1
                    continue
                if wrist_intrinsic_tensor is None or len(wrist_intrinsic_tensor) != 1:
                    raise ValueError("wrist_intrinsic must occupy exactly one token")
                side_name = item.get('side')
                if side_name not in ('right', 'left'):
                    raise ValueError(f"wrist_intrinsic requires side in ('right', 'left'), got {side_name!r}")
                sequence_status['wrist_intrinsic_latent'].append(wrist_intrinsic_tensor)
                sequence_status['packed_wrist_intrinsic_indexes'].append(curr)
                sequence_status['packed_wrist_intrinsic_sides'].append(0 if side_name == 'right' else 1)
                sequence_status['packed_position_ids'].append(curr_rope_id)
                curr += 1
                curr_split_len += 1
                curr_rope_id += 1
                if split_start:
                    attn_modes.append(item.get('attention_mode', 'full'))

            elif item['type'] == 'proprio':
                proprio_tensor = proprio_tensor_list.pop(0)
                sequence_status['proprio_latent'].append(proprio_tensor)
                proprio_lens = len(proprio_tensor)
                sequence_status['packed_proprio_indexes'].extend(range(curr, curr + proprio_lens))
                sequence_status['packed_position_ids'].extend([curr_rope_id] * proprio_lens)
                curr += proprio_lens
                curr_split_len += proprio_lens
                curr_rope_id += 1
                if split_start:
                    attn_modes.append(item.get('attention_mode', 'full'))

            elif item['type'] == 'action':
                action_tensor = action_tensor_list.pop(0)
                sequence_status['action_latent'].append(action_tensor)
                action_loss_dim_mask = None
                if action_loss_dim_mask_list:
                    action_loss_dim_mask = action_loss_dim_mask_list.pop(0)
                if action_loss_dim_mask is not None:
                    sequence_status['action_loss_dim_mask'].append(action_loss_dim_mask)
                action_lens = len(action_tensor)
                sequence_status['packed_action_indexes'].extend(range(curr, curr + action_lens))
                sequence_status['packed_action_position_ids'].append(torch.arange(0, action_lens))
                if item['loss'] == 1:
                    sequence_status['action_loss_indexes'].extend(range(curr, curr + action_lens))
                    timestep = self.action_flow_sampler.sample_fm_time(bsz=1, noise=True)
                    # timestep = np.random.randn()
                else:
                    # should not be used
                    timestep = self.action_flow_sampler.sample_fm_time(bsz=1, noise=False)
                    raise ValueError("action loss should be 1")

                sequence_status['packed_action_timesteps'].extend([timestep] * action_lens)
                sequence_status['packed_position_ids'].extend([curr_rope_id] * action_lens)
                curr += action_lens
                curr_split_len += action_lens
                curr_rope_id += 1
                if split_start:
                    attn_modes.append(item.get('attention_mode', 'noise'))
            if item.get('split_end', True):
                split_lens.append(curr_split_len)
                sample_lens += curr_split_len

        sequence_status['curr'] = curr
        sequence_status['sample_lens'].append(sample_lens)
        # prepare attention mask
        if not self.use_flex:
            sequence_status['nested_attention_masks'].append(prepare_attention_mask_per_sample(split_lens, attn_modes))
        else:
            sequence_status['split_lens'].extend(split_lens)
            sequence_status['attn_modes'].extend(attn_modes)

        return sequence_status


class SimpleCustomBatch:

    def __init__(self, batch):
        data = batch[0]
        self.batch_data_indexes = data['batch_data_indexes']
        self.sequence_length = data["sequence_length"]
        self.sample_lens = data["sample_lens"]
        self.packed_text_ids = data["packed_text_ids"]
        self.packed_text_indexes = data["packed_text_indexes"]
        self.packed_position_ids = data["packed_position_ids"]

        self.use_flex = "nested_attention_masks" not in data.keys()

        if self.use_flex:
            self.split_lens = data["split_lens"]
            self.attn_modes = data["attn_modes"]
        else:
            self.nested_attention_masks = data["nested_attention_masks"]

        if "padded_images" in data.keys():
            self.padded_images = data["padded_images"]
            self.vae_image_shapes = data["vae_image_shapes"]
            self.vae_image_encode_mask = data["vae_image_encode_mask"]
            self.patchified_vae_latent_shapes = data["patchified_vae_latent_shapes"]
            self.packed_latent_position_ids = data["packed_latent_position_ids"]
            self.packed_vae_token_indexes = data["packed_vae_token_indexes"]

        if "packed_vit_tokens" in data.keys():
            self.packed_vit_tokens = data["packed_vit_tokens"]
            self.packed_vit_position_ids = data["packed_vit_position_ids"]
            self.packed_vit_token_indexes = data["packed_vit_token_indexes"]
            self.vit_token_seqlens = data["vit_token_seqlens"]

        if "packed_timesteps" in data.keys():
            self.packed_timesteps = data["packed_timesteps"]
            self.mse_loss_indexes = data["mse_loss_indexes"]

        if "packed_label_ids" in data.keys():
            self.packed_label_ids = data["packed_label_ids"]
            self.ce_loss_indexes = data["ce_loss_indexes"]
            self.ce_loss_weights = data["ce_loss_weights"]

        if "action_latent" in data.keys():
            self.action_latent = data['action_latent']
            self.packed_action_indexes = data['packed_action_indexes']
            self.packed_action_position_ids = data['packed_action_position_ids']
            self.packed_action_timesteps = data['packed_action_timesteps']
            self.action_loss_indexes = data['action_loss_indexes']
            if "action_loss_dim_mask" in data.keys():
                self.action_loss_dim_mask = data["action_loss_dim_mask"]

        if "intrinsic_latent" in data.keys():
            self.intrinsic_latent = data['intrinsic_latent']
            self.packed_intrinsic_indexes = data['packed_intrinsic_indexes']

        if "wrist_extrinsic_latent" in data.keys():
            self.wrist_extrinsic_latent = data['wrist_extrinsic_latent']
            self.packed_wrist_extrinsic_indexes = data['packed_wrist_extrinsic_indexes']
            self.packed_wrist_extrinsic_sides = data['packed_wrist_extrinsic_sides']

        if "wrist_intrinsic_latent" in data.keys():
            self.wrist_intrinsic_latent = data['wrist_intrinsic_latent']
            self.packed_wrist_intrinsic_indexes = data['packed_wrist_intrinsic_indexes']
            self.packed_wrist_intrinsic_sides = data['packed_wrist_intrinsic_sides']

        if "proprio_latent" in data.keys():
            self.proprio_latent = data['proprio_latent']
            self.packed_proprio_indexes = data['packed_proprio_indexes']

        if "noised_image_tensors" in data.keys():
            self.noised_image_tensors = data['noised_image_tensors']

    def pin_memory(self):
        self.packed_text_ids = self.packed_text_ids.pin_memory()
        self.packed_text_indexes = self.packed_text_indexes.pin_memory()
        self.packed_position_ids = self.packed_position_ids.pin_memory()

        if not self.use_flex:
            self.nested_attention_masks = [item.pin_memory() for item in self.nested_attention_masks]

        if hasattr(self, 'padded_images'):
            self.padded_images = self.padded_images.pin_memory()
            self.packed_vae_token_indexes = self.packed_vae_token_indexes.pin_memory()
            self.packed_latent_position_ids = self.packed_latent_position_ids.pin_memory()

        if hasattr(self, 'packed_timesteps'):
            self.packed_timesteps = self.packed_timesteps.pin_memory()
            self.mse_loss_indexes = self.mse_loss_indexes.pin_memory()

        if hasattr(self, 'packed_vit_tokens'):
            self.packed_vit_tokens = self.packed_vit_tokens.pin_memory()
            self.packed_vit_position_ids = self.packed_vit_position_ids.pin_memory()
            self.packed_vit_token_indexes = self.packed_vit_token_indexes.pin_memory()
            self.vit_token_seqlens = self.vit_token_seqlens.pin_memory()

        if hasattr(self, 'packed_label_ids'):
            self.packed_label_ids = self.packed_label_ids.pin_memory()
            self.ce_loss_indexes = self.ce_loss_indexes.pin_memory()
            self.ce_loss_weights = self.ce_loss_weights.pin_memory()
        if hasattr(self, 'action_latent'):
            self.action_latent = self.action_latent.pin_memory()
            self.packed_action_indexes = self.packed_action_indexes.pin_memory()
            self.packed_action_position_ids = self.packed_action_position_ids.pin_memory()
            self.packed_action_timesteps = self.packed_action_timesteps.pin_memory()
            self.action_loss_indexes = self.action_loss_indexes.pin_memory()
            if hasattr(self, "action_loss_dim_mask"):
                self.action_loss_dim_mask = self.action_loss_dim_mask.pin_memory()

        if hasattr(self, 'intrinsic_latent'):
            self.intrinsic_latent = self.intrinsic_latent.pin_memory()
            self.packed_intrinsic_indexes = self.packed_intrinsic_indexes.pin_memory()

        if hasattr(self, 'wrist_extrinsic_latent'):
            self.wrist_extrinsic_latent = self.wrist_extrinsic_latent.pin_memory()
            self.packed_wrist_extrinsic_indexes = self.packed_wrist_extrinsic_indexes.pin_memory()
            self.packed_wrist_extrinsic_sides = self.packed_wrist_extrinsic_sides.pin_memory()

        if hasattr(self, 'wrist_intrinsic_latent'):
            self.wrist_intrinsic_latent = self.wrist_intrinsic_latent.pin_memory()
            self.packed_wrist_intrinsic_indexes = self.packed_wrist_intrinsic_indexes.pin_memory()
            self.packed_wrist_intrinsic_sides = self.packed_wrist_intrinsic_sides.pin_memory()

        if hasattr(self, 'proprio_latent'):
            self.proprio_latent = self.proprio_latent.pin_memory()
            self.packed_proprio_indexes = self.packed_proprio_indexes.pin_memory()

        if hasattr(self, 'noised_image_tensors'):
            self.noised_image_tensors = self.noised_image_tensors.pin_memory()

        return self

    def cuda(self, device, non_blocking=True):
        self.packed_text_ids = self.packed_text_ids.to(device, non_blocking=non_blocking)
        self.packed_text_indexes = self.packed_text_indexes.to(device, non_blocking=non_blocking)
        self.packed_position_ids = self.packed_position_ids.to(device, non_blocking=non_blocking)

        if not self.use_flex:
            self.nested_attention_masks = [
                item.to(device, non_blocking=non_blocking) for item in self.nested_attention_masks
            ]

        if hasattr(self, 'padded_images'):
            self.padded_images = self.padded_images.to(device, non_blocking=non_blocking)
            self.packed_vae_token_indexes = self.packed_vae_token_indexes.to(device, non_blocking=non_blocking)
            self.packed_latent_position_ids = self.packed_latent_position_ids.to(device, non_blocking=non_blocking)

        if hasattr(self, 'packed_timesteps'):
            self.packed_timesteps = self.packed_timesteps.to(device, non_blocking=non_blocking)
            self.mse_loss_indexes = self.mse_loss_indexes.to(device, non_blocking=non_blocking)

        if hasattr(self, 'packed_vit_tokens'):
            self.packed_vit_tokens = self.packed_vit_tokens.to(device, non_blocking=non_blocking)
            self.packed_vit_position_ids = self.packed_vit_position_ids.to(device, non_blocking=non_blocking)
            self.packed_vit_token_indexes = self.packed_vit_token_indexes.to(device, non_blocking=non_blocking)
            self.vit_token_seqlens = self.vit_token_seqlens.to(device, non_blocking=non_blocking)

        if hasattr(self, 'packed_label_ids'):
            self.packed_label_ids = self.packed_label_ids.to(device, non_blocking=non_blocking)
            self.ce_loss_indexes = self.ce_loss_indexes.to(device, non_blocking=non_blocking)
            self.ce_loss_weights = self.ce_loss_weights.to(device, non_blocking=non_blocking)

        if hasattr(self, 'action_latent'):
            self.action_latent = self.action_latent.to(device, non_blocking=non_blocking)
            self.packed_action_indexes = self.packed_action_indexes.to(device, non_blocking=non_blocking)
            self.packed_action_position_ids = self.packed_action_position_ids.to(device, non_blocking=non_blocking)
            self.packed_action_timesteps = self.packed_action_timesteps.to(device, non_blocking=non_blocking)
            self.action_loss_indexes = self.action_loss_indexes.to(device, non_blocking=non_blocking)
            if hasattr(self, "action_loss_dim_mask"):
                self.action_loss_dim_mask = self.action_loss_dim_mask.to(device, non_blocking=non_blocking)

        if hasattr(self, 'intrinsic_latent'):
            self.intrinsic_latent = self.intrinsic_latent.to(device, non_blocking=non_blocking)
            self.packed_intrinsic_indexes = self.packed_intrinsic_indexes.to(device, non_blocking=non_blocking)

        if hasattr(self, 'wrist_extrinsic_latent'):
            self.wrist_extrinsic_latent = self.wrist_extrinsic_latent.to(device, non_blocking=non_blocking)
            self.packed_wrist_extrinsic_indexes = self.packed_wrist_extrinsic_indexes.to(device, non_blocking=non_blocking)
            self.packed_wrist_extrinsic_sides = self.packed_wrist_extrinsic_sides.to(device, non_blocking=non_blocking)

        if hasattr(self, 'wrist_intrinsic_latent'):
            self.wrist_intrinsic_latent = self.wrist_intrinsic_latent.to(device, non_blocking=non_blocking)
            self.packed_wrist_intrinsic_indexes = self.packed_wrist_intrinsic_indexes.to(device, non_blocking=non_blocking)
            self.packed_wrist_intrinsic_sides = self.packed_wrist_intrinsic_sides.to(device, non_blocking=non_blocking)

        if hasattr(self, 'proprio_latent'):
            self.proprio_latent = self.proprio_latent.to(device, non_blocking=non_blocking)
            self.packed_proprio_indexes = self.packed_proprio_indexes.to(device, non_blocking=non_blocking)

        if hasattr(self, 'noised_image_tensors'):
            self.noised_image_tensors = self.noised_image_tensors.to(device, non_blocking=non_blocking)

        return self

    def to_dict(self):
        data = dict(
            sequence_length=self.sequence_length,
            sample_lens=self.sample_lens,
            packed_text_ids=self.packed_text_ids,
            packed_text_indexes=self.packed_text_indexes,
            packed_position_ids=self.packed_position_ids,
            batch_data_indexes=self.batch_data_indexes,
        )

        if not self.use_flex:
            data['nested_attention_masks'] = self.nested_attention_masks
        else:
            data['split_lens'] = self.split_lens
            data['attn_modes'] = self.attn_modes

        if hasattr(self, 'padded_images'):
            data['padded_images'] = self.padded_images
            data['vae_image_shapes'] = self.vae_image_shapes
            data['vae_image_encode_mask'] = self.vae_image_encode_mask
            data['patchified_vae_latent_shapes'] = self.patchified_vae_latent_shapes
            data['packed_latent_position_ids'] = self.packed_latent_position_ids
            data['packed_vae_token_indexes'] = self.packed_vae_token_indexes

        if hasattr(self, 'packed_vit_tokens'):
            data['packed_vit_tokens'] = self.packed_vit_tokens
            data['packed_vit_position_ids'] = self.packed_vit_position_ids
            data['packed_vit_token_indexes'] = self.packed_vit_token_indexes
            data['vit_token_seqlens'] = self.vit_token_seqlens

        if hasattr(self, 'packed_timesteps'):
            data['packed_timesteps'] = self.packed_timesteps
            data['mse_loss_indexes'] = self.mse_loss_indexes

        if hasattr(self, 'packed_label_ids'):
            data['packed_label_ids'] = self.packed_label_ids
            data['ce_loss_indexes'] = self.ce_loss_indexes
            data['ce_loss_weights'] = self.ce_loss_weights

        if hasattr(self, 'action_latent'):
            data['action_latent'] = self.action_latent
            data['packed_action_indexes'] = self.packed_action_indexes
            data['packed_action_position_ids'] = self.packed_action_position_ids
            data['packed_action_timesteps'] = self.packed_action_timesteps
            data['action_loss_indexes'] = self.action_loss_indexes
            if hasattr(self, "action_loss_dim_mask"):
                data["action_loss_dim_mask"] = self.action_loss_dim_mask

        if hasattr(self, 'intrinsic_latent'):
            data['intrinsic_latent'] = self.intrinsic_latent
            data['packed_intrinsic_indexes'] = self.packed_intrinsic_indexes

        if hasattr(self, 'wrist_extrinsic_latent'):
            data['wrist_extrinsic_latent'] = self.wrist_extrinsic_latent
            data['packed_wrist_extrinsic_indexes'] = self.packed_wrist_extrinsic_indexes
            data['packed_wrist_extrinsic_sides'] = self.packed_wrist_extrinsic_sides

        if hasattr(self, 'wrist_intrinsic_latent'):
            data['wrist_intrinsic_latent'] = self.wrist_intrinsic_latent
            data['packed_wrist_intrinsic_indexes'] = self.packed_wrist_intrinsic_indexes
            data['packed_wrist_intrinsic_sides'] = self.packed_wrist_intrinsic_sides

        if hasattr(self, 'proprio_latent'):
            data['proprio_latent'] = self.proprio_latent
            data['packed_proprio_indexes'] = self.packed_proprio_indexes

        if hasattr(self, 'noised_image_tensors'):
            data['noised_image_tensors'] = self.noised_image_tensors

        return data


def collate_fn(batch):
    return SimpleCustomBatch(batch)


def collate_wrapper():
    return collate_fn
