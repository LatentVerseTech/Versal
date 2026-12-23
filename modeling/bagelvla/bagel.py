# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

import copy
from typing import Dict, List, Tuple, Optional

from modeling.action_expert import ActionTimeEmbedding, ActionTimeCondition, action_width, pack_width
from modeling.action_repeat import ActionRepeatLayout, repeat_action_inputs, average_repeated_loss
from modeling.action_repeat_sampling import validate_action_repeat_sampling
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask
import os
import torchvision
from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_utils import PreTrainedModel
import torch.distributed as dist
from data.data_utils import (
    create_sparse_mask,
    get_flattened_position_ids_extrapolate,
    get_flattened_position_ids_interpolate,
    patchify,
)
from .qwen2_navit import NaiveCache
from .modeling_utils import MLPconnector, TimestepEmbedder, PositionEmbedding
from .vla_utils import PositionEmbedding1D, ActionFlowSampler
from .qwen2_navit import Qwen2ForCausalLM
from tqdm import tqdm
from copy import deepcopy


def _resolve_action_dimension_constraint(
    initial_noise: torch.Tensor,
    action_dim_mask: Optional[torch.Tensor],
    action_default_value: float | torch.Tensor,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Broadcast and validate the dataset-specific active action dimensions."""
    if action_dim_mask is None:
        return None, None
    raw_mask = torch.as_tensor(action_dim_mask, device=initial_noise.device)
    if raw_mask.dtype != torch.bool:
        if not torch.isfinite(raw_mask).all() or not torch.all(
            (raw_mask == 0) | (raw_mask == 1)
        ):
            raise ValueError("action_dim_mask must contain only finite 0/1 values")
        raw_mask = raw_mask.bool()
    if raw_mask.ndim == 1:
        if raw_mask.shape[0] != initial_noise.shape[-1]:
            raise ValueError(
                "action_dim_mask width does not match the action dimension: "
                f"{raw_mask.shape[0]} != {initial_noise.shape[-1]}"
            )
        raw_mask = raw_mask.unsqueeze(0)
    try:
        active_mask = torch.broadcast_to(raw_mask, initial_noise.shape)
    except RuntimeError as exc:
        raise ValueError(
            "action_dim_mask must be [action_dim] or broadcastable to the "
            f"packed action shape {tuple(initial_noise.shape)}"
        ) from exc
    if not torch.any(active_mask):
        raise ValueError("action_dim_mask must enable at least one action dimension")

    inactive_default = torch.as_tensor(
        action_default_value,
        dtype=initial_noise.dtype,
        device=initial_noise.device,
    )
    try:
        inactive_default = torch.broadcast_to(inactive_default, initial_noise.shape)
    except RuntimeError as exc:
        raise ValueError(
            "action_default_value must be scalar or broadcastable to the "
            f"packed action shape {tuple(initial_noise.shape)}"
        ) from exc
    if not torch.isfinite(inactive_default).all():
        raise ValueError("action_default_value must be finite")
    return active_mask, inactive_default


def _constrain_inactive_action_dimensions(
    action_state: torch.Tensor,
    *,
    initial_noise: torch.Tensor,
    timestep: torch.Tensor | float,
    active_mask: Optional[torch.Tensor],
    inactive_default: Optional[torch.Tensor],
) -> torch.Tensor:
    """Keep inactive dimensions on the exact forward-flow training bridge."""
    if active_mask is None:
        return action_state
    forward_state = (
        (1.0 - timestep) * inactive_default + timestep * initial_noise
    )
    return torch.where(active_mask, action_state, forward_state)


class BagelConfig(PretrainedConfig):
    def __init__(
        self,
        visual_gen=True,
        visual_und=True,
        action_pred=True,
        llm_config=None,
        vit_config=None,
        vae_config=None,
        latent_patch_size=2,
        max_latent_size=32,
        max_action_lens=50,
        vit_max_num_patch_per_side=70,
        connector_act="gelu_pytorch_tanh",
        interpolate_pos=False,
        timestep_shift=1.0,
        action_noise_repeats=8,
        action_repeat_sampling="iid",  # Legacy checkpoints omit this training-only option.
        **kwargs
    ):
        super().__init__(**kwargs)
        self.visual_gen = visual_gen
        self.visual_und = visual_und
        self.action_pred = action_pred
        self.llm_config = llm_config
        self.vit_config = vit_config
        self.vae_config = vae_config
        self.latent_patch_size = latent_patch_size
        self.max_latent_size = max_latent_size
        self.vit_max_num_patch_per_side = vit_max_num_patch_per_side
        self.max_action_lens = max_action_lens
        self.connector_act = connector_act
        self.interpolate_pos = interpolate_pos
        self.timestep_shift = timestep_shift
        if isinstance(action_noise_repeats, bool) or not isinstance(action_noise_repeats, int) or action_noise_repeats < 1:
            raise ValueError("action_noise_repeats must be a positive integer")
        self.action_noise_repeats = action_noise_repeats
        validate_action_repeat_sampling(action_repeat_sampling, action_noise_repeats)
        self.action_repeat_sampling = action_repeat_sampling


class Bagel(PreTrainedModel):
    # FSDP buffer casts bypass RoPE's _apply guard.
    fsdp_buffer_dtype = torch.float32
    config_class = BagelConfig
    base_model_prefix = 'bagel'

    def __init__(self, language_model: Qwen2ForCausalLM, vit_model, config: BagelConfig, action_flow_sampler: Optional[ActionFlowSampler] = None):
        super().__init__(config)
        self.language_model = language_model
        self.hidden_size = config.llm_config.hidden_size
        self.use_moe = "Mo" in config.llm_config.layer_module
        self.use_act = config.llm_config.moe_act
        self.action_dim = config.llm_config.action_dim
        self.action_hidden_size = action_width(config.llm_config)
        self.action_adaln = getattr(config.llm_config, "action_adaln", True)
        self.timestep_shift = config.timestep_shift
        self.use_proprio = getattr(config.llm_config, "use_proprio", False)
        self.proprio_dim = getattr(config.llm_config, "proprio_dim", self.action_dim)
        self.use_intrinsic = getattr(config.llm_config, "use_intrinsic", False)
        self.intrinsic_dim = getattr(config.llm_config, "intrinsic_dim", 9)
        self.use_wrist_extrinsic = getattr(config.llm_config, "use_wrist_extrinsic", False)
        self.wrist_extrinsic_dim = getattr(config.llm_config, "wrist_extrinsic_dim", 9)
        self.use_wrist_intrinsic = getattr(config.llm_config, "use_wrist_intrinsic", False)
        self.wrist_intrinsic_dim = getattr(config.llm_config, "wrist_intrinsic_dim", 4)
        self.action_flow_sampler = action_flow_sampler
        if config.action_pred and action_flow_sampler is not None:
            validate_action_repeat_sampling(
                config.action_repeat_sampling, config.action_noise_repeats,
                action_flow_sampler.action_flow_sampling)

        self.num_heads = config.llm_config.num_attention_heads

        if config.visual_gen:
            self.latent_patch_size = config.latent_patch_size
            self.timestep_shift = config.timestep_shift
            self.latent_downsample = config.vae_config.downsample * config.latent_patch_size
            self.max_latent_size = config.max_latent_size
            self.latent_channel = config.vae_config.z_channels
            self.patch_latent_dim = self.latent_patch_size ** 2 * self.latent_channel
            self.time_embedder = TimestepEmbedder(self.hidden_size)
            self.vae2llm = nn.Linear(self.patch_latent_dim, self.hidden_size)
            self.llm2vae = nn.Linear(self.hidden_size, self.patch_latent_dim)
            self.latent_pos_embed = PositionEmbedding(self.max_latent_size, self.hidden_size)

        if config.visual_und:
            self.vit_model = vit_model
            self.vit_patch_size = config.vit_config.patch_size
            self.vit_max_num_patch_per_side = config.vit_max_num_patch_per_side
            self.vit_hidden_size = config.vit_config.hidden_size
            self.connector = MLPconnector(self.vit_hidden_size, self.hidden_size, config.connector_act)
            self.vit_pos_embed = PositionEmbedding(self.vit_max_num_patch_per_side, self.hidden_size)

        if config.action_pred:
            self.max_action_lens = config.max_action_lens
            self.act2llm = nn.Linear(self.action_dim, self.action_hidden_size)
            self.llm2act = nn.Linear(self.action_hidden_size, self.action_dim)
            self.action_time_input = ActionTimeEmbedding(self.action_hidden_size)
            self.action_pos_embed = PositionEmbedding1D(self.max_action_lens, self.action_hidden_size)
            if self.use_intrinsic:
                self.intrinsic2llm = nn.Linear(self.intrinsic_dim, self.action_hidden_size)
            if self.use_wrist_extrinsic:
                self.wrist_extrinsic2llm = nn.Linear(self.wrist_extrinsic_dim, self.action_hidden_size)
                self.wrist_extrinsic_side_embed = nn.Parameter(torch.zeros(2, self.action_hidden_size))
            if self.use_wrist_intrinsic:
                self.wrist_intrinsic2llm = nn.Linear(self.wrist_intrinsic_dim, self.action_hidden_size)
                self.wrist_intrinsic_side_embed = nn.Parameter(torch.zeros(2, self.action_hidden_size))
            if self.use_proprio:
                self.proprio2llm = nn.Linear(self.proprio_dim, self.action_hidden_size) # just for input

        if config.interpolate_pos:
            self.get_flattened_position_ids = get_flattened_position_ids_interpolate
        else:
            self.get_flattened_position_ids = get_flattened_position_ids_extrapolate

        self.config = config
        self._init_weights()

    @staticmethod
    def _embed_wrist_tokens(latent, sides, linear, side_embed, *, dtype, device):
        """Project optional wrist calibration tokens with FSDP/DDP-safe side embeddings."""
        if latent is None or latent.numel() == 0:
            empty_x = torch.empty((0, linear.in_features), dtype=dtype, device=device)
            empty_s = torch.empty((0, 2), dtype=dtype, device=device)
            return linear(empty_x) + empty_s @ side_embed.to(dtype=dtype)
        x = latent.to(device=device, dtype=dtype)
        s = F.one_hot(sides.to(device=device, dtype=torch.long), num_classes=2).to(dtype=dtype)
        return linear(x) + s @ side_embed.to(dtype=dtype)

    def embed_action(self, values, times, positions):
        hidden = self.act2llm(values)
        hidden = hidden + self.action_pos_embed(positions).to(hidden.dtype)
        if not self.action_adaln:
            hidden = hidden + self.action_time_input(times)
            condition = None
        else:
            rows = (times > 0).nonzero().flatten()
            selected_times = times.index_select(0, rows)
            # One sampled time is shared by every action in a chunk. Keep the
            # compact representation through all layer modulation projections.
            # Direct differentiable timestep inputs retain the ordinary path.
            if not times.requires_grad and os.environ.get("UAM_ACTION_COMPACT_TIME", "1") == "1":
                unique_times, inverse = torch.unique(selected_times, return_inverse=True)
                condition = ActionTimeCondition(self.action_time_input(unique_times), rows, inverse)
            else:
                condition = ActionTimeCondition(self.action_time_input(selected_times), rows)
        return pack_width(hidden, self.hidden_size), condition

    def _init_weights(self):
        if self.config.visual_gen:
            nn.init.constant_(self.llm2vae.weight, 0)
            nn.init.constant_(self.llm2vae.bias, 0)
        if self.config.action_pred:
            # nn.init.constant_(self.act2llm.weight, 0)
            # nn.init.constant_(self.act2llm.bias, 0)
            nn.init.constant_(self.llm2act.weight, 0)
            nn.init.constant_(self.llm2act.bias, 0)

    def forward(
        self,
        sequence_length: int,
        packed_text_ids: torch.LongTensor,
        packed_text_indexes: torch.LongTensor,
        sample_lens: List[int],
        packed_position_ids: torch.LongTensor,
        nested_attention_masks: List[torch.Tensor] = None,
        split_lens: List[int] = None,
        attn_modes: List[str] = None,
        # for visual understanding
        ce_loss_indexes: Optional[torch.BoolTensor] = None,
        packed_label_ids: Optional[torch.LongTensor] = None,
        packed_vit_tokens: Optional[torch.Tensor] = None,
        packed_vit_token_indexes: Optional[torch.LongTensor] = None,
        packed_vit_position_ids: Optional[torch.LongTensor] = None,
        vit_token_seqlens: Optional[torch.IntTensor] = None,
        # for visual generation
        padded_latent: Optional[torch.Tensor] = None,
        patchified_vae_latent_shapes: Optional[List[Tuple[int, int]]] = None,
        packed_latent_position_ids: Optional[torch.LongTensor] = None,
        packed_vae_token_indexes: Optional[torch.LongTensor] = None,
        packed_timesteps: Optional[torch.LongTensor] = None,
        mse_loss_indexes: Optional[torch.BoolTensor] = None,
        # for action prediction
        action_latent: Optional[torch.Tensor] = None,
        packed_action_position_ids: Optional[torch.LongTensor] = None,
        packed_action_indexes: Optional[torch.LongTensor] = None,
        packed_action_timesteps: Optional[torch.LongTensor] = None,
        action_loss_indexes: Optional[torch.BoolTensor] = None,
        action_loss_dim_mask: Optional[torch.Tensor] = None,
        # for camera intrinsic input
        intrinsic_latent: Optional[torch.Tensor] = None,
        packed_intrinsic_indexes: Optional[torch.LongTensor] = None,
        # for optional wrist camera calibration inputs (right=0, left=1)
        wrist_extrinsic_latent: Optional[torch.Tensor] = None,
        packed_wrist_extrinsic_indexes: Optional[torch.LongTensor] = None,
        packed_wrist_extrinsic_sides: Optional[torch.LongTensor] = None,
        wrist_intrinsic_latent: Optional[torch.Tensor] = None,
        packed_wrist_intrinsic_indexes: Optional[torch.LongTensor] = None,
        packed_wrist_intrinsic_sides: Optional[torch.LongTensor] = None,
        # for proprio input
        proprio_latent: Optional[torch.Tensor] = None,
        packed_proprio_indexes: Optional[torch.LongTensor] = None,
        # for noised image input
        noised_image_tensors_latent: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            sequence_length: length of sequence.
            packed_text_ids: 1-D int tensor, packed text token ids.
            packed_text_indexes: 1-D int tensor, packed text token indexes in sequence.
            sample_lens: A list of N ints, length of each sample in packed_sequence.
            nested_attention_masks: A list of N 2-D float tensor,  where 0.0 means attention and
                -inf means ignore.
            packed_position_ids: packed 1-D positions, an image has only one global position shared
                by all latent tokens.

            packed_vit_tokens: packed patchified image tokens for vit model.
            packed_vit_position_ids: 1-D int tensor, the position of each token for vit model.
            packed_vit_token_indexes: 1-D int tensor, packed vit token indexes in sequence.
            vit_token_seqlens: 1-D int tensor, the length of each image tokens for vit model.
            packed_label_ids: 1-D int tensor, packed label token ids.
            ce_loss_indexes: 1-D bool tensor, where to compute ce loss.

            padded_latent: padded latent from VAE encoder.
            patchified_vae_latent_shapes: A list of (h, w) tuples, patchfied latent shapes of each image.
            packed_latent_position_ids: 1-D int tensor, the position of each token for latent.
            packed_vae_token_indexes: 1-D int tensor, padded image token indexes in sequence.
            packed_timesteps: 1-D float tensor, flow timesteps. 0 indicates use clean image.
            mse_loss_indexes: 1-D bool tensor, where to compute mse loss.
        """
        packed_text_embedding = self.language_model.model.embed_tokens(packed_text_ids)
        packed_sequence = packed_text_embedding.new_zeros(size=(sequence_length, self.hidden_size))
        packed_sequence[packed_text_indexes] = packed_text_embedding

        needs_repeat = (self.training and self.config.action_pred and self.config.action_noise_repeats > 1
                        and action_loss_indexes is not None and action_loss_indexes.numel() > 0
                        and self.action_flow_sampler.action_flow_sampling != "no_flowmatching")
        if nested_attention_masks is None and needs_repeat:
            attention_mask = None  # Build the expanded sparse mask only once below.
        elif nested_attention_masks is None:
            sparse_mask = create_sparse_mask(sample_lens, split_lens, attn_modes, packed_text_embedding.device)
            seqlen = sum(sample_lens)
            block_mask = create_block_mask(
                sparse_mask, B=1, H=self.num_heads, Q_LEN=seqlen, KV_LEN=seqlen,
                device=packed_text_embedding.device, BLOCK_SIZE=128, _compile=True
            )
            attention_mask = block_mask
        else:
            attention_mask = nested_attention_masks

        # if self.config.visual_und and vit_token_seqlens is not None:
        if self.config.visual_und:
            cu_seqlens = torch.nn.functional.pad(torch.cumsum(vit_token_seqlens, dim=0), (1, 0))
            cu_seqlens = cu_seqlens.to(torch.int32)
            max_seqlen = torch.max(vit_token_seqlens).item()
            packed_vit_token_embed = self.vit_model(
                packed_pixel_values=packed_vit_tokens,
                packed_flattened_position_ids=packed_vit_position_ids,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
            )
            packed_vit_token_embed = self.connector(packed_vit_token_embed)
            vit_token_pos_emb = self.vit_pos_embed(packed_vit_position_ids)
            packed_vit_token_embed = packed_vit_token_embed + vit_token_pos_emb
            packed_sequence[packed_vit_token_indexes] = packed_vit_token_embed

        if self.config.visual_gen and packed_vae_token_indexes is not None:
            p = self.latent_patch_size
            packed_latent = []
            for latent, (h, w) in zip(padded_latent, patchified_vae_latent_shapes):
                latent = latent[:, :h * p, :w * p].reshape(self.latent_channel, h, p, w, p)
                latent = torch.einsum("chpwq->hwpqc", latent).reshape(-1, p * p * self.latent_channel)
                packed_latent.append(latent)
            packed_latent_clean = torch.cat(packed_latent, dim=0)

            # prepare initial noise
            noise = torch.randn_like(packed_latent_clean)
            packed_timesteps = torch.sigmoid(packed_timesteps)
            packed_timesteps = self.timestep_shift * packed_timesteps / (1 + (self.timestep_shift - 1) * packed_timesteps)

            # use the input noised_image_tensors_latent if provided
            if noised_image_tensors_latent is not None:
                # print("padded_latent.shape:", padded_latent.shape)
                # print("packed_latent.shape:", packed_latent_clean.shape)
                # print("noised_image_tensors_latent.shape:", noised_image_tensors_latent.shape)
                has_mse= (packed_timesteps > 0) & (packed_timesteps < 1)
                # 找到packed_timesteps中为1的index,标识vpp后额外拼的noise，需要被替换成frame0+randn
                extra_vpp_index = (packed_timesteps == 1)
                p = self.latent_patch_size
                packed_latent_noise = [] # only contain noise for index with has_mse
                for latent_noise, (h, w) in zip(noised_image_tensors_latent, patchified_vae_latent_shapes):
                    latent_noise = latent_noise[:, :h * p, :w * p].reshape(self.latent_channel, h, p, w, p)
                    latent_noise = torch.einsum("chpwq->hwpqc", latent_noise).reshape(-1, p * p * self.latent_channel)
                    packed_latent_noise.append(latent_noise)
                packed_latent_noise = torch.cat(packed_latent_noise, dim=0)
                packed_latent_noise += torch.randn_like(packed_latent_noise)
                noise[has_mse] = packed_latent_noise
                noise[extra_vpp_index] = packed_latent_noise
                assert noise.shape == packed_latent_clean.shape

            packed_noised_latent = (1 - packed_timesteps[:, None]) * packed_latent_clean + packed_timesteps[:, None] * noise
            packed_timestep_embeds = self.time_embedder(packed_timesteps)
            latent_token_pos_emb = self.latent_pos_embed(packed_latent_position_ids)
            packed_latent = self.vae2llm(packed_noised_latent) + packed_timestep_embeds + latent_token_pos_emb
            packed_sequence[packed_vae_token_indexes] = packed_latent

        has_action_tokens = (
            self.config.action_pred
            and action_latent is not None
            and packed_action_indexes is not None
        )
        action_time_embedding = None
        repeat_layout = None
        original_action_rows = None
        if has_action_tokens:
            raw_action_timesteps = packed_action_timesteps
            # packed_action_timesteps = torch.sigmoid(packed_action_timesteps)
            # packed_action_timesteps = self.timestep_shift * packed_action_timesteps / (1 + (self.timestep_shift - 1) * packed_action_timesteps)
            # encapsulate into ActionFlowSampler
            packed_action_timesteps = self.action_flow_sampler.process_timestep(timestep=packed_action_timesteps,timestep_shift=self.timestep_shift)
            if self.action_flow_sampler.action_flow_sampling=="no_flowmatching":
                packed_act_latent = torch.ones_like(action_latent) # use same action token for all sample
            else:
                action_noise = torch.randn_like(action_latent)
                packed_act_latent = (1 - packed_action_timesteps[:, None]) * action_latent + packed_action_timesteps[:, None] * action_noise
            if not needs_repeat:
                packed_act_embeds, action_time_embedding = self.embed_action(packed_act_latent, packed_action_timesteps, packed_action_position_ids)
                packed_sequence[packed_action_indexes] = packed_act_embeds
            if self.use_intrinsic:
                if intrinsic_latent is None or packed_intrinsic_indexes is None:
                    raise ValueError("Intrinsic tensors are required when use_intrinsic=True")
                packed_intrinsic_embeds = self.intrinsic2llm(intrinsic_latent)
                packed_sequence[packed_intrinsic_indexes] = pack_width(packed_intrinsic_embeds, self.hidden_size)
            if self.use_wrist_extrinsic:
                packed_wrist_extr_embeds = self._embed_wrist_tokens(
                    wrist_extrinsic_latent,
                    packed_wrist_extrinsic_sides,
                    self.wrist_extrinsic2llm,
                    self.wrist_extrinsic_side_embed,
                    dtype=packed_sequence.dtype,
                    device=packed_sequence.device,
                )
                if packed_wrist_extrinsic_indexes is not None and packed_wrist_extrinsic_indexes.numel() > 0:
                    packed_sequence[packed_wrist_extrinsic_indexes] = pack_width(packed_wrist_extr_embeds, self.hidden_size)
                else:
                    packed_sequence = packed_sequence + packed_wrist_extr_embeds.sum() * 0.0
            if self.use_wrist_intrinsic:
                packed_wrist_intr_embeds = self._embed_wrist_tokens(
                    wrist_intrinsic_latent,
                    packed_wrist_intrinsic_sides,
                    self.wrist_intrinsic2llm,
                    self.wrist_intrinsic_side_embed,
                    dtype=packed_sequence.dtype,
                    device=packed_sequence.device,
                )
                if packed_wrist_intrinsic_indexes is not None and packed_wrist_intrinsic_indexes.numel() > 0:
                    packed_sequence[packed_wrist_intrinsic_indexes] = pack_width(packed_wrist_intr_embeds, self.hidden_size)
                else:
                    packed_sequence = packed_sequence + packed_wrist_intr_embeds.sum() * 0.0
            if self.use_proprio:
                packed_proprio_embeds = self.proprio2llm(proprio_latent)
                packed_sequence[packed_proprio_indexes] = pack_width(packed_proprio_embeds, self.hidden_size)

        extra_inputs = {}
        if self.use_moe:
            packed_und_token_indexes = packed_text_indexes
            if packed_vit_token_indexes is not None:
                packed_und_token_indexes=torch.cat([packed_text_indexes, packed_vit_token_indexes], dim=0)
            extra_inputs.update(
                packed_und_token_indexes=packed_und_token_indexes,
                packed_gen_token_indexes=packed_vae_token_indexes,
            )
            if has_action_tokens:
                extra_inputs.update(
                    packed_act_token_indexes=packed_action_indexes,
                )
            if (self.use_proprio or self.use_intrinsic or self.use_wrist_extrinsic or self.use_wrist_intrinsic) and has_action_tokens:
                action_condition_indexes = []
                if self.use_intrinsic:
                    action_condition_indexes.append(packed_intrinsic_indexes)
                if self.use_wrist_extrinsic and packed_wrist_extrinsic_indexes is not None and packed_wrist_extrinsic_indexes.numel() > 0:
                    action_condition_indexes.append(packed_wrist_extrinsic_indexes)
                if self.use_wrist_intrinsic and packed_wrist_intrinsic_indexes is not None and packed_wrist_intrinsic_indexes.numel() > 0:
                    action_condition_indexes.append(packed_wrist_intrinsic_indexes)
                if self.use_proprio:
                    action_condition_indexes.append(packed_proprio_indexes)
                if action_condition_indexes:
                    extra_inputs.update(
                        packed_proprio_token_indexes=torch.cat(action_condition_indexes),
                    )

        if (self.training and has_action_tokens and action_loss_indexes is not None
                and action_loss_indexes.numel() and self.config.action_noise_repeats > 1
                and self.action_flow_sampler.action_flow_sampling != "no_flowmatching"):
            repeat_layout = ActionRepeatLayout.build(sequence_length, sample_lens,
                action_loss_indexes, nested_attention_masks, split_lens, attn_modes,
                self.config.action_noise_repeats)
            original_action_rows = action_latent.shape[0]
            original_valid = packed_action_timesteps > 0
            original_loss_rows = original_valid.nonzero().flatten()
            packed_action_indexes, repeat_rows, raw_times, action_noise = repeat_action_inputs(
                repeat_layout, packed_action_indexes, packed_action_position_ids,
                raw_action_timesteps, action_noise, self.action_flow_sampler,
                sampling=self.config.action_repeat_sampling)
            packed_action_timesteps = self.action_flow_sampler.process_timestep(raw_times, self.timestep_shift)
            action_latent = action_latent[repeat_rows]
            packed_action_position_ids = packed_action_position_ids[repeat_rows]
            packed_act_latent = (1-packed_action_timesteps[:, None])*action_latent + packed_action_timesteps[:, None]*action_noise
            packed_sequence = packed_sequence.index_select(0, repeat_layout.mapping)
            embedded, action_time_embedding = self.embed_action(packed_act_latent, packed_action_timesteps, packed_action_position_ids)
            packed_sequence[packed_action_indexes] = embedded.to(packed_sequence.dtype)
            for key in list(extra_inputs):
                if key.endswith("token_indexes"):
                    extra_inputs[key] = repeat_layout.indexes(extra_inputs[key])[0]
            extra_inputs["packed_act_token_indexes"] = packed_action_indexes
            action_loss_indexes = repeat_layout.indexes(action_loss_indexes)[0]
            if action_loss_dim_mask is not None:
                action_loss_dim_mask = action_loss_dim_mask[repeat_rows]
            if mse_loss_indexes is not None:
                mse_loss_indexes = repeat_layout.first[mse_loss_indexes]
            if ce_loss_indexes is not None:
                ce_loss_indexes = repeat_layout.first[ce_loss_indexes]
            sample_lens, attention_mask = repeat_layout.sample_lens, repeat_layout.masks
        if has_action_tokens:
            extra_inputs["action_time_embedding"] = action_time_embedding
        if repeat_layout is not None:
            extra_inputs["action_repeat_layout"] = repeat_layout

        last_hidden_state = self.language_model(
            packed_sequence=packed_sequence,
            sample_lens=sample_lens,
            attention_mask=attention_mask,
            packed_position_ids=packed_position_ids,
            **extra_inputs,
        )

        mse = None
        image_logging_outputs = {
            "noise": None,
            "noised_latent": None,
            "target_image_latent": None,
            "pred_image_latent": None,
            "time_steps": None,
        }
        if self.config.visual_gen and packed_vae_token_indexes is not None:
            packed_mse_preds = self.llm2vae(last_hidden_state[mse_loss_indexes])
            target = noise - packed_latent_clean # NOTE: v_t=dx_t/dt=x_1-x_0, pointing from data to noise
            has_mse=(packed_timesteps > 0) & (packed_timesteps < 1) # if packed_timesteps is 1, it means the time is setted to 1,and not sampled so no mse loss
            mse = (packed_mse_preds - target[has_mse]) ** 2
            image_logging_outputs.update(
                noise=noise[has_mse].detach(),
                noised_latent=packed_noised_latent[has_mse].detach(),
                target_image_latent=packed_latent_clean[has_mse].detach(),
                pred_image_latent=(noise[has_mse] - packed_mse_preds).detach(),
                time_steps=packed_timesteps[has_mse].detach(),
            )

        ce = None
        if ce_loss_indexes is not None:
            packed_ce_preds = self.language_model.lm_head(last_hidden_state[ce_loss_indexes])
            ce = F.cross_entropy(packed_ce_preds, packed_label_ids, reduction="none")

        act_mse = None
        acc_gripper_act=None
        if has_action_tokens and action_loss_indexes is not None:
            packed_act_mse_preds = self.llm2act(last_hidden_state[action_loss_indexes][..., :self.action_hidden_size])
            if self.action_flow_sampler.action_flow_sampling=="no_flowmatching":
                act_mse = torch.nn.functional.huber_loss(packed_act_mse_preds, action_latent, reduction="none")
                if action_loss_dim_mask is not None:
                    act_mse = act_mse * action_loss_dim_mask
                    valid_dims = torch.nonzero(action_loss_dim_mask.sum(dim=0) > 0, as_tuple=False).flatten()
                    gripper_dim = int(valid_dims[-1].item()) if valid_dims.numel() > 0 else -1
                else:
                    gripper_dim = -1
                gripper_action_preds = (packed_act_mse_preds[..., gripper_dim] > 0.5).float()
                gripper_action_targets = (action_latent[..., gripper_dim] > 0.5).float()
                acc_gripper_act = torch.eq(gripper_action_preds, gripper_action_targets).float()
            else:
                act_target = action_noise.float() - action_latent.float()
                has_act_mse = packed_action_timesteps > 0
                act_mse = (packed_act_mse_preds.float() - act_target[has_act_mse].float()) ** 2
                if action_loss_dim_mask is not None:
                    act_mse = act_mse * action_loss_dim_mask[has_act_mse]

        if repeat_layout is not None and act_mse is not None:
            act_mse = average_repeated_loss(act_mse, repeat_rows[packed_action_timesteps > 0], original_action_rows, repeat_layout.repeats)[original_loss_rows]

        return dict(
            loss_anchor=last_hidden_state.sum() * 0.0,
            mse=mse,
            ce=ce,
            act_mse=act_mse,
            acc_gripper_act=acc_gripper_act,
            text_ids=packed_text_ids.detach(),
            **image_logging_outputs,
        )

    def prepare_prompts(self, curr_kvlens, curr_rope, prompts, tokenizer, new_token_ids):
        packed_text_ids = list()
        packed_text_position_ids = list()
        text_token_lens = list()
        packed_text_indexes = list()
        packed_key_value_indexes = list()

        curr = 0
        newlens, new_rope = list(), list()
        for prompt, curr_kvlen, curr_position_id in zip(prompts, curr_kvlens, curr_rope):
            packed_key_value_indexes.extend(range(curr, curr + curr_kvlen))
            curr += curr_kvlen

            text_ids = tokenizer.encode(prompt)
            text_ids = [new_token_ids['bos_token_id']] + text_ids + [new_token_ids['eos_token_id']]
            text_token_lens.append(len(text_ids))
            packed_text_ids.extend(text_ids)
            packed_text_position_ids.extend(range(curr_position_id, curr_position_id + len(text_ids)))
            packed_text_indexes.extend(range(curr, curr + len(text_ids)))
            newlens.append(curr_kvlen + len(text_ids))
            new_rope.append(curr_position_id + len(text_ids))
            curr += len(text_ids)

        generation_input = {
            "text_token_lens": torch.tensor(text_token_lens, dtype=torch.int),
            "packed_text_ids": torch.tensor(packed_text_ids, dtype=torch.long),
            "packed_text_position_ids": torch.tensor(packed_text_position_ids, dtype=torch.long),
            "packed_text_indexes": torch.tensor(packed_text_indexes, dtype=torch.long),
            "packed_key_value_indexes": torch.tensor(packed_key_value_indexes, dtype=torch.long),
            "key_values_lens": torch.tensor(curr_kvlens, dtype=torch.int),
        }

        return generation_input, newlens, new_rope

    @torch.no_grad
    def forward_cache_update_text(
        self,
        past_key_values: NaiveCache,
        packed_text_ids: torch.IntTensor,
        packed_text_position_ids: torch.LongTensor,
        text_token_lens: torch.LongTensor,
        packed_text_indexes: torch.LongTensor,
        packed_key_value_indexes: torch.LongTensor,
        key_values_lens: torch.IntTensor,
    ):
        packed_text_embedding = self.language_model.model.embed_tokens(packed_text_ids)

        extra_inputs = {}
        if self.use_moe:
            extra_inputs = {"mode": "und"}

        output = self.language_model.forward_inference(
            packed_query_sequence=packed_text_embedding,
            query_lens=text_token_lens,
            packed_query_position_ids=packed_text_position_ids,
            packed_query_indexes=packed_text_indexes,
            past_key_values=past_key_values,
            packed_key_value_indexes=packed_key_value_indexes,
            key_values_lens=key_values_lens,
            update_past_key_values=True,
            is_causal=True,
            **extra_inputs,
        )
        past_key_values = output.past_key_values

        return past_key_values

    def prepare_vit_images(self, curr_kvlens, curr_rope, images, transforms, new_token_ids):
        packed_vit_token_indexes = list()
        vit_token_seqlens, packed_vit_tokens, packed_vit_position_ids = list(), list(), list()
        packed_text_ids, packed_text_indexes = list(), list()
        packed_seqlens, packed_position_ids, packed_indexes = list(), list(), list()
        packed_key_value_indexes = list()

        _curr = curr = 0
        newlens, new_rope = list(), list()
        for image, curr_kvlen, curr_position_id in zip(images, curr_kvlens, curr_rope):
            packed_key_value_indexes.extend(range(curr, curr + curr_kvlen))
            curr += curr_kvlen

            packed_text_ids.append(new_token_ids['start_of_image'])
            packed_text_indexes.append(_curr)
            packed_indexes.append(curr)
            curr += 1
            _curr += 1

            image_tensor = transforms(image)
            vit_position_ids = self.get_flattened_position_ids(
                image_tensor.size(1), image_tensor.size(2),
                self.vit_patch_size,
                max_num_patches_per_side=self.vit_max_num_patch_per_side
            )
            vit_tokens = patchify(image_tensor, self.vit_patch_size)
            packed_vit_tokens.append(vit_tokens)
            num_img_tokens = vit_tokens.shape[0]
            packed_vit_position_ids.append(vit_position_ids)
            vit_token_seqlens.append(num_img_tokens)
            packed_vit_token_indexes.extend(range(_curr, _curr + num_img_tokens))
            packed_indexes.extend(range(curr, curr + num_img_tokens))
            curr += num_img_tokens
            _curr += num_img_tokens

            packed_text_ids.append(new_token_ids['end_of_image'])
            packed_text_indexes.append(_curr)
            packed_indexes.append(curr)
            curr += 1
            _curr += 1

            packed_position_ids.extend([curr_position_id] * (num_img_tokens + 2))
            packed_seqlens.append(num_img_tokens + 2)
            newlens.append(curr_kvlen + num_img_tokens + 2)
            new_rope.append(curr_position_id + 1)

        generation_input = {
            "packed_text_ids": torch.tensor(packed_text_ids, dtype=torch.long),
            "packed_text_indexes": torch.tensor(packed_text_indexes, dtype=torch.long),
            "vit_token_seqlens": torch.tensor(vit_token_seqlens, dtype=torch.int),
            "packed_vit_tokens": torch.cat(packed_vit_tokens, dim=0),
            "packed_vit_position_ids": torch.cat(packed_vit_position_ids, dim=0),
            "packed_vit_token_indexes": torch.tensor(packed_vit_token_indexes, dtype=torch.long),
            "packed_position_ids": torch.tensor(packed_position_ids, dtype=torch.long),
            "packed_seqlens": torch.tensor(packed_seqlens, dtype=torch.int),
            "packed_indexes": torch.tensor(packed_indexes, dtype=torch.long),
            "packed_key_value_indexes": torch.tensor(packed_key_value_indexes, dtype=torch.long),
            "key_values_lens": torch.tensor(curr_kvlens, dtype=torch.int),
        }

        return generation_input, newlens, new_rope

    @torch.no_grad
    def forward_cache_update_vit(
        self,
        past_key_values: NaiveCache,
        packed_text_ids: torch.LongTensor,
        packed_text_indexes: torch.LongTensor,
        packed_vit_tokens: torch.Tensor,
        packed_vit_token_indexes: torch.LongTensor,
        packed_vit_position_ids: torch.LongTensor,
        vit_token_seqlens: torch.IntTensor,
        packed_position_ids: torch.LongTensor,
        packed_seqlens: torch.IntTensor,
        packed_indexes: torch.LongTensor,
        packed_key_value_indexes: torch.LongTensor,
        key_values_lens: torch.IntTensor,
    ):
        packed_text_embedding = self.language_model.model.embed_tokens(packed_text_ids)
        packed_sequence = packed_text_embedding.new_zeros((sum(packed_seqlens), self.hidden_size))
        packed_sequence[packed_text_indexes] = packed_text_embedding

        cu_seqlens = torch.nn.functional.pad(torch.cumsum(vit_token_seqlens, dim=0), (1, 0))
        cu_seqlens = cu_seqlens.to(torch.int32)
        max_seqlen = torch.max(vit_token_seqlens).item()
        packed_vit_token_embed = self.vit_model(
            packed_pixel_values=packed_vit_tokens,
            packed_flattened_position_ids=packed_vit_position_ids,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )
        packed_vit_token_embed = self.connector(packed_vit_token_embed)
        pos_emb = self.vit_pos_embed(packed_vit_position_ids)
        packed_vit_token_embed = packed_vit_token_embed + pos_emb
        if packed_vit_token_embed.dtype != packed_sequence.dtype:
            packed_vit_token_embed = packed_vit_token_embed.to(packed_sequence.dtype)
        packed_sequence[packed_vit_token_indexes] = packed_vit_token_embed

        extra_inputs = {}
        if self.use_moe:
            extra_inputs = {"mode": "und"}

        output = self.language_model.forward_inference(
            packed_query_sequence=packed_sequence,
            query_lens=packed_seqlens,
            packed_query_position_ids=packed_position_ids,
            packed_query_indexes=packed_indexes,
            past_key_values=past_key_values,
            packed_key_value_indexes=packed_key_value_indexes,
            key_values_lens=key_values_lens,
            update_past_key_values=True,
            is_causal=False,
            **extra_inputs,
        )
        past_key_values = output.past_key_values

        return past_key_values

    def prepare_vae_images(self, curr_kvlens, curr_rope, images, transforms, new_token_ids, timestep=0):
        patchified_vae_latent_shapes, packed_vae_position_ids = list(), list()
        packed_vae_token_indexes = list()
        packed_text_ids, packed_text_indexes = list(), list()
        packed_seqlens, packed_position_ids, packed_indexes = list(), list(), list()
        packed_key_value_indexes = list()

        _curr = curr = 0
        vae_image_tensors = list()
        newlens, new_rope = list(), list()
        for image, curr_kvlen, curr_position_id in zip(images, curr_kvlens, curr_rope):
            packed_key_value_indexes.extend(range(curr, curr + curr_kvlen))
            curr += curr_kvlen

            packed_text_ids.append(new_token_ids['start_of_image'])
            packed_text_indexes.append(_curr)
            packed_indexes.append(curr)
            curr += 1
            _curr += 1

            image_tensor = transforms(image)
            vae_image_tensors.append(image_tensor)
            vae_posiiton_ids = self.get_flattened_position_ids(
                image_tensor.size(1), image_tensor.size(2),
                self.latent_downsample,
                max_num_patches_per_side=self.max_latent_size
            )
            packed_vae_position_ids.append(vae_posiiton_ids)
            H, W = image_tensor.shape[1:]
            h = H // self.latent_downsample
            w = W // self.latent_downsample
            patchified_vae_latent_shapes.append((h, w))

            num_img_tokens = w * h
            packed_vae_token_indexes.extend(range(_curr, _curr + num_img_tokens))
            packed_indexes.extend(range(curr, curr + num_img_tokens))
            curr += num_img_tokens
            _curr += num_img_tokens

            packed_text_ids.append(new_token_ids['end_of_image'])
            packed_text_indexes.append(_curr)
            packed_indexes.append(curr)
            curr += 1
            _curr += 1

            packed_position_ids.extend([curr_position_id] * (num_img_tokens + 2))
            packed_seqlens.append(num_img_tokens + 2)
            newlens.append(curr_kvlen + num_img_tokens + 2)
            new_rope.append(curr_position_id + 1)

        image_sizes = [item.shape for item in vae_image_tensors]
        max_image_size = [max(item) for item in list(zip(*image_sizes))]
        padded_images = torch.zeros(size=(len(vae_image_tensors), *max_image_size))
        for i, image_tensor in enumerate(vae_image_tensors):
            padded_images[i, :, :image_tensor.shape[1], :image_tensor.shape[2]] = image_tensor

        generation_input = {
            "padded_images": padded_images,
            "patchified_vae_latent_shapes": patchified_vae_latent_shapes,
            "packed_vae_position_ids": torch.cat(packed_vae_position_ids, dim=0),
            "packed_timesteps": torch.tensor([timestep]),
            "packed_vae_token_indexes": torch.tensor(packed_vae_token_indexes, dtype=torch.long),
            "packed_text_ids": torch.tensor(packed_text_ids, dtype=torch.long),
            "packed_text_indexes": torch.tensor(packed_text_indexes, dtype=torch.long),
            "packed_position_ids": torch.tensor(packed_position_ids, dtype=torch.long),
            "packed_seqlens": torch.tensor(packed_seqlens, dtype=torch.int),
            "packed_indexes": torch.tensor(packed_indexes, dtype=torch.long),
            "packed_key_value_indexes": torch.tensor(packed_key_value_indexes, dtype=torch.long),
            "key_values_lens": torch.tensor(curr_kvlens, dtype=torch.int),
        }

        return generation_input, newlens, new_rope

    @torch.no_grad
    def forward_cache_update_vae(
        self,
        vae_model,
        past_key_values: NaiveCache,
        padded_images: torch.Tensor,
        patchified_vae_latent_shapes: List,
        packed_vae_position_ids: torch.LongTensor,
        packed_timesteps: torch.Tensor,
        packed_vae_token_indexes: torch.LongTensor,
        packed_text_ids: torch.LongTensor,
        packed_text_indexes: torch.LongTensor,
        packed_position_ids: torch.LongTensor,
        packed_seqlens: torch.IntTensor,
        packed_indexes: torch.LongTensor,
        key_values_lens: torch.IntTensor,
        packed_key_value_indexes: torch.Tensor,
        need_vae_type: str = "clean",
        packed_latent_noise: Optional[torch.Tensor] = None,
        return_packed_latent_noise: bool = False,
    ):
        packed_text_embedding = self.language_model.model.embed_tokens(packed_text_ids)
        packed_sequence = packed_text_embedding.new_zeros((sum(packed_seqlens), self.hidden_size))
        packed_sequence[packed_text_indexes] = packed_text_embedding

        p = self.latent_patch_size
        if need_vae_type == "pure_noise":
            assert packed_timesteps.item() == 1.0
            total_patches = sum(int(h) * int(w) for h, w in patchified_vae_latent_shapes)
            latent_dim = p * p * self.latent_channel
            if packed_latent_noise is None:
                packed_latent_noise = torch.randn(
                    (total_patches, latent_dim),
                    device=packed_sequence.device,
                    dtype=torch.float32,
                )
            elif packed_latent_noise.shape != (total_patches, latent_dim):
                raise ValueError(
                    "packed_latent_noise shape must match the packed VAE latent: "
                    f"{tuple(packed_latent_noise.shape)} != {(total_patches, latent_dim)}"
                )
            else:
                packed_latent_noise = packed_latent_noise.to(
                    device=packed_sequence.device, dtype=torch.float32
                )
            packed_latent = packed_latent_noise
        else:
            params_fn = getattr(vae_model, "parameters", None)
            if callable(params_fn):
                vae_param = next(params_fn())
                padded_images = padded_images.to(device=vae_param.device, dtype=vae_param.dtype)
            padded_latent = vae_model.encode(padded_images).to(device=packed_sequence.device)
            packed_latent = list()
            for latent, (h, w) in zip(padded_latent, patchified_vae_latent_shapes):
                latent = latent[:, :h * p, :w * p].reshape(self.latent_channel, h, p, w, p)
                latent = torch.einsum("chpwq->hwpqc", latent).reshape(-1, p * p * self.latent_channel)
                packed_latent.append(latent)
            packed_latent = torch.cat(packed_latent, dim=0)
            if need_vae_type == "clean":
                if packed_latent_noise is not None:
                    raise ValueError("packed_latent_noise is only valid for pure_noise VAE inputs")
                assert packed_timesteps.item() == 0.0
            elif need_vae_type == "frame1":
                if packed_latent_noise is not None:
                    raise ValueError("packed_latent_noise is only valid for pure_noise VAE inputs")
                assert packed_timesteps.item() == 1.0
                packed_latent = packed_latent + torch.randn_like(packed_latent)
            else:
                raise ValueError(f"Unknown need_vae_type: {need_vae_type}")

        packed_pos_embed = self.latent_pos_embed(packed_vae_position_ids)
        packed_timestep_embeds = self.time_embedder(packed_timesteps)
        packed_latent = self.vae2llm(packed_latent) + packed_timestep_embeds + packed_pos_embed
        if packed_latent.dtype != packed_sequence.dtype:
            packed_latent = packed_latent.to(packed_sequence.dtype)
        # print(len(packed_sequence),packed_sequence.shape) # 10，3584
        # print(packed_vae_token_indexes.shape)
        # print(packed_vae_token_indexes)
        packed_sequence[packed_vae_token_indexes] = packed_latent

        extra_inputs = {}
        if self.use_moe:
            extra_inputs = {
                "mode": "gen",
                "packed_vae_token_indexes": packed_vae_token_indexes,
                "packed_text_indexes": packed_text_indexes
            }

        output = self.language_model.forward_inference(
            packed_query_sequence=packed_sequence,
            query_lens=packed_seqlens,
            packed_query_position_ids=packed_position_ids,
            packed_query_indexes=packed_indexes,
            past_key_values=past_key_values,
            key_values_lens=key_values_lens,
            packed_key_value_indexes=packed_key_value_indexes,
            update_past_key_values=True,
            is_causal=False,
            **extra_inputs,
        )
        past_key_values = output.past_key_values

        if return_packed_latent_noise:
            if need_vae_type != "pure_noise":
                raise ValueError(
                    "return_packed_latent_noise is only valid for pure_noise VAE inputs"
                )
            return past_key_values, packed_latent_noise
        return past_key_values

    def prepare_vae_latent(self, curr_kvlens, curr_rope, image_sizes, new_token_ids, image_noises=[None],transforms=None,vae_model=None):
        packed_text_ids, packed_text_indexes = list(), list()
        packed_vae_position_ids, packed_vae_token_indexes, packed_init_noises = list(), list(), list()
        packed_position_ids, packed_seqlens, packed_indexes = list(), list(), list()
        packed_key_value_indexes = list()

        query_curr = curr = 0
        for (H, W), curr_kvlen, curr_position_id, image_noise in zip(image_sizes, curr_kvlens, curr_rope, image_noises):
            packed_key_value_indexes.extend(range(curr, curr + curr_kvlen))
            curr += curr_kvlen

            packed_text_ids.append(new_token_ids['start_of_image'])
            packed_text_indexes.append(query_curr)
            packed_indexes.append(curr)
            curr += 1
            query_curr += 1

            vae_posiiton_ids = self.get_flattened_position_ids(
                H, W,
                self.latent_downsample,
                max_num_patches_per_side=self.max_latent_size
            )
            packed_vae_position_ids.append(vae_posiiton_ids)
            h, w = H // self.latent_downsample, W // self.latent_downsample
            num_image_tokens = h * w
            if image_noise is not None:
                if isinstance(image_noise, list):
                    latent_tmp=[]
                    for img in image_noise:
                        image_tensor = transforms(img)
                        assert H==image_tensor.size(1) and W==image_tensor.size(2)
                        latent = vae_model.encode(image_tensor.unsqueeze(0))

                        p = self.latent_patch_size

                        latent = latent[:, :h * p, :w * p].reshape(self.latent_channel, h, p, w, p)
                        latent = torch.einsum("chpwq->hwpqc", latent).reshape(-1, p * p * self.latent_channel) # 256, 64
                        latent_tmp.append(latent)
                    assert len(latent_tmp)==2
                    t_tmp = 1
                    print(f"using {t_tmp} to init noise")
                    packed_init_noises.append(t_tmp*latent_tmp[0]+(1-t_tmp)*latent_tmp[1])
                else:
                    image_tensor = transforms(image_noise)
                    assert H==image_tensor.size(1) and W==image_tensor.size(2)
                    latent = vae_model.encode(image_tensor.unsqueeze(0))

                    p = self.latent_patch_size

                    latent = latent[:, :h * p, :w * p].reshape(self.latent_channel, h, p, w, p)
                    latent = torch.einsum("chpwq->hwpqc", latent).reshape(-1, p * p * self.latent_channel) # 256, 64
                    packed_init_noises.append(latent + torch.randn_like(latent))
            else:
                packed_init_noises.append(
                    torch.randn(num_image_tokens, self.latent_channel * self.latent_patch_size ** 2)
                )
                # print(packed_init_noises[-1].shape) # 256, 64
            packed_vae_token_indexes.extend(range(query_curr, query_curr + num_image_tokens))
            packed_indexes.extend(range(curr, curr + num_image_tokens))
            curr += num_image_tokens
            query_curr += num_image_tokens

            packed_text_ids.append(new_token_ids['end_of_image'])
            packed_text_indexes.append(query_curr)
            packed_indexes.append(curr)
            curr += 1
            query_curr += 1

            packed_position_ids.extend([curr_position_id] * (num_image_tokens + 2))
            packed_seqlens.append(num_image_tokens + 2)

        generation_input = {
            "packed_text_ids": torch.tensor(packed_text_ids, dtype=torch.long),
            "packed_text_indexes": torch.tensor(packed_text_indexes, dtype=torch.long),
            "packed_init_noises": torch.cat(packed_init_noises, dim=0),
            "packed_vae_position_ids": torch.cat(packed_vae_position_ids, dim=0),
            "packed_vae_token_indexes": torch.tensor(packed_vae_token_indexes, dtype=torch.long),
            "packed_seqlens": torch.tensor(packed_seqlens, dtype=torch.int),
            "packed_position_ids": torch.tensor(packed_position_ids, dtype=torch.long),
            "key_values_lens": torch.tensor(curr_kvlens, dtype=torch.int),
            "packed_indexes": torch.tensor(packed_indexes, dtype=torch.long),
            "packed_key_value_indexes": torch.tensor(packed_key_value_indexes, dtype=torch.long),
        }

        return generation_input

    def prepare_vae_latent_cfg(self, curr_kvlens, curr_rope, image_sizes):
        packed_position_ids, packed_indexes, packed_key_value_indexes = list(), list(), list()

        query_curr = curr = 0
        for (H, W), curr_kvlen, curr_position_id in zip(image_sizes, curr_kvlens, curr_rope):
            packed_key_value_indexes.extend(range(curr, curr + curr_kvlen))
            curr += curr_kvlen

            packed_indexes.append(curr)
            curr += 1
            query_curr += 1

            h, w = H // self.latent_downsample, W // self.latent_downsample
            num_image_tokens = h * w
            packed_indexes.extend(range(curr, curr + num_image_tokens))
            curr += num_image_tokens
            query_curr += num_image_tokens

            packed_indexes.append(curr)
            curr += 1
            query_curr += 1

            packed_position_ids.extend([curr_position_id] * (num_image_tokens + 2))

        generation_input = {
            "cfg_packed_position_ids": torch.tensor(packed_position_ids, dtype=torch.long),
            "cfg_key_values_lens": torch.tensor(curr_kvlens, dtype=torch.int),
            "cfg_packed_query_indexes": torch.tensor(packed_indexes, dtype=torch.long),
            "cfg_packed_key_value_indexes": torch.tensor(packed_key_value_indexes, dtype=torch.long),
        }

        return generation_input

    @torch.no_grad
    def generate_image(
        self,
        packed_text_ids: torch.LongTensor,
        packed_text_indexes: torch.LongTensor,
        packed_init_noises: torch.Tensor,
        packed_vae_position_ids: torch.LongTensor,
        packed_vae_token_indexes: torch.LongTensor,
        packed_seqlens: torch.IntTensor,
        packed_position_ids: torch.LongTensor,
        packed_indexes: torch.LongTensor,
        past_key_values: NaiveCache,
        key_values_lens: torch.IntTensor,
        packed_key_value_indexes: torch.LongTensor,
        num_timesteps: int = 24,
        timestep_shift: float = 1.0,
        cfg_renorm_min: float = 0.0,
        cfg_renorm_type: str = "global",
        cfg_interval: Optional[Tuple[float, float]] = [0, 1],
        # cfg_text
        cfg_text_scale: float = 1.0,
        cfg_text_packed_query_indexes: Optional[torch.LongTensor] = None,
        cfg_text_packed_position_ids: Optional[torch.LongTensor] = None,
        cfg_text_past_key_values: Optional[NaiveCache] = None,
        cfg_text_key_values_lens: Optional[torch.IntTensor] = None,
        cfg_text_packed_key_value_indexes: Optional[torch.LongTensor] = None,
        # cfg_img
        cfg_img_scale: float = 1.0,
        cfg_img_packed_query_indexes: Optional[torch.LongTensor] = None,
        cfg_img_packed_position_ids: Optional[torch.LongTensor] = None,
        cfg_img_past_key_values: Optional[NaiveCache] = None,
        cfg_img_key_values_lens: Optional[torch.IntTensor] = None,
        cfg_img_packed_key_value_indexes: Optional[torch.LongTensor] = None,
        cfg_type: str = "parallel",
        show_tqdm: bool = True,
    ):
        x_t = packed_init_noises

        timesteps = torch.linspace(1, 0, num_timesteps, device=x_t.device)
        timesteps = timestep_shift * timesteps / (1 + (timestep_shift - 1) * timesteps)
        dts =  timesteps[:-1] - timesteps[1:]
        timesteps = timesteps[:-1]
        timesteps_cpu = timesteps.cpu().tolist()
        if show_tqdm:
            pbar = tqdm(enumerate(timesteps_cpu), total=len(timesteps_cpu))
        else:
            pbar = enumerate(timesteps_cpu)

        for i, t in pbar:
            timestep = torch.full((x_t.shape[0],), t, device=x_t.device, dtype=timesteps.dtype)
            if t > cfg_interval[0] and t <= cfg_interval[1]:
                cfg_text_scale_ = cfg_text_scale
                cfg_img_scale_ = cfg_img_scale
            else:
                cfg_text_scale_ = 1.0
                cfg_img_scale_ = 1.0
            v_t = self._forward_flow(
                x_t=x_t,
                timestep=timestep,
                packed_vae_token_indexes=packed_vae_token_indexes,
                packed_vae_position_ids=packed_vae_position_ids,
                packed_text_ids=packed_text_ids,
                packed_text_indexes=packed_text_indexes,
                packed_position_ids=packed_position_ids,
                packed_indexes=packed_indexes,
                packed_seqlens=packed_seqlens,
                key_values_lens=key_values_lens,
                past_key_values=past_key_values,
                packed_key_value_indexes=packed_key_value_indexes,
                cfg_renorm_min=cfg_renorm_min,
                cfg_renorm_type=cfg_renorm_type,
                # cfg_text
                cfg_text_scale=cfg_text_scale_,
                cfg_text_packed_position_ids=cfg_text_packed_position_ids,
                cfg_text_packed_query_indexes=cfg_text_packed_query_indexes,
                cfg_text_key_values_lens=cfg_text_key_values_lens,
                cfg_text_past_key_values=cfg_text_past_key_values,
                cfg_text_packed_key_value_indexes=cfg_text_packed_key_value_indexes,
                # cfg_img
                cfg_img_scale=cfg_img_scale_,
                cfg_img_packed_position_ids=cfg_img_packed_position_ids,
                cfg_img_packed_query_indexes=cfg_img_packed_query_indexes,
                cfg_img_key_values_lens=cfg_img_key_values_lens,
                cfg_img_past_key_values=cfg_img_past_key_values,
                cfg_img_packed_key_value_indexes=cfg_img_packed_key_value_indexes,
                cfg_type=cfg_type,
            )

            x_t = x_t - v_t.to(x_t.device) * dts[i] # velocity pointing from data to noise

        unpacked_latent = x_t.split((packed_seqlens - 2).tolist())
        return unpacked_latent

    @torch.no_grad
    def _forward_flow(
        self,
        x_t: torch.Tensor,
        timestep: torch.LongTensor,
        packed_vae_token_indexes: torch.LongTensor,
        packed_vae_position_ids: torch.LongTensor,
        packed_text_ids: torch.LongTensor,
        packed_text_indexes: torch.LongTensor,
        packed_indexes: torch.LongTensor,
        packed_position_ids: torch.LongTensor,
        packed_seqlens: torch.IntTensor,
        key_values_lens: torch.IntTensor,
        past_key_values: NaiveCache,
        packed_key_value_indexes: torch.LongTensor,
        cfg_renorm_min: float = 0.0,
        cfg_renorm_type: str = "global",
        # cfg_text
        cfg_text_scale: float = 1.0,
        cfg_text_packed_position_ids: Optional[torch.LongTensor] = None,
        cfg_text_packed_query_indexes: Optional[torch.LongTensor] = None,
        cfg_text_key_values_lens: Optional[torch.Tensor] = None,
        cfg_text_past_key_values: Optional[NaiveCache] = None,
        cfg_text_packed_key_value_indexes: Optional[torch.LongTensor] = None,
        # cfg_img
        cfg_img_scale: float = 1.0,
        cfg_img_packed_position_ids: Optional[torch.LongTensor] = None,
        cfg_img_packed_query_indexes: Optional[torch.LongTensor] = None,
        cfg_img_key_values_lens: Optional[torch.Tensor] = None,
        cfg_img_past_key_values: Optional[NaiveCache] = None,
        cfg_img_packed_key_value_indexes: Optional[torch.LongTensor] = None,
        cfg_type: str = "parallel",
    ):
        packed_text_embedding = self.language_model.model.embed_tokens(packed_text_ids)
        packed_sequence = packed_text_embedding.new_zeros((sum(packed_seqlens), self.hidden_size))
        packed_sequence[packed_text_indexes] = packed_text_embedding

        packed_pos_embed = self.latent_pos_embed(packed_vae_position_ids)
        packed_timestep_embeds = self.time_embedder(timestep)
        x_t = self.vae2llm(x_t) + packed_timestep_embeds + packed_pos_embed
        if x_t.dtype != packed_sequence.dtype:
            x_t = x_t.to(packed_sequence.dtype)
        packed_sequence[packed_vae_token_indexes] = x_t

        extra_inputs = {}
        if self.use_moe:
            extra_inputs = {
                "mode": "gen",
                "packed_vae_token_indexes": packed_vae_token_indexes,
                "packed_text_indexes": packed_text_indexes
            }

        output = self.language_model.forward_inference(
            packed_query_sequence=packed_sequence,
            query_lens=packed_seqlens,
            packed_query_position_ids=packed_position_ids,
            packed_query_indexes=packed_indexes,
            past_key_values=past_key_values,
            key_values_lens=key_values_lens,
            packed_key_value_indexes=packed_key_value_indexes,
            update_past_key_values=False,
            is_causal=False,
            **extra_inputs,
        )
        v_t = self.llm2vae(output.packed_query_sequence)
        v_t = v_t[packed_vae_token_indexes]

        if cfg_text_scale > 1.0:

            cfg_text_output = self.language_model.forward_inference(
                packed_query_sequence=packed_sequence,
                query_lens=packed_seqlens,
                packed_query_position_ids=cfg_text_packed_position_ids,
                packed_query_indexes=cfg_text_packed_query_indexes,
                past_key_values=cfg_text_past_key_values,
                key_values_lens=cfg_text_key_values_lens,
                packed_key_value_indexes=cfg_text_packed_key_value_indexes,
                update_past_key_values=False,
                is_causal=False,
                **extra_inputs,
            )
            cfg_text_v_t = self.llm2vae(cfg_text_output.packed_query_sequence)
            cfg_text_v_t = cfg_text_v_t[packed_vae_token_indexes]

        if cfg_img_scale > 1.0:

            cfg_img_output = self.language_model.forward_inference(
                packed_query_sequence=packed_sequence,
                query_lens=packed_seqlens,
                packed_query_position_ids=cfg_img_packed_position_ids,
                packed_query_indexes=cfg_img_packed_query_indexes,
                past_key_values=cfg_img_past_key_values,
                key_values_lens=cfg_img_key_values_lens,
                packed_key_value_indexes=cfg_img_packed_key_value_indexes,
                update_past_key_values=False,
                is_causal=False,
                **extra_inputs,
            )
            cfg_img_v_t = self.llm2vae(cfg_img_output.packed_query_sequence)
            cfg_img_v_t = cfg_img_v_t[packed_vae_token_indexes]

        if cfg_text_scale > 1.0:
            if cfg_renorm_type == "text_channel":
                v_t_text_ = cfg_text_v_t + cfg_text_scale * (v_t - cfg_text_v_t)
                norm_v_t = torch.norm(v_t, dim=-1, keepdim=True)
                norm_v_t_text_ = torch.norm(v_t_text_, dim=-1, keepdim=True)
                scale = (norm_v_t / (norm_v_t_text_ + 1e-8)).clamp(min=cfg_renorm_min, max=1.0)
                v_t_text = v_t_text_ * scale
                if cfg_img_scale > 1.0:
                    v_t = cfg_img_v_t + cfg_img_scale * (v_t_text - cfg_img_v_t)
                else:
                    v_t = v_t_text
            else:
                v_t_text_ = cfg_text_v_t + cfg_text_scale * (v_t - cfg_text_v_t)

                if cfg_img_scale > 1.0:
                    v_t_ = cfg_img_v_t + cfg_img_scale * (v_t_text_ - cfg_img_v_t)
                else:
                    v_t_ = v_t_text_

                # NOTE norm is computed over all dimensions, thus currently only supports batch_size = 1 with navit
                if cfg_renorm_type == "global":
                    norm_v_t = torch.norm(v_t)
                    norm_v_t_ = torch.norm(v_t_)
                elif cfg_renorm_type == "channel":
                    norm_v_t = torch.norm(v_t, dim=-1, keepdim=True)
                    norm_v_t_ = torch.norm(v_t_, dim=-1, keepdim=True)
                else:
                    raise NotImplementedError(f"{cfg_renorm_type} is not suppoprted")
                scale = (norm_v_t / (norm_v_t_ + 1e-8)).clamp(min=cfg_renorm_min, max=1.0)
                v_t = v_t_ * scale
        else:
            # No CFG
            pass

        return v_t

    # zjk: add action generation
    def prepare_action_latent_upvla_vpp(
        self, curr_kvlens, curr_rope, action_shapes, new_token_ids,
        proprio_latent=None, intrinsic_latent=None,
        wrist_extrinsic_latent=None, wrist_intrinsic_latent=None,
    ):
        packed_text_ids, packed_text_indexes = list(), list()
        packed_action_position_ids, packed_action_token_indexes, packed_action_init_noises = list(), list(), list()
        packed_position_ids, packed_seqlens, packed_indexes = list(), list(), list()
        packed_key_value_indexes = list()
        if self.use_intrinsic:
            assert intrinsic_latent is not None, "intrinsic_latent is required"
            packed_intrinsic_latent = list()
            packed_intrinsic_token_indexes = list()
        if self.use_wrist_extrinsic:
            packed_wrist_extrinsic_latent = list()
            packed_wrist_extrinsic_token_indexes = list()
            packed_wrist_extrinsic_sides = list()
        if self.use_wrist_intrinsic:
            packed_wrist_intrinsic_latent = list()
            packed_wrist_intrinsic_token_indexes = list()
            packed_wrist_intrinsic_sides = list()
        if self.use_proprio:
            assert proprio_latent is not None, "proprio_latent must be provided when use_proprio is True"
            packed_proprio_latent = list()
            packed_proprio_token_indexes = list()

        query_curr = curr = 0
        for bs, ((action_len,action_dim), curr_kvlen, curr_position_id) in enumerate(zip(action_shapes, curr_kvlens, curr_rope)):
            packed_key_value_indexes.extend(range(curr, curr + curr_kvlen))
            curr += curr_kvlen

            condition_position_ids = []
            rope_pos = curr_position_id
            if self.use_intrinsic:
                intrinsic_len = intrinsic_latent[bs].shape[0]
                assert intrinsic_len == 1
                packed_intrinsic_token_indexes.append(query_curr)
                packed_intrinsic_latent.append(intrinsic_latent[bs])
                packed_indexes.append(curr)
                condition_position_ids.append(rope_pos)
                curr += 1
                query_curr += 1
                rope_pos += 1

            if self.use_wrist_extrinsic:
                sample_extr = (
                    wrist_extrinsic_latent[bs]
                    if wrist_extrinsic_latent is not None and bs < len(wrist_extrinsic_latent)
                    else None
                ) or {}
                for side_id, side_name in ((0, "right"), (1, "left")):
                    val = sample_extr.get(side_name)
                    if val is not None:
                        if val.ndim == 1:
                            val = val.unsqueeze(0)
                        assert val.shape[0] == 1
                        packed_wrist_extrinsic_token_indexes.append(query_curr)
                        packed_wrist_extrinsic_latent.append(val)
                        packed_wrist_extrinsic_sides.append(side_id)
                        packed_indexes.append(curr)
                        condition_position_ids.append(rope_pos)
                        curr += 1
                        query_curr += 1
                    rope_pos += 1

            if self.use_wrist_intrinsic:
                sample_intr = (
                    wrist_intrinsic_latent[bs]
                    if wrist_intrinsic_latent is not None and bs < len(wrist_intrinsic_latent)
                    else None
                ) or {}
                for side_id, side_name in ((0, "right"), (1, "left")):
                    val = sample_intr.get(side_name)
                    if val is not None:
                        if val.ndim == 1:
                            val = val.unsqueeze(0)
                        assert val.shape[0] == 1
                        packed_wrist_intrinsic_token_indexes.append(query_curr)
                        packed_wrist_intrinsic_latent.append(val)
                        packed_wrist_intrinsic_sides.append(side_id)
                        packed_indexes.append(curr)
                        condition_position_ids.append(rope_pos)
                        curr += 1
                        query_curr += 1
                    rope_pos += 1

            if self.use_proprio:
                proprio_len = proprio_latent[bs].shape[0]
                assert proprio_len==1
                packed_proprio_token_indexes.extend(range(query_curr, query_curr + proprio_len))
                packed_proprio_latent.append(proprio_latent[bs])
                packed_indexes.extend(range(curr, curr + proprio_len))
                curr += proprio_len
                query_curr += proprio_len
                condition_position_ids.extend([rope_pos] * proprio_len)
                rope_pos += 1

            packed_action_position_ids.append(torch.arange(0,action_len))
            packed_action_init_noises.append(torch.randn(action_len, action_dim))
            packed_action_token_indexes.extend(range(query_curr, query_curr + action_len))
            packed_indexes.extend(range(curr, curr + action_len))
            curr += action_len
            query_curr += action_len

            condition_len = len(condition_position_ids)
            packed_position_ids.extend(
                condition_position_ids + [rope_pos] * action_len
            )
            packed_seqlens.append(condition_len + action_len)

        generation_input = {
            "packed_text_ids": torch.tensor(packed_text_ids, dtype=torch.long),
            "packed_text_indexes": torch.tensor(packed_text_indexes, dtype=torch.long),
            "packed_action_init_noises": torch.cat(packed_action_init_noises, dim=0),
            "packed_action_position_ids": torch.cat(packed_action_position_ids, dim=0),
            "packed_action_token_indexes": torch.tensor(packed_action_token_indexes, dtype=torch.long),
            "packed_seqlens": torch.tensor(packed_seqlens, dtype=torch.int),
            "packed_position_ids": torch.tensor(packed_position_ids, dtype=torch.long),
            "key_values_lens": torch.tensor(curr_kvlens, dtype=torch.int),
            "packed_indexes": torch.tensor(packed_indexes, dtype=torch.long),
            "packed_key_value_indexes": torch.tensor(packed_key_value_indexes, dtype=torch.long),
        }
        if self.use_intrinsic:
            generation_input["packed_intrinsic_latent"] = torch.cat(packed_intrinsic_latent, dim=0)
            generation_input["packed_intrinsic_token_indexes"] = torch.tensor(packed_intrinsic_token_indexes, dtype=torch.long)
        if self.use_wrist_extrinsic:
            generation_input["packed_wrist_extrinsic_latent"] = (
                torch.cat(packed_wrist_extrinsic_latent, dim=0)
                if packed_wrist_extrinsic_latent
                else torch.empty((0, self.wrist_extrinsic_dim), dtype=torch.float32)
            )
            generation_input["packed_wrist_extrinsic_token_indexes"] = torch.tensor(packed_wrist_extrinsic_token_indexes, dtype=torch.long)
            generation_input["packed_wrist_extrinsic_sides"] = torch.tensor(packed_wrist_extrinsic_sides, dtype=torch.long)
        if self.use_wrist_intrinsic:
            generation_input["packed_wrist_intrinsic_latent"] = (
                torch.cat(packed_wrist_intrinsic_latent, dim=0)
                if packed_wrist_intrinsic_latent
                else torch.empty((0, self.wrist_intrinsic_dim), dtype=torch.float32)
            )
            generation_input["packed_wrist_intrinsic_token_indexes"] = torch.tensor(packed_wrist_intrinsic_token_indexes, dtype=torch.long)
            generation_input["packed_wrist_intrinsic_sides"] = torch.tensor(packed_wrist_intrinsic_sides, dtype=torch.long)
        if self.use_proprio:
            generation_input["packed_proprio_latent"] = torch.cat(packed_proprio_latent, dim=0)
            generation_input["packed_proprio_token_indexes"] = torch.tensor(packed_proprio_token_indexes, dtype=torch.long)

        return generation_input

    @torch.no_grad
    def generate_action_upvla_vpp(
        self,
        packed_text_ids: torch.LongTensor,
        packed_text_indexes: torch.LongTensor,
        packed_action_init_noises: torch.Tensor,
        packed_action_position_ids: torch.LongTensor,
        packed_action_token_indexes: torch.LongTensor,
        packed_seqlens: torch.IntTensor,
        packed_position_ids: torch.LongTensor,
        packed_indexes: torch.LongTensor,
        past_key_values: NaiveCache,
        key_values_lens: torch.IntTensor,
        packed_key_value_indexes: torch.LongTensor,
        packed_intrinsic_latent: Optional[torch.Tensor] = None,
        packed_intrinsic_token_indexes: Optional[torch.LongTensor] = None,
        packed_wrist_extrinsic_latent: Optional[torch.Tensor] = None,
        packed_wrist_extrinsic_token_indexes: Optional[torch.LongTensor] = None,
        packed_wrist_extrinsic_sides: Optional[torch.LongTensor] = None,
        packed_wrist_intrinsic_latent: Optional[torch.Tensor] = None,
        packed_wrist_intrinsic_token_indexes: Optional[torch.LongTensor] = None,
        packed_wrist_intrinsic_sides: Optional[torch.LongTensor] = None,
        packed_proprio_latent: Optional[torch.Tensor] = None,
        packed_proprio_token_indexes: Optional[torch.LongTensor] = None,
        num_timesteps: int = 10,
        timestep_shift: float = 1.0,
        cfg_renorm_min: float = 0.0,
        cfg_renorm_type: str = "global",
        cfg_interval: Optional[Tuple[float, float]] = [0, 1],
        # cfg_text
        cfg_text_scale: float = 1.0,
        cfg_text_generation_input: Optional[Dict] = None,
        cfg_text_past_key_values: Optional[NaiveCache] = None,
        action_dim_mask: Optional[torch.Tensor] = None,
        action_default_value: float | torch.Tensor = 0.0,
        show_tqdm: bool = True,
    ):
        if cfg_text_scale > 1.0 and (
            cfg_text_generation_input is None or cfg_text_past_key_values is None
        ):
            raise ValueError("Text CFG needs an unconditional text-dropped action context")
        initial_noise = packed_action_init_noises
        active_mask, inactive_default = _resolve_action_dimension_constraint(
            initial_noise,
            action_dim_mask,
            action_default_value,
        )
        x_t = initial_noise

        timestep_schedule = torch.linspace(1, 0, num_timesteps, device=x_t.device)
        timestep_schedule = (
            timestep_shift * timestep_schedule
            / (1 + (timestep_shift - 1) * timestep_schedule)
        )
        dts = timestep_schedule[:-1] - timestep_schedule[1:]
        timesteps = timestep_schedule[:-1]
        if show_tqdm:
            pbar = tqdm(enumerate(timesteps), total=len(timesteps))
        else:
            pbar = enumerate(timesteps)

        for i, t in pbar:
            x_t = _constrain_inactive_action_dimensions(
                x_t,
                initial_noise=initial_noise,
                timestep=t,
                active_mask=active_mask,
                inactive_default=inactive_default,
            )

            # t is already a device scalar; avoid one GPU-to-CPU read per action token.
            timestep = t.expand(x_t.shape[0])

            forward_args = dict(
                x_t=x_t,
                timestep=timestep,
                packed_action_token_indexes=packed_action_token_indexes,
                packed_action_position_ids=packed_action_position_ids,
                packed_text_ids=packed_text_ids,
                packed_text_indexes=packed_text_indexes,
                packed_position_ids=packed_position_ids,
                packed_indexes=packed_indexes,
                packed_seqlens=packed_seqlens,
                key_values_lens=key_values_lens,
                past_key_values=past_key_values,
                packed_key_value_indexes=packed_key_value_indexes,
                packed_intrinsic_latent=packed_intrinsic_latent,
                packed_intrinsic_token_indexes=packed_intrinsic_token_indexes,
                packed_wrist_extrinsic_latent=packed_wrist_extrinsic_latent,
                packed_wrist_extrinsic_token_indexes=packed_wrist_extrinsic_token_indexes,
                packed_wrist_extrinsic_sides=packed_wrist_extrinsic_sides,
                packed_wrist_intrinsic_latent=packed_wrist_intrinsic_latent,
                packed_wrist_intrinsic_token_indexes=packed_wrist_intrinsic_token_indexes,
                packed_wrist_intrinsic_sides=packed_wrist_intrinsic_sides,
                packed_proprio_latent=packed_proprio_latent,
                packed_proprio_token_indexes=packed_proprio_token_indexes,
            )
            v_t = self._forward_action_flow_upvla_vpp(**forward_args)

            if cfg_text_scale > 1.0 and t > cfg_interval[0] and t <= cfg_interval[1]:
                cfg_args = {
                    key: value
                    for key, value in cfg_text_generation_input.items()
                    if key not in {"packed_action_init_noises"}
                }
                cfg_v_t = self._forward_action_flow_upvla_vpp(
                    x_t=x_t,
                    timestep=timestep,
                    past_key_values=cfg_text_past_key_values,
                    **cfg_args,
                )
                guided = cfg_v_t + cfg_text_scale * (v_t - cfg_v_t)
                conditional_for_norm = v_t
                guided_for_norm = guided
                if active_mask is not None:
                    output_active_mask = active_mask.to(device=v_t.device)
                    conditional_for_norm = torch.where(
                        output_active_mask, conditional_for_norm, 0.0
                    )
                    guided_for_norm = torch.where(
                        output_active_mask, guided_for_norm, 0.0
                    )
                if cfg_renorm_type in {"text_channel", "channel"}:
                    conditional_norm = torch.norm(
                        conditional_for_norm, dim=-1, keepdim=True
                    )
                    guided_norm = torch.norm(
                        guided_for_norm, dim=-1, keepdim=True
                    )
                elif cfg_renorm_type == "global":
                    conditional_norm = torch.norm(conditional_for_norm)
                    guided_norm = torch.norm(guided_for_norm)
                else:
                    raise NotImplementedError(
                        f"Action CFG renorm {cfg_renorm_type!r} is not supported"
                    )
                scale = (conditional_norm / (guided_norm + 1e-8)).clamp(
                    min=cfg_renorm_min, max=1.0
                )
                v_t = guided * scale

            if active_mask is not None:
                output_active_mask = active_mask.to(device=v_t.device)
                inactive_velocity = (initial_noise - inactive_default).to(
                    device=v_t.device, dtype=v_t.dtype
                )
                v_t = torch.where(output_active_mask, v_t, inactive_velocity)
            x_t = x_t - v_t.to(x_t.device) * dts[i] # velocity pointing from data to noise
            x_t = _constrain_inactive_action_dimensions(
                x_t,
                initial_noise=initial_noise,
                timestep=timestep_schedule[i + 1],
                active_mask=active_mask,
                inactive_default=inactive_default,
            )
        action_counts = []
        offset = 0
        act_idx_cpu = packed_action_token_indexes.detach().cpu()
        for seqlen in packed_seqlens.tolist():
            end = offset + int(seqlen)
            action_counts.append(int(((act_idx_cpu >= offset) & (act_idx_cpu < end)).sum().item()))
            offset = end
        unpacked_latent = x_t.split(action_counts)
        return unpacked_latent

    @torch.no_grad
    def _forward_action_flow_upvla_vpp(
        self,
        x_t: torch.Tensor,
        timestep: torch.LongTensor,
        packed_action_token_indexes: torch.LongTensor,
        packed_action_position_ids: torch.LongTensor,
        packed_text_ids: torch.LongTensor,
        packed_text_indexes: torch.LongTensor,
        packed_indexes: torch.LongTensor,
        packed_position_ids: torch.LongTensor,
        packed_seqlens: torch.IntTensor,
        key_values_lens: torch.IntTensor,
        past_key_values: NaiveCache,
        packed_key_value_indexes: torch.LongTensor,
        packed_intrinsic_latent: Optional[torch.Tensor] = None,
        packed_intrinsic_token_indexes: Optional[torch.LongTensor] = None,
        packed_wrist_extrinsic_latent: Optional[torch.Tensor] = None,
        packed_wrist_extrinsic_token_indexes: Optional[torch.LongTensor] = None,
        packed_wrist_extrinsic_sides: Optional[torch.LongTensor] = None,
        packed_wrist_intrinsic_latent: Optional[torch.Tensor] = None,
        packed_wrist_intrinsic_token_indexes: Optional[torch.LongTensor] = None,
        packed_wrist_intrinsic_sides: Optional[torch.LongTensor] = None,
        packed_proprio_latent: Optional[torch.Tensor] = None,
        packed_proprio_token_indexes: Optional[torch.LongTensor] = None,
    ):
        packed_text_embedding = self.language_model.model.embed_tokens(packed_text_ids)
        packed_sequence = packed_text_embedding.new_zeros((sum(packed_seqlens), self.hidden_size))
        packed_sequence[packed_text_indexes] = packed_text_embedding

        action_condition_indexes = []
        if self.use_intrinsic:
            if packed_intrinsic_latent.dtype != packed_sequence.dtype:
                packed_intrinsic_latent = packed_intrinsic_latent.to(packed_sequence.dtype)
            packed_sequence[packed_intrinsic_token_indexes] = pack_width(self.intrinsic2llm(packed_intrinsic_latent), self.hidden_size)
            action_condition_indexes.append(packed_intrinsic_token_indexes)
        if self.use_wrist_extrinsic and packed_wrist_extrinsic_token_indexes is not None and packed_wrist_extrinsic_token_indexes.numel() > 0:
            embeds = self._embed_wrist_tokens(
                packed_wrist_extrinsic_latent,
                packed_wrist_extrinsic_sides,
                self.wrist_extrinsic2llm,
                self.wrist_extrinsic_side_embed,
                dtype=packed_sequence.dtype,
                device=packed_sequence.device,
            )
            packed_sequence[packed_wrist_extrinsic_token_indexes] = pack_width(embeds, self.hidden_size)
            action_condition_indexes.append(packed_wrist_extrinsic_token_indexes)
        if self.use_wrist_intrinsic and packed_wrist_intrinsic_token_indexes is not None and packed_wrist_intrinsic_token_indexes.numel() > 0:
            embeds = self._embed_wrist_tokens(
                packed_wrist_intrinsic_latent,
                packed_wrist_intrinsic_sides,
                self.wrist_intrinsic2llm,
                self.wrist_intrinsic_side_embed,
                dtype=packed_sequence.dtype,
                device=packed_sequence.device,
            )
            packed_sequence[packed_wrist_intrinsic_token_indexes] = pack_width(embeds, self.hidden_size)
            action_condition_indexes.append(packed_wrist_intrinsic_token_indexes)
        if self.use_proprio:
            if packed_proprio_latent.dtype != packed_sequence.dtype:
                packed_proprio_latent = packed_proprio_latent.to(packed_sequence.dtype)
            packed_sequence[packed_proprio_token_indexes] = pack_width(self.proprio2llm(packed_proprio_latent), self.hidden_size)
            action_condition_indexes.append(packed_proprio_token_indexes)

        assert timestep.unique().shape[0] == 1
        timestep = timestep.expand(x_t.shape[0])
        x_t, action_time_embedding = self.embed_action(x_t, timestep, packed_action_position_ids)
        if x_t.dtype != packed_sequence.dtype:
            x_t = x_t.to(packed_sequence.dtype)
        packed_sequence[packed_action_token_indexes] = x_t

        extra_inputs = {}
        if self.use_act:
            extra_inputs = {
                "mode": "act",
                "action_time_embedding": action_time_embedding,
                "packed_act_token_indexes": packed_action_token_indexes,
                # "packed_text_indexes": packed_text_indexes # current "act"  mode do not support input text
            }
            if action_condition_indexes:
                extra_inputs["packed_proprio_token_indexes"] = torch.cat(action_condition_indexes)

        output = self.language_model.forward_inference(
            packed_query_sequence=packed_sequence,
            query_lens=packed_seqlens,
            packed_query_position_ids=packed_position_ids,
            packed_query_indexes=packed_indexes,
            past_key_values=past_key_values,
            key_values_lens=key_values_lens,
            packed_key_value_indexes=packed_key_value_indexes,
            update_past_key_values=False,
            is_causal=False,
            **extra_inputs,
        )
        v_t = self.llm2act(output.packed_query_sequence[..., :self.action_hidden_size])
        v_t = v_t[packed_action_token_indexes]

        return v_t

    def prepare_action_latent_no_flowmatching(
        self, curr_kvlens, curr_rope, action_shapes, new_token_ids,
        proprio_latent=None, intrinsic_latent=None,
    ):
        generation_input = self.prepare_action_latent_upvla_vpp(
            curr_kvlens, curr_rope, action_shapes, new_token_ids,
            proprio_latent=proprio_latent, intrinsic_latent=intrinsic_latent,
        )
        generation_input["packed_action_init_noises"] = torch.ones_like(
            generation_input["packed_action_init_noises"]
        )
        return generation_input

    def generate_action_no_flowmatching(
        self,
        packed_text_ids: torch.LongTensor,
        packed_text_indexes: torch.LongTensor,
        packed_action_init_noises: torch.Tensor,
        packed_action_position_ids: torch.LongTensor,
        packed_action_token_indexes: torch.LongTensor,
        packed_seqlens: torch.IntTensor,
        packed_position_ids: torch.LongTensor,
        packed_indexes: torch.LongTensor,
        past_key_values: NaiveCache,
        key_values_lens: torch.IntTensor,
        packed_key_value_indexes: torch.LongTensor,
        packed_intrinsic_latent: Optional[torch.Tensor] = None,
        packed_intrinsic_token_indexes: Optional[torch.LongTensor] = None,
        packed_proprio_latent: Optional[torch.Tensor] = None,
        packed_proprio_token_indexes: Optional[torch.LongTensor] = None,
        num_timesteps: int = 10,
        timestep_shift: float = 1.0,
        cfg_renorm_min: float = 0.0,
        cfg_renorm_type: str = "global",
        cfg_interval: Optional[Tuple[float, float]] = [0, 1],
        # cfg_text
        cfg_text_scale: float = 1.0,
        # cfg_img
        cfg_img_scale: float = 1.0,
        show_tqdm: bool = True,
    ):
        x_t = packed_action_init_noises
        timestep = torch.tensor([0.] * x_t.shape[0], device=x_t.device) # use 0 by default in no_flowmatching setting
        v_t = self._forward_action_flow_upvla_vpp(
            # reuse flow_upvla function, only change the t=0 and input x_t=torch.ones
            x_t=x_t,
            timestep=timestep,
            packed_action_token_indexes=packed_action_token_indexes,
            packed_action_position_ids=packed_action_position_ids,
            packed_text_ids=packed_text_ids,
            packed_text_indexes=packed_text_indexes,
            packed_position_ids=packed_position_ids,
            packed_indexes=packed_indexes,
            packed_seqlens=packed_seqlens,
            key_values_lens=key_values_lens,
            past_key_values=past_key_values,
            packed_key_value_indexes=packed_key_value_indexes,
            packed_intrinsic_latent=packed_intrinsic_latent,
            packed_intrinsic_token_indexes=packed_intrinsic_token_indexes,
            packed_proprio_latent=packed_proprio_latent,
            packed_proprio_token_indexes=packed_proprio_token_indexes,
            cfg_renorm_min=cfg_renorm_min,
            cfg_renorm_type=cfg_renorm_type,
            # cfg_text
            cfg_text_scale=cfg_text_scale,
            # cfg_img
            cfg_img_scale=cfg_img_scale,
        )
        v_t=v_t.to(x_t.device)
        condition_tokens = int(self.use_intrinsic) + int(self.use_proprio)
        unpacked_latent = v_t.split((packed_seqlens - condition_tokens).tolist())
        return unpacked_latent

    def forward_cache_update_vae_pad(
        self,
        vae_model,
        past_key_values: NaiveCache,
        padded_images: torch.Tensor,
        patchified_vae_latent_shapes: List,
        packed_vae_position_ids: torch.LongTensor,
        packed_timesteps: torch.Tensor,
        packed_vae_token_indexes: torch.LongTensor,
        packed_text_ids: torch.LongTensor,
        packed_text_indexes: torch.LongTensor,
        packed_position_ids: torch.LongTensor,
        packed_seqlens: torch.IntTensor,
        packed_indexes: torch.LongTensor,
        key_values_lens: torch.IntTensor,
        packed_key_value_indexes: torch.Tensor,
        need_vae_type: str = "clean",
    ):
        packed_text_embedding = self.language_model.model.embed_tokens(packed_text_ids)
        packed_sequence = packed_text_embedding.new_zeros((sum(packed_seqlens), self.hidden_size))
        packed_sequence[packed_text_indexes] = packed_text_embedding

        if need_vae_type == "pure_noise":
            # for step 0, use pure noise, replace padded images with pure noise
            assert packed_timesteps.item() == 1.0
            # assert (packed_timesteps == 1.0).all()
            padded_latent = vae_model.encode(padded_images)
            p = self.latent_patch_size
            packed_latent = list()
            for latent, (h, w) in zip(padded_latent, patchified_vae_latent_shapes):
                latent = latent[:, :h * p, :w * p].reshape(self.latent_channel, h, p, w, p)
                latent = torch.einsum("chpwq->hwpqc", latent).reshape(-1, p * p * self.latent_channel)
                packed_latent.append(latent)
            packed_latent = torch.cat(packed_latent, dim=0)
            packed_latent = torch.randn_like(packed_latent)
            packed_latent_input=packed_latent
        else:
            # for other steps, latent is passed in through padded_images
            packed_latent=padded_images
            packed_latent_input=None

        packed_pos_embed = self.latent_pos_embed(packed_vae_position_ids)
        packed_timestep_embeds = self.time_embedder(packed_timesteps)
        packed_latent = self.vae2llm(packed_latent) + packed_timestep_embeds + packed_pos_embed
        if packed_latent.dtype != packed_sequence.dtype:
            packed_latent = packed_latent.to(packed_sequence.dtype)
        # print(len(packed_sequence),packed_sequence.shape) # 10，3584
        # print(packed_vae_token_indexes.shape)
        # print(packed_vae_token_indexes)
        packed_sequence[packed_vae_token_indexes] = packed_latent

        extra_inputs = {}
        if self.use_moe:
            extra_inputs = {
                "mode": "gen",
                "packed_vae_token_indexes": packed_vae_token_indexes,
                "packed_text_indexes": packed_text_indexes
            }

        output = self.language_model.forward_inference(
            packed_query_sequence=packed_sequence,
            query_lens=packed_seqlens,
            packed_query_position_ids=packed_position_ids,
            packed_query_indexes=packed_indexes,
            past_key_values=past_key_values,
            key_values_lens=key_values_lens,
            packed_key_value_indexes=packed_key_value_indexes,
            update_past_key_values=True,
            is_causal=False,
            **extra_inputs,
        )

        return output, packed_latent_input

    @torch.no_grad
    def generate_action_pad(
        self,
        generation_input_imagechunk: dict,
        generation_input_actionchunk: dict,
        vae_model: nn.Module,
        # packed_text_ids: torch.LongTensor,
        # packed_text_indexes: torch.LongTensor,
        # packed_action_init_noises: torch.Tensor,
        # packed_action_position_ids: torch.LongTensor,
        # packed_action_token_indexes: torch.LongTensor,
        # packed_seqlens: torch.IntTensor,
        # packed_position_ids: torch.LongTensor,
        # packed_indexes: torch.LongTensor,
        past_key_values: NaiveCache,
        # key_values_lens: torch.IntTensor,
        # packed_key_value_indexes: torch.LongTensor,
        num_timesteps: int = 10,
        timestep_shift: float = 1.0,
        cfg_renorm_min: float = 0.0,
        cfg_renorm_type: str = "global",
        cfg_interval: Optional[Tuple[float, float]] = [0, 1],
        # cfg_text
        cfg_text_scale: float = 1.0,
        # cfg_img
        cfg_img_scale: float = 1.0,
        show_tqdm: bool = True,
    ):
        image_t=generation_input_imagechunk["padded_images"] # not use for step 0, replaced with noise in step 0
        action_t = generation_input_actionchunk["packed_action_init_noises"]

        timesteps = torch.linspace(1, 0, num_timesteps, device=action_t.device)
        timesteps = timestep_shift * timesteps / (1 + (timestep_shift - 1) * timesteps)
        dts =  timesteps[:-1] - timesteps[1:]
        timesteps = timesteps[:-1]
        if show_tqdm:
            pbar = tqdm(enumerate(timesteps), total=len(timesteps))
        else:
            pbar = enumerate(timesteps)

        for i, t in pbar:
            # deepcopy of past_key_values
            deepcopy_past_key_values = NaiveCache(past_key_values.num_layers)
            for layer_idx in range(past_key_values.num_layers):
                if past_key_values.key_cache[layer_idx] is not None:
                    deepcopy_past_key_values.key_cache[layer_idx] = past_key_values.key_cache[layer_idx].clone()
                if past_key_values.value_cache[layer_idx] is not None:
                    deepcopy_past_key_values.value_cache[layer_idx] = past_key_values.value_cache[layer_idx].clone()

            # timestep = torch.tensor([t] * action_t.shape[0], device=action_t.device)
            timestep=torch.tensor([t], device=action_t.device)
            # denoise image first
            output_imagechunk, packed_latent = self.forward_cache_update_vae_pad(
                vae_model=vae_model,
                past_key_values=deepcopy_past_key_values,
                padded_images= image_t ,
                patchified_vae_latent_shapes=generation_input_imagechunk["patchified_vae_latent_shapes"],
                packed_vae_position_ids=generation_input_imagechunk["packed_vae_position_ids"],
                packed_timesteps=timestep,
                packed_vae_token_indexes=generation_input_imagechunk["packed_vae_token_indexes"],
                packed_text_ids=generation_input_imagechunk["packed_text_ids"],
                packed_text_indexes=generation_input_imagechunk["packed_text_indexes"],
                packed_position_ids=generation_input_imagechunk["packed_position_ids"],
                packed_seqlens=generation_input_imagechunk["packed_seqlens"],
                packed_indexes=generation_input_imagechunk["packed_indexes"],
                key_values_lens=generation_input_imagechunk["key_values_lens"],
                packed_key_value_indexes=generation_input_imagechunk["packed_key_value_indexes"],
                need_vae_type="pure_noise" if i == 0 else "clean",
            )

            if i == 0:
                image_t = packed_latent # noise generated in forward_cache_update_vae
            image_vt = self.llm2vae(output_imagechunk.packed_query_sequence)

            image_vt = image_vt[generation_input_imagechunk["packed_vae_token_indexes"]]

            action_vt = self._forward_action_flow_upvla_vpp(
                x_t=action_t,
                timestep=timestep,
                packed_action_token_indexes=generation_input_actionchunk["packed_action_token_indexes"],
                packed_action_position_ids=generation_input_actionchunk["packed_action_position_ids"],
                packed_text_ids=generation_input_actionchunk["packed_text_ids"],
                packed_text_indexes=generation_input_actionchunk["packed_text_indexes"],
                packed_position_ids=generation_input_actionchunk["packed_position_ids"],
                packed_indexes=generation_input_actionchunk["packed_indexes"],
                packed_seqlens=generation_input_actionchunk["packed_seqlens"],
                key_values_lens=generation_input_actionchunk["key_values_lens"],
                past_key_values=output_imagechunk.past_key_values,
                packed_key_value_indexes=generation_input_actionchunk["packed_key_value_indexes"],
                packed_intrinsic_latent=(
                    generation_input_actionchunk.get("packed_intrinsic_latent")
                    if self.use_intrinsic else None
                ),
                packed_intrinsic_token_indexes=(
                    generation_input_actionchunk.get("packed_intrinsic_token_indexes")
                    if self.use_intrinsic else None
                ),
                packed_wrist_extrinsic_latent=(
                    generation_input_actionchunk.get("packed_wrist_extrinsic_latent")
                    if self.use_wrist_extrinsic else None
                ),
                packed_wrist_extrinsic_token_indexes=(
                    generation_input_actionchunk.get("packed_wrist_extrinsic_token_indexes")
                    if self.use_wrist_extrinsic else None
                ),
                packed_wrist_extrinsic_sides=(
                    generation_input_actionchunk.get("packed_wrist_extrinsic_sides")
                    if self.use_wrist_extrinsic else None
                ),
                packed_wrist_intrinsic_latent=(
                    generation_input_actionchunk.get("packed_wrist_intrinsic_latent")
                    if self.use_wrist_intrinsic else None
                ),
                packed_wrist_intrinsic_token_indexes=(
                    generation_input_actionchunk.get("packed_wrist_intrinsic_token_indexes")
                    if self.use_wrist_intrinsic else None
                ),
                packed_wrist_intrinsic_sides=(
                    generation_input_actionchunk.get("packed_wrist_intrinsic_sides")
                    if self.use_wrist_intrinsic else None
                ),
                packed_proprio_latent=generation_input_actionchunk.get("packed_proprio_latent") if self.use_proprio else None,
                packed_proprio_token_indexes=generation_input_actionchunk.get("packed_proprio_token_indexes") if self.use_proprio else None,
            )
            image_t = image_t - image_vt.to(image_t.device) * dts[i] # velocity pointing from data to noise
            action_t = action_t - action_vt.to(action_t.device) * dts[i] # velocity pointing from data to noise

        image = image_t.split((generation_input_imagechunk["packed_seqlens"]-2).tolist())
        action_counts = []
        offset = 0
        act_idx_cpu = generation_input_actionchunk["packed_action_token_indexes"].detach().cpu()
        for seqlen in generation_input_actionchunk["packed_seqlens"].tolist():
            end = offset + int(seqlen)
            action_counts.append(int(((act_idx_cpu >= offset) & (act_idx_cpu < end)).sum().item()))
            offset = end
        action = action_t.split(action_counts)

        return image, action

    def prepare_start_tokens(self, curr_kvlens, curr_rope, new_token_ids):
        packed_start_tokens, packed_key_value_indexes = list(), list()
        packed_query_position_ids = list()

        curr = 0
        for curr_kvlen, curr_position_id in zip(curr_kvlens, curr_rope):
            packed_key_value_indexes.extend(range(curr, curr + curr_kvlen))
            packed_start_tokens.append(new_token_ids['bos_token_id'])
            packed_query_position_ids.append(curr_position_id)
            curr += curr_kvlen

        generation_input = {
            "packed_start_tokens": torch.tensor(packed_start_tokens, dtype=torch.long),
            "packed_query_position_ids": torch.tensor(packed_query_position_ids, dtype=torch.long),
            "key_values_lens": torch.tensor(curr_kvlens, dtype=torch.int),
            "packed_key_value_indexes": torch.tensor(packed_key_value_indexes, dtype=torch.long),
        }

        return generation_input

    @torch.no_grad
    def generate_text(
        self,
        past_key_values: NaiveCache,
        packed_key_value_indexes: torch.LongTensor,
        key_values_lens: torch.IntTensor,
        packed_start_tokens: torch.LongTensor,
        packed_query_position_ids: torch.LongTensor,
        max_length: int,
        do_sample: bool = False,
        temperature: float = 1.0,
        end_token_id: int = None,
    ):
        step = 0
        generated_sequence = []
        curr_tokens = packed_start_tokens
        while step < max_length:
            generated_sequence.append(curr_tokens)
            packed_text_embedding = self.language_model.model.embed_tokens(curr_tokens)
            query_lens = torch.ones_like(curr_tokens)
            packed_query_indexes = torch.cumsum(key_values_lens, dim=0) + torch.arange(
                0, len(key_values_lens),
                device=key_values_lens.device,
                dtype=key_values_lens.dtype
            )

            uppacked = list(packed_key_value_indexes.split(key_values_lens.tolist(), dim=0))
            for i in range(len(uppacked)):
                uppacked[i] += i
            packed_key_value_indexes = torch.cat(uppacked, dim=0)

            extra_inputs = {}
            if self.use_moe:
                extra_inputs = {"mode": "und"}

            output = self.language_model.forward_inference(
                packed_query_sequence=packed_text_embedding,
                query_lens=query_lens,
                packed_query_position_ids=packed_query_position_ids,
                packed_query_indexes=packed_query_indexes,
                past_key_values=past_key_values,
                key_values_lens=key_values_lens,
                packed_key_value_indexes=packed_key_value_indexes,
                update_past_key_values=True,
                is_causal=True,
                **extra_inputs,
            )
            past_key_values = output.past_key_values
            packed_query_sequence = output.packed_query_sequence
            pred_logits = self.language_model.lm_head(packed_query_sequence)

            if do_sample:
                probs = nn.functional.softmax(pred_logits / temperature, dim=-1)
                curr_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:
                curr_tokens = torch.argmax(pred_logits, dim=-1)

            uppacked = list(packed_key_value_indexes.split(key_values_lens.tolist(), dim=0))
            for i in range(len(uppacked)):
                uppacked[i] = torch.cat(
                    [uppacked[i], torch.tensor([uppacked[i][-1] + 1], device=uppacked[i].device)], dim=0
                )
            packed_key_value_indexes = torch.cat(uppacked, dim=0)
            key_values_lens = key_values_lens + 1
            packed_query_position_ids = packed_query_position_ids + 1
            step += 1

            if end_token_id is not None and curr_tokens[0] == end_token_id: # only support batch=1
                # Check if next token would be vision_start (151652)
                generated_sequence.append(curr_tokens)  # Add the end token

                # Generate one more token to check if it's vision_start
                packed_text_embedding = self.language_model.model.embed_tokens(curr_tokens)

                uppacked = list(packed_key_value_indexes.split(key_values_lens.tolist(), dim=0))
                for i in range(len(uppacked)):
                    uppacked[i] += i
                packed_key_value_indexes = torch.cat(uppacked, dim=0)

                output = self.language_model.forward_inference(
                    packed_query_sequence=packed_text_embedding,
                    query_lens=query_lens,
                    packed_query_position_ids=packed_query_position_ids,
                    packed_query_indexes=packed_query_indexes,
                    past_key_values=past_key_values,
                    key_values_lens=key_values_lens,
                    packed_key_value_indexes=packed_key_value_indexes,
                    update_past_key_values=False,
                    is_causal=True,
                    **extra_inputs,
                )

                pred_logits = self.language_model.lm_head(output.packed_query_sequence)
                if do_sample:
                    probs = nn.functional.softmax(pred_logits / temperature, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1).squeeze(1)
                else:
                    next_token = torch.argmax(pred_logits, dim=-1)

                # If next token is vision_start (151652), include it
                if next_token[0] == 151652:
                    generated_sequence.append(next_token)

                break

        output_device = generated_sequence[0].device
        return torch.stack([i.to(output_device) for i in generated_sequence], dim=0)

    # for evaluation
    @torch.no_grad()
    def chat(
        self,
        tokenizer,
        new_token_ids,
        image_transform,
        images,
        prompt,
        max_length: int,
        do_sample: bool = False,
        temperature: float = 1.0,
    ):
        device = next(self.parameters()).device

        if isinstance(new_token_ids, dict):
            for k, v in new_token_ids.items():
                if torch.is_tensor(v):
                    new_token_ids[k] = v.to(device)
        elif torch.is_tensor(new_token_ids):
            new_token_ids = new_token_ids.to(device)

        # prefill
        past_key_values = NaiveCache(self.config.llm_config.num_hidden_layers)
        newlens = [0]
        new_rope = [0]

        # add images
        for image in images:
            generation_input, newlens, new_rope = self.prepare_vit_images(
                curr_kvlens=newlens,
                curr_rope=new_rope,
                images=[image],
                transforms=image_transform,
                new_token_ids=new_token_ids,
            )
            for k, v in generation_input.items():
                if torch.is_tensor(v):
                    generation_input[k] = v.to(device)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                past_key_values = self.forward_cache_update_vit(past_key_values, **generation_input)

        # add text
        generation_input, newlens, new_rope = self.prepare_prompts(
            curr_kvlens=newlens,
            curr_rope=new_rope,
            prompts=[prompt],
            tokenizer=tokenizer,
            new_token_ids=new_token_ids,
        )
        for k, v in generation_input.items():
            if torch.is_tensor(v):
                generation_input[k] = v.to(device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            past_key_values = self.forward_cache_update_text(past_key_values, **generation_input)

        # decode
        generation_input = self.prepare_start_tokens(newlens, new_rope, new_token_ids)
        for k, v in generation_input.items():
            if torch.is_tensor(v):
                generation_input[k] = v.to(device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            unpacked_latent = self.generate_text(
                past_key_values=past_key_values,
                max_length=max_length,
                do_sample=do_sample,
                temperature=temperature,
                end_token_id=new_token_ids['eos_token_id'],
                **generation_input,
            )
        output = tokenizer.decode(unpacked_latent[:,0])
        output = output.split('<|im_end|>')[0].split('<|im_start|>')[1]

        return output

    def print_debug_info(self, generate_input):
        """Print detailed debug information in an intuitive table format"""

        print("generate_input", generate_input)
