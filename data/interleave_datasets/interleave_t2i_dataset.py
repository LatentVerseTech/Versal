# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

import torch

from ..distributed_iterable_dataset import DistributedIterableDataset
from ..action_space import UnifiedActionSpace


class InterleavedBaseIterableDataset(DistributedIterableDataset):
    """Base helper for constructing multimodal interleaved token sequences."""

    def _init_data(self):
        return {
            "sequence_plan": [],
            "text_ids_list": [],
            "image_tensor_list": [],
            "action_tensor_list": [],
            "action_loss_dim_mask_list": [],
            "intrinsic_tensor_list": [],
            "wrist_extrinsic_tensor_list": [],
            "wrist_intrinsic_tensor_list": [],
            "proprio_tensor_list": [],
            "noised_image_tensor_list": [],
            "num_tokens": 0,
        }

    def _set_action_space(self, action_space_args=None):
        self.action_space = UnifiedActionSpace.from_config(action_space_args)

    def _prepare_action(self, action):
        if not hasattr(self, "action_space"):
            self._set_action_space(None)
        if self.action_space is None:
            action_tensor = torch.as_tensor(action, dtype=torch.float32)
            if action_tensor.ndim == 1:
                action_tensor = action_tensor.unsqueeze(0)
            return action_tensor, None
        return self.action_space.transform(action)

    def _add_text(self, data, text, need_loss, enable_cfg=True, next_token_label=None):
        text_ids = self.tokenizer.encode(text)
        data["num_tokens"] += len(text_ids)
        data["text_ids_list"].append(text_ids)
        special_token_loss = 1 if next_token_label is not None else 0
        data["sequence_plan"].append(
            {
                "type": "text",
                "enable_cfg": int(enable_cfg),
                "loss": int(need_loss),
                "special_token_loss": special_token_loss,
                "special_token_label": next_token_label,
            }
        )
        return data

    def _add_image(
        self,
        data,
        image,
        need_loss,
        need_vae,
        need_vit,
        enable_cfg=True,
        special_token_label=None,
        need_vae_type="clean",
        noised_image_type="noised_image",
        frame0_image=None,
        force_dropout=False,
    ):
        assert need_loss or need_vae or need_vit
        assert need_vae_type in ["clean", "pure_noise", "frame0"]
        if force_dropout and (need_loss or need_vae or not need_vit):
            raise ValueError("force_dropout is only supported for a ViT-only input")
        if need_vae_type == "frame0":
            assert frame0_image is not None and noised_image_type == "frame0" and not need_vit

        if need_loss:
            data["sequence_plan"].append(
                {
                    "type": "vae_image",
                    "enable_cfg": 0,
                    "loss": 1,
                    "special_token_loss": 0,
                    "special_token_label": None,
                    "vae_type": noised_image_type,
                }
            )
            image_tensor = self.transform(image)
            height, width = image_tensor.shape[1:]
            data["num_tokens"] += width * height // self.transform.stride ** 2
            data["image_tensor_list"].append(image_tensor)
            if noised_image_type == "frame0":
                image_tensor_frame0 = self.transform(frame0_image)
                data["noised_image_tensor_list"].append(image_tensor_frame0)

        if need_vae:
            data["sequence_plan"].append(
                {
                    "type": "vae_image",
                    "enable_cfg": int(enable_cfg),
                    "loss": 0,
                    "special_token_loss": 0,
                    "special_token_label": None,
                    "vae_type": need_vae_type,
                }
            )
            src = frame0_image if need_vae_type == "frame0" else image
            image_tensor = self.transform(src)
            height, width = image_tensor.shape[1:]
            data["num_tokens"] += width * height // self.transform.stride ** 2
            data["image_tensor_list"].append(image_tensor.clone())

        if need_vit:
            data["sequence_plan"].append(
                {
                    "type": "vit_image",
                    "enable_cfg": int(enable_cfg),
                    "loss": 0,
                    "special_token_loss": 0,
                    "special_token_label": None,
                    "force_dropout": bool(force_dropout),
                    "has_payload": not force_dropout,
                    "attention_mode": getattr(self, "vit_attention_mode", "full"),
                }
            )
            if not force_dropout:
                vit_image_tensor = self.vit_transform(image)
                height, width = vit_image_tensor.shape[1:]
                data["num_tokens"] += width * height // self.vit_transform.stride ** 2
                data["image_tensor_list"].append(vit_image_tensor)

        return data

    def _add_intrinsic(self, data, intrinsic, *, split_start=True, split_end=True):
        data["sequence_plan"].append(
            {
                "type": "intrinsic",
                "enable_cfg": 0,
                "loss": 0,
                "special_token_loss": 0,
                "special_token_label": None,
                "split_start": bool(split_start),
                "split_end": bool(split_end),
                "attention_mode": "full",
            }
        )
        intrinsic_tensor = torch.tensor(intrinsic, dtype=torch.float32)
        if intrinsic_tensor.ndim == 1:
            intrinsic_tensor = intrinsic_tensor.unsqueeze(0)
        if intrinsic_tensor.ndim != 2 or len(intrinsic_tensor) != 1:
            raise ValueError("intrinsic must produce exactly one [dim] token")
        data["num_tokens"] += 1
        data["intrinsic_tensor_list"].append(intrinsic_tensor)
        return data

    def _add_wrist_extrinsic(
        self,
        data,
        wrist_extrinsic,
        *,
        side: str,
        split_start=False,
        split_end=False,
        force_dropout=False,
    ):
        data["sequence_plan"].append(
            {
                "type": "wrist_extrinsic",
                "side": side,
                "enable_cfg": 0,
                "loss": 0,
                "special_token_loss": 0,
                "special_token_label": None,
                "split_start": bool(split_start),
                "split_end": bool(split_end),
                "attention_mode": "full",
                "force_dropout": bool(force_dropout),
                "has_payload": not force_dropout,
            }
        )
        if not force_dropout:
            tensor = torch.tensor(wrist_extrinsic, dtype=torch.float32)
            if tensor.ndim == 1:
                tensor = tensor.unsqueeze(0)
            if tensor.ndim != 2 or len(tensor) != 1:
                raise ValueError("wrist_extrinsic must produce exactly one [dim] token")
            data["num_tokens"] += 1
            data["wrist_extrinsic_tensor_list"].append(tensor)
        return data

    def _add_wrist_intrinsic(
        self,
        data,
        wrist_intrinsic,
        *,
        side: str,
        split_start=False,
        split_end=False,
        force_dropout=False,
    ):
        data["sequence_plan"].append(
            {
                "type": "wrist_intrinsic",
                "side": side,
                "enable_cfg": 0,
                "loss": 0,
                "special_token_loss": 0,
                "special_token_label": None,
                "split_start": bool(split_start),
                "split_end": bool(split_end),
                "attention_mode": "full",
                "force_dropout": bool(force_dropout),
                "has_payload": not force_dropout,
            }
        )
        if not force_dropout:
            tensor = torch.tensor(wrist_intrinsic, dtype=torch.float32)
            if tensor.ndim == 1:
                tensor = tensor.unsqueeze(0)
            if tensor.ndim != 2 or len(tensor) != 1:
                raise ValueError("wrist_intrinsic must produce exactly one [dim] token")
            data["num_tokens"] += 1
            data["wrist_intrinsic_tensor_list"].append(tensor)
        return data

    def _add_proprio(self, data, proprio, *, split_start=True, split_end=True):
        data["sequence_plan"].append(
            {
                "type": "proprio",
                "enable_cfg": 0,
                "loss": 0,
                "special_token_loss": 0,
                "special_token_label": None,
                "split_start": bool(split_start),
                "split_end": bool(split_end),
                "attention_mode": "full",
            }
        )
        proprio_tensor = torch.tensor(proprio, dtype=torch.float32)
        if proprio_tensor.ndim == 1:
            proprio_tensor = proprio_tensor.unsqueeze(0)
        data["num_tokens"] += len(proprio_tensor)
        data["proprio_tensor_list"].append(proprio_tensor)
        return data

    def _add_action(
        self,
        data,
        action,
        need_loss,
        enable_cfg=False,
        special_token_label=None,
        action_loss_dim_mask=None,
        split_start=True,
        split_end=True,
    ):
        data["sequence_plan"].append(
            {
                "type": "action",
                "enable_cfg": 0,
                "loss": int(bool(need_loss)),
                "special_token_loss": 0,
                "special_token_label": None,
                "split_start": bool(split_start),
                "split_end": bool(split_end),
                "attention_mode": "noise",
            }
        )
        action_tensor, mapped_loss_mask = self._prepare_action(action)
        if action_loss_dim_mask is None:
            action_loss_dim_mask = mapped_loss_mask
        elif mapped_loss_mask is not None:
            action_loss_dim_mask = (
                torch.as_tensor(action_loss_dim_mask, dtype=torch.float32)
                * mapped_loss_mask
            )
        else:
            action_loss_dim_mask = torch.as_tensor(action_loss_dim_mask, dtype=torch.float32)
        data["num_tokens"] += len(action_tensor)
        data["action_tensor_list"].append(action_tensor)
        data["action_loss_dim_mask_list"].append(action_loss_dim_mask)
        return data
