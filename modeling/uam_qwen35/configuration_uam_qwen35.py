"""Local configuration adapters; no Transformers registry or legacy overrides."""
import json
from pathlib import Path

from modeling.bagelvla.bagel import BagelConfig as LegacyConfig
from .configuration_qwen35_mot import Qwen35MoTConfig, Qwen35VisionConfig


def official_config(path):
    payload = json.loads((Path(path) / "config.json").read_text())
    if payload.get("model_type") != "qwen3_5":
        raise ValueError(f"Expected an official Qwen3.5 checkpoint at {path}")
    return payload


class UAMQwen35TextConfig(Qwen35MoTConfig):
    model_type = "uam_qwen35_text"

    def __init__(self, action_intermediate_size=4096, action_expert_init="random", action_hidden_size=None,
                 layer_module="Qwen35MoTDecoderLayer", moe_act=True,
                 action_dim=38, use_proprio=True, proprio_dim=20,
                 use_intrinsic=True, intrinsic_dim=4,
                 use_wrist_extrinsic=True, wrist_extrinsic_dim=9,
                 use_wrist_intrinsic=True, wrist_intrinsic_dim=4,
                 **kwargs):
        super().__init__(action_hidden_size=min(1024, kwargs.get("hidden_size", 2048)) if action_hidden_size is None else action_hidden_size,
                         action_intermediate_size=action_intermediate_size,
                         action_expert_init=action_expert_init, **kwargs)
        self.layer_module = layer_module
        self.moe_act = moe_act
        self.action_dim = action_dim
        self.use_proprio, self.proprio_dim = use_proprio, proprio_dim
        self.use_intrinsic, self.intrinsic_dim = use_intrinsic, intrinsic_dim
        self.use_wrist_extrinsic, self.wrist_extrinsic_dim = use_wrist_extrinsic, wrist_extrinsic_dim
        self.use_wrist_intrinsic, self.wrist_intrinsic_dim = use_wrist_intrinsic, wrist_intrinsic_dim
        self.qk_norm = True

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        payload = official_config(path)
        text = dict(payload["text_config"])
        for key in ("model_type", "dtype", "architectures"):
            text.pop(key, None)
        for key in ("image_token_id", "video_token_id", "vision_start_token_id",
                    "vision_end_token_id", "tie_word_embeddings"):
            if key in payload:
                text[key] = payload[key]
        text.update(vision_config=payload["vision_config"], **kwargs)
        config = cls(**text)
        config._name_or_path = str(path)
        return config


class UAMQwen35VisionConfig(Qwen35VisionConfig):
    model_type = "uam_qwen35_vision"

    def __init__(self, input_patch_size=None, max_num_patches_per_side=70, **kwargs):
        super().__init__(**kwargs)
        self.input_patch_size = self.patch_size * self.spatial_merge_size
        if input_patch_size not in (None, self.input_patch_size):
            raise ValueError("input_patch_size must be patch_size * spatial_merge_size")
        self.max_num_patches_per_side = max_num_patches_per_side

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        values = dict(official_config(path)["vision_config"])
        values.pop("model_type", None)
        return cls(**(values | kwargs))


class UAMQwen35Config(LegacyConfig):
    model_type = "uam_qwen35"

    def __init__(self, visual_gen=False, llm_config=None, vit_config=None, **kwargs):
        if visual_gen:
            raise ValueError("uam_qwen35 has only VLM/ACT experts; set visual_gen=False")
        if isinstance(llm_config, dict):
            llm_config = UAMQwen35TextConfig(**llm_config)
        if isinstance(vit_config, dict):
            vit_config = UAMQwen35VisionConfig(**vit_config)
        super().__init__(visual_gen=False, llm_config=llm_config, vit_config=vit_config, **kwargs)
