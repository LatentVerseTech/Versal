"""Opt-in Qwen3.5 VLM + action backend. No global model monkey patches."""
from .configuration_uam_qwen35 import (
    UAMQwen35Config as BagelConfig, UAMQwen35TextConfig as Qwen2Config,
    UAMQwen35VisionConfig as SiglipVisionConfig,
)
from .modeling_text import UAMQwen35ForCausalLM as Qwen2ForCausalLM, NaiveCache
from .modeling_vision import UAMQwen35VisionModel as SiglipVisionModel
from .modeling_uam_qwen35 import UAMQwen35 as Bagel
from .modeling_qwen35_mot import Qwen35MoTDecoderLayer
from .vision_qwen35_mot import Qwen3_5VisionBlock as SiglipEncoderLayer
from .vision_qwen35_mot import Qwen3_5VisionModel as SiglipVisionTransformer
from .sequence import build_packed_training_sequence

Qwen2DecoderLayer = Qwen2MoTDecoderLayer = Qwen35MoTDecoderLayer


def validate_training_args(model_args, training_args):
    if training_args.visual_gen or training_args.finetune_from_hf:
        raise ValueError("uam_qwen35 requires --visual_gen False --finetune_from_hf False")
    if model_args.vit_patch_size != 32 or model_args.interpolate_pos:
        raise ValueError("uam_qwen35 requires --vit_patch_size 32 --interpolate_pos False")
    if model_args.llm_path.rstrip("/") != model_args.vit_path.rstrip("/"):
        raise ValueError("Qwen3.5 text and vision must load the same official checkpoint")
    if not model_args.llm_qk_norm:
        raise ValueError("Qwen3.5 requires QK norm")
    if training_args.action_pred and not model_args.moe_act:
        raise ValueError("Qwen3.5 VLA requires --moe_act True")
    if model_args.layer_module not in ("Qwen35MoTDecoderLayer", "Qwen2MoTDecoderLayer"):
        raise ValueError("Select --layer_module Qwen35MoTDecoderLayer")
