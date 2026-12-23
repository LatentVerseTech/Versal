# Copyright 2026
# SPDX-License-Identifier: Apache-2.0

"""Configuration for the isolated Qwen3.5 Mixture-of-Transformers backbone.

The defaults intentionally match ``Qwen/Qwen3.5-2B``'s text tower.  This
module does not register itself with AutoConfig and is not imported by the
legacy UAM modeling package, so adding it cannot change existing model loads.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Optional

try:
    from transformers.configuration_utils import PretrainedConfig
except ImportError:  # Keep architecture inspection usable without transformers.
    class PretrainedConfig:  # type: ignore[no-redef]
        model_type = ""

        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

        def to_dict(self):
            return dict(self.__dict__)


STRICT_QWEN35_BLOCK = (
    "linear_attention",
    "linear_attention",
    "linear_attention",
    "full_attention",
)


class Qwen35VisionConfig(PretrainedConfig):
    """Official Qwen3.5 vision-tower dimensions, kept local and opt-in."""

    model_type = "qwen3_5_vision"

    def __init__(
        self,
        depth: int = 24,
        hidden_size: int = 1024,
        hidden_act: str = "gelu_pytorch_tanh",
        intermediate_size: int = 4096,
        num_heads: int = 16,
        in_channels: int = 3,
        patch_size: int = 16,
        spatial_merge_size: int = 2,
        temporal_patch_size: int = 2,
        out_hidden_size: int = 2048,
        num_position_embeddings: int = 2304,
        initializer_range: float = 0.02,
        **kwargs,
    ):
        self.depth = depth
        self.hidden_size = hidden_size
        self.hidden_act = hidden_act
        self.intermediate_size = intermediate_size
        self.num_heads = num_heads
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.temporal_patch_size = temporal_patch_size
        self.out_hidden_size = out_hidden_size
        self.num_position_embeddings = num_position_embeddings
        self.initializer_range = initializer_range
        super().__init__(**kwargs)


class Qwen35MoTConfig(PretrainedConfig):
    """Strict Qwen3.5 text layout with independently sized ACT feed-forward layers.

    ``strict_layer_order=True`` enforces ``[GDN, GDN, GDN, Attention]`` for
    every four layers.  Small multiples-of-four configurations are supported
    for correctness tests; the defaults are the exact 24-layer 2B layout.
    """

    model_type = "qwen3_5_mot"
    keys_to_ignore_at_inference = ["past_key_values"]
    # Matches the official Qwen3.5 config.  These are valid multimodal RoPE
    # fields consumed by the model, not unknown generic RoPE arguments.
    ignore_keys_at_rope_validation = {"mrope_section", "mrope_interleaved"}

    def __init__(
        self,
        vocab_size: int = 248320,
        hidden_size: int = 2048,
        intermediate_size: int = 6144,
        action_intermediate_size: int = 0,
        action_hidden_size: int = 0,
        action_adaln: bool = True,
        action_expert_init: str = "auto",
        num_hidden_layers: int = 24,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 2,
        head_dim: int = 256,
        hidden_act: str = "silu",
        max_position_embeddings: int = 262144,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        tie_word_embeddings: bool = True,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        linear_conv_kernel_dim: int = 4,
        linear_key_head_dim: int = 128,
        linear_value_head_dim: int = 128,
        linear_num_key_heads: int = 16,
        linear_num_value_heads: int = 16,
        gdn_kernel_backend: str = "auto",
        gdn_chunk_size: int = 64,
        gdn_packed_execution_backend: str = "fused",
        gdn_routed_conv_backend: str = "auto",
        layer_types: Optional[Iterable[str]] = None,
        modalities: Iterable[str] = ("und", "act"),
        strict_layer_order: bool = True,
        freeze_und: bool = False,
        rope_parameters: Optional[dict] = None,
        pad_token_id: Optional[int] = None,
        bos_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = 248044,
        image_token_id: int = 248056,
        video_token_id: int = 248057,
        vision_start_token_id: int = 248053,
        vision_end_token_id: int = 248054,
        vision_config: Optional[Mapping] = None,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.action_hidden_size = action_hidden_size or hidden_size
        if not 0 < self.action_hidden_size <= hidden_size:
            raise ValueError("action_hidden_size must be in (0, hidden_size]")
        self.action_adaln = action_adaln
        self.intermediate_size = intermediate_size
        # Zero selects UND's FFN width; UAM's Qwen3.5 adapter defaults to 4096.
        if isinstance(action_intermediate_size, bool) or not isinstance(action_intermediate_size, int) or action_intermediate_size < 0:
            raise ValueError("action_intermediate_size must be a non-negative integer (0 = UND width)")
        self.action_intermediate_size = action_intermediate_size or intermediate_size
        equal_action_shape = (self.action_intermediate_size == intermediate_size
                              and self.action_hidden_size == hidden_size)
        if action_expert_init == "auto":
            action_expert_init = "copy_und" if equal_action_shape else "random"
        if action_expert_init not in {"copy_und", "random"}:
            raise ValueError("action_expert_init must be auto, copy_und, or random")
        if action_expert_init == "copy_und" and not equal_action_shape:
            raise ValueError("copy_und requires equal ACT/UND hidden and MLP widths; use random for a resized ACT expert")
        self.action_expert_init = action_expert_init
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.attn_output_gate = True
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id

        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_value_head_dim = linear_value_head_dim
        self.linear_num_key_heads = linear_num_key_heads
        self.linear_num_value_heads = linear_num_value_heads
        self.gdn_kernel_backend = gdn_kernel_backend
        self.gdn_chunk_size = gdn_chunk_size
        self.gdn_packed_execution_backend = gdn_packed_execution_backend
        self.gdn_routed_conv_backend = gdn_routed_conv_backend

        self.modalities = tuple(modalities)
        self.strict_layer_order = strict_layer_order
        # Legacy UAM compatibility: when enabled, UND token representations
        # and the UND expert stack are treated as frozen.  The legacy model
        # exposes this as ``config.freeze_und``; keep the same knob in the
        # isolated Qwen3.5 package without touching the old implementation.
        self.freeze_und = bool(freeze_und)
        if rope_parameters is None:
            rotary_pairs = int(head_dim * 0.25) // 2
            # Exact official split for the 256-dim Qwen3.5-2B head.  A balanced
            # split keeps deliberately tiny test configurations ergonomic.
            if rotary_pairs == 32:
                mrope_section = [11, 11, 10]
            else:
                base, remainder = divmod(rotary_pairs, 3)
                mrope_section = [base + int(i < remainder) for i in range(3)]
            rope_parameters = {
                "mrope_interleaved": True,
                "mrope_section": mrope_section,
                "rope_type": "default",
                "rope_theta": 10_000_000.0,
                "partial_rotary_factor": 0.25,
            }
        self.rope_parameters = dict(rope_parameters)
        self.vision_config = Qwen35VisionConfig(
            **(dict(vision_config) if vision_config is not None else {})
        )

        if layer_types is None:
            layer_types = [
                STRICT_QWEN35_BLOCK[i % len(STRICT_QWEN35_BLOCK)]
                for i in range(num_hidden_layers)
            ]
        self.layer_types = list(layer_types)
        self._validate_mot_layout()

        # Qwen3.5-2B has no sparse MoE in the language tower.  Keeping these
        # compatibility fields makes official text configs easier to adapt.
        self.mlp_only_layers = []
        self.mtp_num_hidden_layers = 1
        self.mtp_use_dedicated_embeddings = False
        self.mamba_ssm_dtype = "float32"

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    def _validate_mot_layout(self) -> None:
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                "layer_types must contain exactly num_hidden_layers entries "
                f"({len(self.layer_types)} != {self.num_hidden_layers})"
            )
        if self.strict_layer_order:
            if self.num_hidden_layers % 4:
                raise ValueError(
                    "strict Qwen3.5 layer order requires num_hidden_layers "
                    "to be a multiple of four"
                )
            expected = [
                STRICT_QWEN35_BLOCK[i % len(STRICT_QWEN35_BLOCK)]
                for i in range(self.num_hidden_layers)
            ]
            if self.layer_types != expected:
                raise ValueError(
                    "strict Qwen3.5 order is [GDN, GDN, GDN, Attention] "
                    "repeated for every four layers"
                )
        if tuple(self.modalities) != ("und", "act"):
            raise ValueError(
                "Qwen3.5 VLA requires modalities=('und', 'act'); GEN is unsupported"
            )
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_key_value_heads must divide num_attention_heads")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError(
                "linear_num_value_heads must be divisible by "
                "linear_num_key_heads"
            )
        if self.gdn_kernel_backend not in {"auto", "fla", "torch"}:
            raise ValueError("gdn_kernel_backend must be 'auto', 'fla', or 'torch'")
        if self.gdn_chunk_size <= 0:
            raise ValueError("gdn_chunk_size must be positive")
        if self.gdn_packed_execution_backend not in {"fused", "route_run_reference"}:
            raise ValueError(
                "gdn_packed_execution_backend must be 'fused' or 'route_run_reference'"
            )
        if self.gdn_routed_conv_backend not in {"auto", "triton", "torch"}:
            raise ValueError(
                "gdn_routed_conv_backend must be 'auto', 'triton', or 'torch'"
            )
        rotary_dim = int(
            self.head_dim * self.rope_parameters.get("partial_rotary_factor", 1.0)
        )
        if rotary_dim % 2:
            raise ValueError("the partial rotary dimension must be even")
        mrope_section = self.rope_parameters.get("mrope_section")
        if mrope_section is not None and sum(mrope_section) != rotary_dim // 2:
            raise ValueError(
                "sum(mrope_section) must equal half the partial rotary dimension"
            )

    @classmethod
    def qwen35_2b(cls, **overrides) -> "Qwen35MoTConfig":
        """Construct the exact Qwen3.5-2B text-tower layout."""

        return cls(**overrides)


# Keep the official spelling available without forcing it on local filenames.
Qwen3_5MoTConfig = Qwen35MoTConfig


__all__ = [
    "Qwen35MoTConfig",
    "Qwen3_5MoTConfig",
    "Qwen35VisionConfig",
    "STRICT_QWEN35_BLOCK",
]
