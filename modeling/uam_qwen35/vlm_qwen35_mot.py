# Copyright 2026
# SPDX-License-Identifier: Apache-2.0

"""Complete opt-in Qwen3.5 Vision + full-depth MoT text model.

This module is intentionally additive.  It does not replace the existing
BAGEL/Qwen2/SigLIP classes; callers must explicitly construct
``Qwen35MoTVLM``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn

try:
    from transformers.utils import ModelOutput
except ImportError:  # pragma: no cover
    class ModelOutput:  # type: ignore[no-redef]
        pass

from .configuration_qwen35_mot import Qwen35MoTConfig
from .modeling_qwen35_mot import Qwen35MoTModel
from .vision_qwen35_mot import Qwen3_5VisionModel


@dataclass
class Qwen35MoTVLMOutput(ModelOutput):
    last_hidden_state: torch.Tensor = None
    logits: Optional[torch.Tensor] = None
    past_key_values: object = None
    rope_deltas: Optional[torch.Tensor] = None


class Qwen35MoTVLM(nn.Module):
    """Qwen3.5-2B VLM with official vision and complete UND/GEN/ACT text MoT."""

    config_class = Qwen35MoTConfig
    main_input_name = "input_ids"

    def __init__(self, config: Qwen35MoTConfig):
        super().__init__()
        self.config = config
        self.visual = Qwen3_5VisionModel(config.vision_config)
        self.language_model = Qwen35MoTModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.language_model.embed_tokens.weight
        self.rope_deltas: Optional[torch.Tensor] = None

    @classmethod
    def from_pretrained(cls, model_path: str, *args, **kwargs):
        """Load an official Qwen3.5 checkpoint into the opt-in MoT VLM.

        This mirrors the common HF constructor spelling while keeping the
        checkpoint audit explicit.  ``AutoProcessor`` remains a separate
        object, as in the upstream multimodal API.
        """

        if args:
            raise TypeError("positional from_pretrained arguments are not supported")
        dtype = kwargs.pop("torch_dtype", kwargs.pop("dtype", torch.bfloat16))
        device_map = kwargs.pop("device_map", None)
        device = kwargs.pop("device", device_map if device_map is not None else "cpu")
        if isinstance(device, Mapping):
            raise TypeError("device_map dictionaries are not supported by the opt-in MoT loader")
        if device == "auto":
            raise TypeError("device_map='auto' is not supported; pass device='cuda:0' explicitly")
        gdn_kernel_backend = kwargs.pop("gdn_kernel_backend", "auto")
        freeze_und = bool(kwargs.pop("freeze_und", False))
        kwargs.pop("local_files_only", None)
        if kwargs:
            raise TypeError(f"unsupported from_pretrained options: {sorted(kwargs)}")
        from .qa import config_from_official_checkpoint, load_official_checkpoint_weights

        config = config_from_official_checkpoint(
            model_path,
            gdn_kernel_backend=gdn_kernel_backend,
            freeze_und=freeze_und,
        )
        previous_dtype = torch.get_default_dtype()
        device_obj = torch.device(device)
        try:
            torch.set_default_dtype(dtype)
            with torch.device(device_obj):
                model = cls(config)
        finally:
            torch.set_default_dtype(previous_dtype)
        model.checkpoint_audit = load_official_checkpoint_weights(
            model, model_path, map_location=device_obj
        )
        model.to(device=device_obj, dtype=dtype)
        return model

    def set_freeze_und(self, enabled: bool = True) -> None:
        """Delegate the legacy UAM freeze switch to the language backbone."""

        self.config.freeze_und = bool(enabled)
        self.language_model.set_freeze_und(enabled)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.language_model.embed_tokens

    def get_output_embeddings(self) -> nn.Linear:
        """Return the tied/untied LM head, matching the HF causal-LM API."""

        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    def can_generate(self) -> bool:
        """Compatibility hook used by Transformers generation utilities."""

        return True

    @property
    def generation_config(self):
        # Keep this lazy: importing GenerationConfig must not become a hard
        # dependency for the training-only/minimal architecture tests.
        try:
            from transformers import GenerationConfig

            return GenerationConfig(
                bos_token_id=self.config.bos_token_id,
                eos_token_id=self.config.eos_token_id,
                pad_token_id=self.config.pad_token_id,
            )
        except Exception:  # pragma: no cover - lean environments
            return None

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        *,
        do_sample: bool,
        temperature: float,
        top_p: float,
    ) -> torch.Tensor:
        """Greedy/top-p token selection shared by ``generate`` and QA tests."""

        if not do_sample:
            return logits.argmax(dim=-1, keepdim=True)
        if temperature <= 0:
            raise ValueError("temperature must be > 0 when do_sample=True")
        if not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        logits = logits / float(temperature)
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
            remove = cumulative - torch.softmax(sorted_logits, dim=-1) >= float(top_p)
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf"))
            logits.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)
        return torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        attention_mask: Optional[torch.Tensor] = None,
        **model_kwargs: Any,
    ) -> dict[str, Any]:
        """Small HF-compatible input preparation hook.

        The first call consumes the full multimodal prompt.  Once the hybrid
        cache exists, only the newest text token is sent and visual tensors are
        omitted, exactly as the official Qwen3.5 generation path does.
        """

        if past_key_values is not None:
            input_ids = input_ids[:, -1:]
            for key in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw", "mm_token_type_ids"):
                model_kwargs.pop(key, None)
        model_kwargs.update(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        return model_kwargs

    @torch.no_grad()
    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        max_new_tokens: Optional[int] = 128,
        max_length: Optional[int] = None,
        eos_token_id: Optional[int | Sequence[int]] = None,
        pad_token_id: Optional[int] = None,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        use_cache: bool = True,
        return_dict_in_generate: bool = False,
        **kwargs: Any,
    ):
        """Autoregressive QA generation with the hybrid UND cache.

        This deliberately implements the narrow decoder-only contract needed
        for normal text/image QA.  It keeps the original packed MoT training
        path untouched, while making the opt-in model usable with the same
        ``processor(...); model.generate(**inputs)`` flow as the official
        Qwen3.5 model.  Beam search is not silently approximated: unsupported
        generation options raise a clear error.
        """

        if input_ids is None:
            raise ValueError("input_ids is required for generation")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.shape[0] != 1:
            raise ValueError(
                "Qwen35MoT hybrid-cache generation currently supports batch_size=1; "
                "use the packed training path for batched MoT sequences"
            )
        unsupported = {key for key in kwargs if key not in {"labels"}}
        if unsupported:
            raise TypeError(f"unsupported generation arguments: {sorted(unsupported)}")
        if max_length is not None:
            max_new_tokens = max(0, int(max_length) - int(input_ids.shape[1]))
        if max_new_tokens is None or int(max_new_tokens) < 0:
            raise ValueError("max_new_tokens must be non-negative")
        max_new_tokens = int(max_new_tokens)
        if not use_cache:
            raise ValueError("Qwen35MoT QA generation requires use_cache=True")

        # Processor outputs are CPU tensors by default.  Move only tensors to
        # the model's device; this also works for a manually assembled QA call.
        try:
            model_device = next(self.parameters()).device
        except StopIteration:  # pragma: no cover - parameterless test doubles
            model_device = input_ids.device

        def move(value):
            return value.to(model_device) if isinstance(value, torch.Tensor) else value

        input_ids = input_ids.to(device=model_device)
        attention_mask = move(attention_mask)
        pixel_values = move(pixel_values)
        pixel_values_videos = move(pixel_values_videos)
        image_grid_thw = move(image_grid_thw)
        video_grid_thw = move(video_grid_thw)
        mm_token_type_ids = move(mm_token_type_ids)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, device=model_device)

        eos_ids = eos_token_id
        if eos_ids is None:
            eos_ids = getattr(self.config, "eos_token_id", None)
        if isinstance(eos_ids, int):
            eos_ids = (eos_ids,)
        elif eos_ids is not None:
            eos_ids = tuple(int(token) for token in eos_ids)
        generated = input_ids
        if max_new_tokens == 0:
            return {"sequences": generated, "past_key_values": None} if return_dict_in_generate else generated

        # Keep multimodal tensors on the first call only.  The subsequent
        # calls use the cache and a one-token input, so visual features are not
        # recomputed and the image tokens do not get appended to the cache.
        output = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            use_cache=use_cache,
            return_dict=True,
        )
        past = output.past_key_values
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=model_device)
        for _ in range(max_new_tokens):
            next_token = self._sample_next_token(
                output.logits[:, -1, :],
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
            )
            if eos_ids:
                is_eos = torch.zeros_like(finished)
                for token in eos_ids:
                    is_eos |= next_token[:, 0].eq(token)
                if pad_token_id is not None:
                    next_token = torch.where(
                        finished[:, None],
                        torch.full_like(next_token, int(pad_token_id)),
                        next_token,
                    )
                finished |= is_eos
            generated = torch.cat((generated, next_token), dim=1)
            if finished.all():
                break
            output = self.forward(
                input_ids=next_token,
                past_key_values=past,
                use_cache=use_cache,
                return_dict=True,
            )
            past = output.past_key_values
        if return_dict_in_generate:
            return {"sequences": generated, "past_key_values": past}
        return generated

    @torch.no_grad()
    def chat(
        self,
        processor,
        messages: Sequence[Mapping[str, Any]],
        *,
        return_full_text: bool = False,
        **generation_kwargs: Any,
    ) -> str:
        """Run the standard Qwen3.5 processor/chat-template QA flow."""

        model_inputs = processor.apply_chat_template(
            list(messages),
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        generated = self.generate(**dict(model_inputs), **generation_kwargs)
        prompt_length = int(model_inputs["input_ids"].shape[1])
        ids = generated if return_full_text else generated[:, prompt_length:]
        return processor.batch_decode(
            ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

    def get_image_features(
        self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor
    ) -> Tuple[torch.Tensor, ...]:
        pixel_values = pixel_values.to(dtype=self.visual.dtype)
        output = self.visual(pixel_values, image_grid_thw, return_dict=True)
        split_sizes = (
            image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2
        ).tolist()
        return tuple(torch.split(output.pooler_output, split_sizes))

    def get_video_features(
        self, pixel_values_videos: torch.Tensor, video_grid_thw: torch.Tensor
    ) -> Tuple[torch.Tensor, ...]:
        return self.get_image_features(pixel_values_videos, video_grid_thw)

    def get_placeholder_mask(
        self,
        input_ids: Optional[torch.Tensor],
        inputs_embeds: torch.Tensor,
        image_features: Optional[torch.Tensor] = None,
        video_features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if input_ids is None:
            image_token = self.get_input_embeddings()(
                torch.full(
                    (), self.config.image_token_id,
                    dtype=torch.long,
                    device=inputs_embeds.device,
                )
            )
            video_token = self.get_input_embeddings()(
                torch.full(
                    (), self.config.video_token_id,
                    dtype=torch.long,
                    device=inputs_embeds.device,
                )
            )
            image_mask = (inputs_embeds == image_token).all(-1)
            video_mask = (inputs_embeds == video_token).all(-1)
        else:
            image_mask = input_ids == self.config.image_token_id
            video_mask = input_ids == self.config.video_token_id

        image_mask = image_mask.unsqueeze(-1).to(inputs_embeds.device)
        video_mask = video_mask.unsqueeze(-1).to(inputs_embeds.device)
        if image_features is not None:
            if image_mask.sum() * inputs_embeds.shape[-1] != image_features.numel():
                raise ValueError(
                    "image placeholder count does not match image feature count"
                )
        if video_features is not None:
            if video_mask.sum() * inputs_embeds.shape[-1] != video_features.numel():
                raise ValueError(
                    "video placeholder count does not match video feature count"
                )
        return image_mask, video_mask

    def get_vision_position_ids(
        self,
        start_position: int,
        grid_thw: torch.Tensor,
        spatial_merge_size: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        spatial_merge_size = (
            self.visual.spatial_merge_size
            if spatial_merge_size is None
            else spatial_merge_size
        )
        t, h, w = [int(x) for x in grid_thw.tolist()]
        grid_t = t
        grid_h = h // spatial_merge_size
        grid_w = w // spatial_merge_size
        temporal = torch.arange(grid_t, device=device)
        height = torch.arange(grid_h, device=device) + start_position
        width = torch.arange(grid_w, device=device) + start_position
        t_ids, h_ids, w_ids = torch.meshgrid(
            temporal, height, width, indexing="ij"
        )
        positions = torch.stack((t_ids, h_ids, w_ids), dim=0).reshape(3, -1)
        positions[0] += start_position
        return positions

    def get_rope_index(
        self,
        input_ids: torch.Tensor,
        mm_token_type_ids: torch.Tensor,
        image_grid_thw: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # This is the official Qwen3.5/Qwen3-VL MRoPE grouping algorithm.
        if video_grid_thw is not None:
            video_grid_thw = torch.repeat_interleave(
                video_grid_thw, video_grid_thw[:, 0], dim=0
            ).clone()
            video_grid_thw[:, 0] = 1
        merge = self.visual.spatial_merge_size
        position_ids = torch.zeros(
            3,
            input_ids.shape[0],
            input_ids.shape[1],
            dtype=torch.long,
            device=input_ids.device,
        )
        grid_iters = {
            1: iter(image_grid_thw) if image_grid_thw is not None else None,
            2: iter(video_grid_thw) if video_grid_thw is not None else None,
        }
        rope_deltas = []
        for batch_idx, ids in enumerate(input_ids):
            types = mm_token_type_ids[batch_idx]
            if attention_mask is not None:
                active = attention_mask[batch_idx].bool()
                ids = ids[active]
                types = types[active]
            groups = []
            start = 0
            values = types.tolist()
            for idx in range(1, len(values) + 1):
                if idx == len(values) or values[idx] != values[start]:
                    groups.append((values[start], start, idx))
                    start = idx
            current_pos = 0
            pieces = []
            for modality, start_idx, end_idx in groups:
                if modality == 0:
                    length = end_idx - start_idx
                    pieces.append(
                        torch.arange(length, device=input_ids.device)
                        .view(1, -1)
                        .expand(3, -1)
                        + current_pos
                    )
                    current_pos += length
                elif modality in (1, 2):
                    grid = next(grid_iters[modality])
                    vision_pos = self.get_vision_position_ids(
                        current_pos, grid, merge, input_ids.device
                    )
                    pieces.append(vision_pos)
                    current_pos += max(int(grid[1]), int(grid[2])) // merge
                else:
                    raise ValueError(f"unknown multimodal token type {modality}")
            local_positions = torch.cat(pieces, dim=1)
            if attention_mask is None:
                position_ids[:, batch_idx] = local_positions
            else:
                position_ids[:, batch_idx, attention_mask[batch_idx].bool()] = (
                    local_positions
                )
            rope_deltas.append(local_positions.max() + 1 - len(ids))
        return position_ids, torch.stack(rope_deltas).to(input_ids.device).unsqueeze(1)

    def get_packed_policy_rope_index(
        self,
        *,
        legacy_position_ids: torch.Tensor,
        sample_lens: Sequence[int],
        vision_token_indexes: torch.Tensor,
        vision_token_seqlens: torch.Tensor,
        vision_grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Lift Verse's scalar policy timeline into official Qwen3.5 MRoPE.

        Verse intentionally gives every token in a VAE/action block the same
        scalar position.  Preserve that policy-time convention on all three
        axes, but replace Qwen ViT token positions with the official temporal,
        height and width coordinates.  The vision start/end delimiters consume
        normal text positions, so later policy positions are shifted by the
        spatial span consumed by each image.
        """

        legacy = legacy_position_ids.to(dtype=torch.long).flatten()
        sample_lens = [int(length) for length in sample_lens]
        if sum(sample_lens) != legacy.numel():
            raise ValueError("sample_lens must cover legacy_position_ids")
        indexes = vision_token_indexes.to(
            device=legacy.device, dtype=torch.long
        ).flatten()
        seqlens = vision_token_seqlens.to(dtype=torch.long).flatten().tolist()
        grids = vision_grid_thw.to(device=legacy.device, dtype=torch.long)
        if len(seqlens) != grids.shape[0]:
            raise ValueError("vision_token_seqlens must contain one length per grid")
        if sum(int(length) for length in seqlens) != indexes.numel():
            raise ValueError("vision_token_seqlens must cover vision_token_indexes")

        positions = legacy.unsqueeze(0).expand(3, -1).clone()
        merge = int(self.visual.spatial_merge_size)
        image_idx = index_cursor = 0
        sample_start = 0
        for sample_len in sample_lens:
            sample_end = sample_start + sample_len
            write_cursor = sample_start
            extra = 0
            while image_idx < len(seqlens):
                length = int(seqlens[image_idx])
                image_start = int(indexes[index_cursor].item())
                if image_start >= sample_end:
                    break
                image_end = image_start + length
                if image_start <= sample_start or image_end >= sample_end:
                    raise ValueError(
                        "each Verse ViT segment must have start/end delimiter tokens "
                        "inside one sample"
                    )
                expected_indexes = torch.arange(
                    image_start,
                    image_end,
                    device=legacy.device,
                    dtype=torch.long,
                )
                actual_indexes = indexes[index_cursor : index_cursor + length]
                if not torch.equal(actual_indexes, expected_indexes):
                    raise ValueError("each image's vision token indexes must be contiguous")

                positions[:, write_cursor:image_start] = (
                    legacy[write_cursor:image_start].unsqueeze(0) + extra
                )
                image_position = int(legacy[image_start - 1].item()) + extra + 1
                grid = grids[image_idx]
                vision_positions = self.get_vision_position_ids(
                    image_position,
                    grid,
                    spatial_merge_size=merge,
                    device=legacy.device,
                )
                if vision_positions.shape[1] != length:
                    raise ValueError(
                        "vision grid produces a different number of merged tokens "
                        "than vit_token_seqlens"
                    )
                positions[:, image_start:image_end] = vision_positions

                spatial_span = max(int(grid[1]), int(grid[2])) // merge
                extra += spatial_span + 1
                write_cursor = image_end
                index_cursor += length
                image_idx += 1

            positions[:, write_cursor:sample_end] = (
                legacy[write_cursor:sample_end].unsqueeze(0) + extra
            )
            sample_start = sample_end
        if image_idx != len(seqlens) or index_cursor != indexes.numel():
            raise ValueError("vision token segments fall outside sample_lens")
        return positions

    def _causal_masks(
        self,
        batch_size: int,
        sequence_length: int,
        past_tokens: int,
        attention_mask: Optional[torch.Tensor],
        device,
    ):
        if attention_mask is None:
            return None
        if not self.training and batch_size == 1 and attention_mask.ndim == 2:
            # Preserve the padding labels for GDN. The all-UND decoder builds
            # its causal attention graph separately from this 1-D mask.
            return [attention_mask[0]]
        masks = []
        key_length = past_tokens + sequence_length
        query_positions = torch.arange(
            past_tokens, past_tokens + sequence_length, device=device
        )
        key_positions = torch.arange(key_length, device=device)
        for batch_idx in range(batch_size):
            allowed = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
            padding = attention_mask[batch_idx, -key_length:].bool()
            if padding.shape[0] < key_length:
                padding = torch.cat(
                    (
                        torch.ones(
                            key_length - padding.shape[0],
                            dtype=torch.bool,
                            device=device,
                        ),
                        padding,
                    )
                )
            allowed &= padding[None, :]
            masks.append(allowed)
        return masks

    @torch.no_grad()
    def load_official_vlm_state_dict(
        self,
        state_dict: Mapping[str, torch.Tensor],
        strict: bool = True,
        copy_to_branches: bool = True,
    ):
        """Load official Qwen3.5 VLM weights into vision + UND text expert."""

        visual, language, ignored = {}, {}, []
        lm_head_weight = None
        for source_key, value in state_dict.items():
            key = source_key[6:] if source_key.startswith("model.") else source_key
            if key.startswith("visual."):
                visual[key[len("visual.") :]] = value
            elif key.startswith("language_model."):
                language[key[len("language_model.") :]] = value
            elif key == "lm_head.weight":
                lm_head_weight = value
            elif key.startswith("mtp."):
                ignored.append(source_key)
            else:
                ignored.append(source_key)
        visual_incompatible = self.visual.load_state_dict(visual, strict=strict)
        text_unmapped, text_missing = self.language_model.load_official_und_state_dict(
            language,
            strict=strict,
            copy_to_branches=copy_to_branches,
        )
        if lm_head_weight is not None and not self.config.tie_word_embeddings:
            self.lm_head.weight.copy_(lm_head_weight)
        return {
            "ignored": ignored,
            "visual_missing": visual_incompatible.missing_keys,
            "visual_unexpected": visual_incompatible.unexpected_keys,
            "text_unmapped": text_unmapped,
            "text_missing": text_missing,
        }

    def _prepare_multimodal_inputs(
        self,
        input_ids: torch.Tensor,
        inputs_embeds: Optional[torch.Tensor],
        pixel_values: Optional[torch.Tensor],
        image_grid_thw: Optional[torch.Tensor],
        pixel_values_videos: Optional[torch.Tensor],
        video_grid_thw: Optional[torch.Tensor],
    ):
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        image_mask = video_mask = None
        if pixel_values is not None:
            if image_grid_thw is None:
                raise ValueError("image_grid_thw is required with pixel_values")
            image_features = torch.cat(
                self.get_image_features(pixel_values, image_grid_thw), dim=0
            ).to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds, image_features=image_features
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_features)
        if pixel_values_videos is not None:
            if video_grid_thw is None:
                raise ValueError(
                    "video_grid_thw is required with pixel_values_videos"
                )
            video_features = torch.cat(
                self.get_video_features(pixel_values_videos, video_grid_thw), dim=0
            ).to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds, video_features=video_features
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_features)
        return inputs_embeds, image_mask, video_mask

    @staticmethod
    def _prepare_uam_masks(
        sample_lens: Sequence[int],
        split_lens: Sequence,
        attn_modes: Sequence,
        device: torch.device,
    ) -> Tuple[List[torch.Tensor], List[int]]:
        """Build the original UAM per-sample mask and noise-token positions.

        ``split_lens``/``attn_modes`` may be the flat packed lists used by the
        legacy BAGEL collator or one list per sample.  The mask is the same
        causal/full/noise mask produced by ``prepare_attention_mask_per_sample``
        in the legacy data utilities.  Returning noise positions lets GDN
        isolate the complete ``noise`` split, including its UND delimiters and
        GEN target tokens; visible (non-noise) GEN K/V remains in the recurrent
        context.
        """

        sample_lens = [int(length) for length in sample_lens]
        if len(split_lens) == len(sample_lens) and all(
            isinstance(value, (list, tuple)) for value in split_lens
        ):
            per_sample_lens = [list(map(int, value)) for value in split_lens]
            per_sample_modes = [list(value) for value in attn_modes]
            if len(per_sample_modes) != len(sample_lens):
                raise ValueError("nested split_lens and attn_modes must match sample_lens")
        else:
            flat_lens = [int(value) for value in split_lens]
            flat_modes = list(attn_modes)
            if len(flat_lens) != len(flat_modes):
                raise ValueError("split_lens and attn_modes must have equal length")
            per_sample_lens, per_sample_modes = [], []
            cursor = 0
            for sample_len in sample_lens:
                start = cursor
                covered = 0
                while cursor < len(flat_lens) and covered < sample_len:
                    covered += flat_lens[cursor]
                    cursor += 1
                if covered != sample_len:
                    raise ValueError("split boundaries must end at every sample boundary")
                per_sample_lens.append(flat_lens[start:cursor])
                per_sample_modes.append(flat_modes[start:cursor])
            if cursor != len(flat_lens):
                raise ValueError("split_lens cover more tokens than sample_lens")

        masks: List[torch.Tensor] = []
        noise_positions: List[int] = []
        sample_offset = 0
        for sample_len, lengths, modes in zip(
            sample_lens, per_sample_lens, per_sample_modes
        ):
            if len(lengths) != len(modes) or sum(lengths) != sample_len:
                raise ValueError("split lengths/modes do not cover one sample")
            if any(length <= 0 for length in lengths):
                raise ValueError("UAM split lengths must be positive")
            invalid = sorted(set(modes) - {"causal", "full", "noise"})
            if invalid:
                raise ValueError(f"unsupported UAM attention modes: {invalid}")
            allowed = torch.zeros(
                sample_len, sample_len, dtype=torch.bool, device=device
            )
            local_start = 0
            for length, mode in zip(lengths, modes):
                local_end = local_start + length
                allowed[local_start:local_end, :local_start] = True
                if mode == "causal":
                    allowed[local_start:local_end, local_start:local_end] = (
                        torch.ones(length, length, dtype=torch.bool, device=device).tril()
                    )
                else:
                    allowed[local_start:local_end, local_start:local_end] = True
                if mode == "noise":
                    noise_positions.extend(
                        range(sample_offset + local_start, sample_offset + local_end)
                    )
                local_start = local_end

            # UAM noise keys are visible only inside their own split.
            local_start = 0
            for length, mode in zip(lengths, modes):
                local_end = local_start + length
                if mode == "noise":
                    allowed[:, local_start:local_end] = False
                    allowed[local_start:local_end, local_start:local_end] = True
                local_start = local_end
            masks.append(
                torch.zeros(sample_len, sample_len, dtype=torch.float32, device=device).masked_fill_(
                    ~allowed, float("-inf")
                )
            )
            sample_offset += sample_len
        return masks, noise_positions

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        past_key_values=None,
        use_cache: Optional[bool] = None,
        return_dict: bool = True,
        **kwargs,
    ):
        if input_ids is None and inputs_embeds is None:
            raise ValueError("input_ids or inputs_embeds is required")
        if input_ids is not None and input_ids.ndim != 2:
            raise ValueError("official VLM forward expects input_ids [batch, seq]")
        if inputs_embeds is not None and inputs_embeds.ndim != 3:
            raise ValueError("official VLM forward expects inputs_embeds [batch, seq, hidden]")
        if use_cache is None:
            use_cache = self.config.use_cache
        if input_ids is None and (pixel_values is not None or pixel_values_videos is not None):
            raise ValueError("input_ids are required to locate image/video placeholders")
        inputs_embeds, image_mask, video_mask = self._prepare_multimodal_inputs(
            input_ids,
            inputs_embeds,
            pixel_values,
            image_grid_thw,
            pixel_values_videos,
            video_grid_thw,
        )
        if position_ids is None:
            if (image_grid_thw is not None or video_grid_thw is not None) and mm_token_type_ids is None:
                raise ValueError("mm_token_type_ids is required for multimodal MRoPE")
            if mm_token_type_ids is not None and (image_grid_thw is not None or video_grid_thw is not None):
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids,
                    mm_token_type_ids,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    attention_mask=attention_mask,
                )
                self.rope_deltas = rope_deltas
            else:
                past = past_key_values.seen_tokens if past_key_values is not None else 0
                if past_key_values is None:
                    # A new text-only conversation must not inherit the MRoPE
                    # delta from an earlier image/video conversation.
                    self.rope_deltas = torch.zeros(
                        inputs_embeds.shape[0],
                        1,
                        dtype=torch.long,
                        device=inputs_embeds.device,
                    )
                pos = torch.arange(
                    past,
                    past + inputs_embeds.shape[1],
                    device=inputs_embeds.device,
                )
                position_ids = pos.view(1, 1, -1).expand(
                    3, inputs_embeds.shape[0], -1
                )
                if self.rope_deltas is not None and past > 0:
                    delta = self.rope_deltas.repeat_interleave(
                        inputs_embeds.shape[0] // self.rope_deltas.shape[0], dim=0
                    )
                    position_ids = position_ids + delta.T.unsqueeze(-1).to(
                        position_ids.device
                    )
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(
                3, position_ids.shape[0], -1
            )
        batch_size, sequence_length = inputs_embeds.shape[:2]
        past_tokens = (
            past_key_values.seen_tokens if past_key_values is not None else 0
        )
        packed = inputs_embeds.reshape(-1, inputs_embeds.shape[-1])
        masks = self._causal_masks(
            batch_size,
            sequence_length,
            past_tokens,
            attention_mask,
            inputs_embeds.device,
        )
        output = self.language_model(
            inputs_embeds=packed,
            sample_lens=[sequence_length] * batch_size,
            position_ids=position_ids.reshape(3, -1),
            attention_mask=masks,
            packed_und_token_indexes=torch.arange(
                packed.shape[0], device=packed.device
            ),
            past_key_values=past_key_values,
            use_cache=use_cache,
            update_context_cache=bool(use_cache),
            return_dict=True,
        )
        hidden = output.last_hidden_state.reshape(batch_size, sequence_length, -1)
        keep = getattr(self, "inference_logits_to_keep", 0) if not self.training else 0
        logits = self.lm_head(hidden[:, -keep:] if keep else hidden)
        result = Qwen35MoTVLMOutput(
            last_hidden_state=hidden,
            logits=logits,
            past_key_values=output.past_key_values,
            rope_deltas=self.rope_deltas,
        )
        return result if return_dict else (logits, output.past_key_values)

    def forward_packed(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        sample_lens: Optional[Sequence[int]] = None,
        position_ids: Optional[torch.Tensor] = None,
        attention_mask=None,
        split_lens: Optional[Sequence] = None,
        attn_modes: Optional[Sequence] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        packed_und_token_indexes: Optional[torch.Tensor] = None,
        packed_gen_token_indexes: Optional[torch.Tensor] = None,
        packed_noise_token_indexes: Optional[torch.Tensor] = None,
        packed_gen_noise_token_indexes: Optional[torch.Tensor] = None,
        packed_act_token_indexes: Optional[torch.Tensor] = None,
        packed_act_condition_indexes: Optional[torch.Tensor] = None,
        past_key_values=None,
        use_cache: Optional[bool] = None,
        update_context_cache: bool = False,
        return_dict: bool = True,
        return_logits: bool = True,
        **kwargs,
    ):
        """Multimodal packed MoT route used by new UAM training/inference.

        Unlike :meth:`forward`, this accepts a flattened token stream and
        explicit UND/GEN/ACT indexes.  Vision replacement and M-RoPE are still
        performed with the official Qwen3.5 rules before routing.  Supplying
        ``split_lens``/``attn_modes`` reproduces the original UAM mask and
        derives every token index in isolated UAM noise splits.
        """
        if input_ids is None and inputs_embeds is None:
            raise ValueError("input_ids or inputs_embeds is required")
        if input_ids is not None and input_ids.ndim not in (1, 2):
            raise ValueError("packed input_ids must have shape [T] or [B,S]")
        if inputs_embeds is not None and inputs_embeds.ndim not in (2, 3):
            raise ValueError("packed inputs_embeds must have shape [T,H] or [B,S,H]")
        if input_ids is not None and input_ids.ndim == 2:
            if sample_lens is None:
                sample_lens = [input_ids.shape[1]] * input_ids.shape[0]
            input_ids = input_ids.reshape(-1)
        if inputs_embeds is not None and inputs_embeds.ndim == 3:
            if sample_lens is None:
                sample_lens = [inputs_embeds.shape[1]] * inputs_embeds.shape[0]
            inputs_embeds = inputs_embeds.reshape(-1, inputs_embeds.shape[-1])
        total_tokens = (
            input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
        )
        sample_lens = [int(x) for x in (sample_lens or [total_tokens])]
        if sum(sample_lens) != total_tokens:
            raise ValueError("sum(sample_lens) must equal the packed token count")
        # ``input_ids``/``inputs_embeds`` may arrive as [B, S] or [B, S, H]
        # while the packed path below is flat.  The modality labels must be
        # flattened by the same transform; otherwise get_rope_index would
        # slice rows instead of tokens for a batched multimodal call.
        if mm_token_type_ids is not None:
            if mm_token_type_ids.ndim not in (1, 2):
                raise ValueError("mm_token_type_ids must have shape [T] or [B,S]")
            mm_token_type_ids = mm_token_type_ids.reshape(-1)
            if mm_token_type_ids.numel() != total_tokens:
                raise ValueError(
                    "mm_token_type_ids must contain one entry per packed token"
                )
        if input_ids is None and (pixel_values is not None or pixel_values_videos is not None):
            raise ValueError("input_ids are required for packed image/video replacement")
        inputs_embeds, _, _ = self._prepare_multimodal_inputs(
            input_ids,
            inputs_embeds,
            pixel_values,
            image_grid_thw,
            pixel_values_videos,
            video_grid_thw,
        )

        inferred_noise_indexes = None
        if split_lens is not None or attn_modes is not None:
            if split_lens is None or attn_modes is None:
                raise ValueError("split_lens and attn_modes must be provided together")
            if attention_mask is None:
                attention_mask, noise_positions = self._prepare_uam_masks(
                    sample_lens, split_lens, attn_modes, inputs_embeds.device
                )
            else:
                _, noise_positions = self._prepare_uam_masks(
                    sample_lens, split_lens, attn_modes, inputs_embeds.device
                )
            inferred_noise_indexes = torch.tensor(
                noise_positions,
                device=inputs_embeds.device,
                dtype=torch.long,
            )
        if packed_noise_token_indexes is None:
            packed_noise_token_indexes = packed_gen_noise_token_indexes
        elif packed_gen_noise_token_indexes is not None:
            new_noise = packed_noise_token_indexes.flatten().sort().values
            legacy_noise = packed_gen_noise_token_indexes.flatten().sort().values
            if not torch.equal(new_noise, legacy_noise):
                raise ValueError(
                    "packed_noise_token_indexes and the legacy "
                    "packed_gen_noise_token_indexes alias disagree"
                )
        if packed_noise_token_indexes is None:
            packed_noise_token_indexes = inferred_noise_indexes

        if position_ids is None:
            has_multimodal = image_grid_thw is not None or video_grid_thw is not None
            if has_multimodal and mm_token_type_ids is None:
                raise ValueError("mm_token_type_ids is required for packed multimodal MRoPE")
            if has_multimodal:
                # Compute each sample independently so variable-length packed
                # sequences can consume the global image/video grid arrays.
                pieces = []
                image_cursor = video_cursor = 0
                offset = 0
                for length in sample_lens:
                    local_ids = input_ids[offset : offset + length].unsqueeze(0)
                    local_types = mm_token_type_ids[offset : offset + length].unsqueeze(0)
                    flat_types = local_types.flatten()
                    previous = torch.cat(
                        (flat_types.new_full((1,), -1), flat_types[:-1])
                    )
                    local_images = int(
                        ((flat_types == 1) & (previous != 1)).sum().item()
                    )
                    local_videos = int(
                        ((flat_types == 2) & (previous != 2)).sum().item()
                    )
                    local_image_grid = (
                        image_grid_thw[image_cursor : image_cursor + local_images]
                        if image_grid_thw is not None
                        else None
                    )
                    local_video_grid = (
                        video_grid_thw[video_cursor : video_cursor + local_videos]
                        if video_grid_thw is not None
                        else None
                    )
                    local_position, _ = self.get_rope_index(
                        local_ids,
                        local_types,
                        image_grid_thw=local_image_grid,
                        video_grid_thw=local_video_grid,
                    )
                    pieces.append(local_position.squeeze(1))
                    image_cursor += local_images
                    video_cursor += local_videos
                    offset += length
                position_ids = torch.cat(pieces, dim=1)
            else:
                past = past_key_values.seen_tokens if past_key_values is not None else 0
                position_ids = torch.arange(
                    past,
                    past + total_tokens,
                    device=inputs_embeds.device,
                ).view(1, -1).expand(3, -1)
        elif position_ids.ndim == 3:
            position_ids = position_ids.reshape(3, -1)
        elif position_ids.ndim == 2 and position_ids.shape[0] != 3:
            position_ids = position_ids.reshape(1, -1).expand(3, -1)

        dense_uam_mask = False
        if attention_mask is not None and isinstance(attention_mask, torch.Tensor):
            if attention_mask.ndim == 1:
                if past_key_values is not None and len(sample_lens) == 1:
                    attention_mask = [attention_mask]
                else:
                    attention_mask = [attention_mask[offset : offset + length] for offset, length in _packed_slices(sample_lens)]
            elif attention_mask.ndim == 2:
                # Preserve a dense UAM [T,T] graph.  A dense matrix is already
                # a query/key mask; treating its rows as [B,S] padding labels
                # silently converts -inf to ``True`` and destroys the graph.
                if attention_mask.shape == (total_tokens, total_tokens):
                    dense_uam_mask = True
                    attention_mask = [
                        attention_mask[offset : offset + length, offset : offset + length]
                        for offset, length in _packed_slices(sample_lens)
                    ]
                else:
                    attention_mask = [
                        attention_mask[idx] if past_key_values is not None else attention_mask[idx, :length]
                        for idx, length in enumerate(sample_lens)
                    ]
            single_und_inference = (
                not self.training and len(sample_lens) == 1
                and all(indexes is None or not indexes.numel() for indexes in
                        (packed_gen_token_indexes, packed_noise_token_indexes,
                         packed_act_token_indexes, packed_act_condition_indexes))
            )
            if not dense_uam_mask and not single_und_inference:
                masks = []
                past = past_key_values.seen_tokens if past_key_values is not None else 0
                for local_mask, length in zip(attention_mask, sample_lens):
                    key_length = past + length
                    qpos = torch.arange(past, past + length, device=inputs_embeds.device)
                    kpos = torch.arange(key_length, device=inputs_embeds.device)
                    allowed = kpos.unsqueeze(0) <= qpos.unsqueeze(1)
                    padding = local_mask.to(device=inputs_embeds.device, dtype=torch.bool)[-key_length:]
                    if padding.numel() < key_length:
                        padding = torch.cat((torch.ones(key_length - padding.numel(), dtype=torch.bool, device=padding.device), padding))
                    masks.append(allowed & padding[None, :])
                attention_mask = masks

        if use_cache is None:
            use_cache = self.config.use_cache
        if use_cache and past_key_values is None:
            past_key_values = self.language_model.create_cache()
        if packed_und_token_indexes is None:
            packed_und_token_indexes = torch.arange(total_tokens, device=inputs_embeds.device)
        output = self.language_model(
            inputs_embeds=inputs_embeds,
            sample_lens=sample_lens,
            position_ids=position_ids,
            attention_mask=attention_mask,
            packed_und_token_indexes=packed_und_token_indexes,
            packed_gen_token_indexes=packed_gen_token_indexes,
            packed_noise_token_indexes=packed_noise_token_indexes,
            packed_act_token_indexes=packed_act_token_indexes,
            packed_act_condition_indexes=packed_act_condition_indexes,
            past_key_values=past_key_values,
            use_cache=use_cache,
            update_context_cache=update_context_cache,
            return_dict=True,
            **kwargs,
        )
        # Training callers usually need hidden states for several modality
        # heads and only a small subset of vocabulary logits.  Materialising
        # ``[T, vocab_size]`` for a 20k-token packed batch is prohibitively
        # expensive, so make the full LM-head projection opt-out while keeping
        # the official-style default unchanged.
        logits = (
            self.lm_head(output.last_hidden_state) if return_logits else None
        )
        if not return_dict:
            return output.last_hidden_state, logits, output.past_key_values
        return Qwen35MoTVLMOutput(
            last_hidden_state=output.last_hidden_state,
            logits=logits,
            past_key_values=output.past_key_values,
            rope_deltas=self.rope_deltas,
        )


def _packed_slices(sample_lens: Sequence[int]):
    offset = 0
    for length in sample_lens:
        yield offset, int(length)
        offset += int(length)


__all__ = ["Qwen35MoTVLM", "Qwen35MoTVLMOutput"]


class Qwen35MoTForConditionalGeneration(Qwen35MoTVLM):
    """Official-style alias for the complete Qwen3.5 MoT VLM entry point."""

    pass

__all__.append("Qwen35MoTForConditionalGeneration")
