"""Reuse Bagel's action flow, losses and inference schedule without GEN/WM."""
import inspect
import os
import torch
from torch import nn
from modeling.bagelvla.bagel import Bagel as LegacyBagel
from modeling.bagelvla.vla_utils import ActionFlowSampler
from .configuration_uam_qwen35 import UAMQwen35Config
from .visual_context import infer_merged_grids, real_sample_lens_for_mrope
from .vlm_qwen35_mot import Qwen35MoTVLM


class ZeroVisualPosition(nn.Module):
    def forward(self, indexes):
        return torch.zeros((), device=indexes.device)


class UAMQwen35(LegacyBagel):
    config_class = UAMQwen35Config
    # FSDP casts buffers directly (bypassing each RoPE module's _apply).
    # Keep frequencies exact; learned parameters/reductions remain BF16.
    fsdp_buffer_dtype = torch.float32

    def __init__(self, language_model, vit_model, config, action_flow_sampler=None):
        if config.visual_gen:
            raise ValueError("Qwen3.5 VLA does not implement GEN or WM")
        super().__init__(language_model, vit_model, config,
                         action_flow_sampler or ActionFlowSampler("beta"))
        self.timestep_shift = config.timestep_shift
        if config.visual_und:
            self.vit_patch_size = config.vit_config.input_patch_size
            self.vit_hidden_size = config.vit_config.out_hidden_size
            if self.vit_hidden_size != self.hidden_size:
                raise ValueError("Pretrained vision merger width must match the text hidden size")
            self.connector = nn.Identity()
            self.vit_pos_embed = ZeroVisualPosition()
            vit_model.config.max_num_patches_per_side = self.vit_max_num_patch_per_side
            vit_model.bind_visual_context(self.visual_context)
        from .speed import configure_speed
        configure_speed(self)
        batch_masks = os.environ.get('UAM_QWEN35_BATCHED_MASKS', '1')
        if batch_masks not in ('0', '1'):
            raise ValueError('UAM_QWEN35_BATCHED_MASKS must be 0 or 1')
        self.batch_training_masks = batch_masks == '1'

    @property
    def visual_context(self):
        return self.language_model.visual_context

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # The existing FSDP saver removes exact-storage aliases. Restore only
        # the known tied pair, so strict loading still detects genuine omissions.
        if self.language_model.config.tie_word_embeddings:
            embedding = prefix + 'language_model.model.embed_tokens.weight'
            head = prefix + 'language_model.lm_head.weight'
            if embedding in state_dict and head not in state_dict:
                state_dict[head] = state_dict[embedding]
            elif head in state_dict and embedding not in state_dict:
                state_dict[embedding] = state_dict[head]
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def _prepare_visual_context(self, base_position_ids, sample_lens, visual_token_indexes,
                                visual_position_ids, visual_token_seqlens, merged_grids=None):
        fast_metadata = self.training and getattr(self, '_training_attention_backend', 'none') != 'none'
        self.visual_context.cpu_metadata = fast_metadata
        self.visual_context.prepare(base_position_ids=base_position_ids, sample_lens=sample_lens,
                                    visual_token_indexes=visual_token_indexes,
                                    visual_position_ids=visual_position_ids.cpu() if fast_metadata else visual_position_ids,
                                    visual_token_seqlens=visual_token_seqlens,
                                    max_num_patches_per_side=self.vit_max_num_patch_per_side,
                                    merged_grids=merged_grids)

    def forward(self, *args, **kwargs):
        data = inspect.signature(LegacyBagel.forward).bind(self, *args, **kwargs).arguments
        data.pop("self")
        positions = data["packed_position_ids"]
        lengths = real_sample_lens_for_mrope(position_count=positions.numel(),
                    sample_lens=data["sample_lens"], nested_attention_masks=data.get("nested_attention_masks"),
                    split_lens=data.get("split_lens"), attn_modes=data.get("attn_modes"))
        data["sample_lens"] = lengths
        if data.get("nested_attention_masks") is None:
            splits, modes = list(data["split_lens"]), list(data["attn_modes"])
            if modes and modes[-1] == "padding":
                splits, modes = splits[:-1], modes[:-1]
            if 'noise' in modes:
                raise ValueError("Noise/WM splits are unsupported; use the Qwen3.5 VLA sequence config")
            if (self.training and self.batch_training_masks
                    and getattr(self, '_training_attention_backend', None) == 'batched'
                    and len(lengths) > 1 and len(lengths) * max(lengths)**2 <= 64_000_000):
                from .training_kernels import BatchedTrainingMask
                data['nested_attention_masks'] = BatchedTrainingMask.from_layout(
                    lengths, splits, modes, positions.device)
            else:
                masks, noise = Qwen35MoTVLM._prepare_uam_masks(lengths, splits, modes, positions.device)
                data['nested_attention_masks'] = masks
        masks = data['nested_attention_masks']
        if (self.training and getattr(self, '_training_attention_backend', None) == 'batched'
                and len(masks) > 1 and len(masks) * max(m.shape[0] for m in masks)**2 <= 64_000_000):
            from .training_kernels import BatchedTrainingMask
            if not isinstance(masks, BatchedTrainingMask):
                data['nested_attention_masks'] = BatchedTrainingMask(masks)
        if data.get("packed_vae_token_indexes") is not None and data["packed_vae_token_indexes"].numel():
            raise ValueError("Remove VAE positions from the Qwen3.5 VLA sequence config")
        indexes = data.get("packed_vit_token_indexes")
        if indexes is not None and indexes.numel():
            self._prepare_visual_context(positions, lengths, indexes,
                                         data["packed_vit_position_ids"], data["vit_token_seqlens"])
        else:
            self.visual_context.clear()
            # Legacy forward expects a vision call even for text-only packs.
            # An empty batch keeps that call harmless without changing config.
            data.update(packed_vit_tokens=self.language_model.model.embed_tokens.weight.new_empty(
                            (0, getattr(self, "vit_patch_size", 32)**2 * 3)),
                        packed_vit_token_indexes=positions.new_empty(0),
                        packed_vit_position_ids=positions.new_empty(0),
                        vit_token_seqlens=positions.new_zeros(1, dtype=torch.int32))
        try:
            return super().forward(**data)
        finally:
            self.visual_context.clear()

    def prepare_vit_images(self, curr_kvlens, curr_rope, images, transforms, new_token_ids):
        inputs, lengths, _ = super().prepare_vit_images(curr_kvlens, curr_rope, images, transforms, new_token_ids)
        grids = infer_merged_grids(inputs["packed_vit_position_ids"], inputs["vit_token_seqlens"],
                                  self.vit_max_num_patch_per_side)
        inputs["precomputed_merged_grids"] = grids
        return self._move_inputs(inputs), lengths, [int(pos) + max(h, w) + 2 for pos, (h, w) in zip(curr_rope, grids)]

    def _move_inputs(self, values):
        device = self.language_model.device
        return {key: value.to(device) if torch.is_tensor(value) else value for key, value in values.items()}

    def prepare_prompts(self, curr_kvlens, curr_rope, prompts, tokenizer, new_token_ids):
        from .sequence import prompt_token_ids
        if len(prompts) != 1:
            raise ValueError('Qwen3.5 cached prompts require batch size one')
        ids = prompt_token_ids(tokenizer, new_token_ids, tokenizer.encode(prompts[0], add_special_tokens=False))
        device = self.language_model.device
        kv, rope, length = int(curr_kvlens[0]), int(curr_rope[0]), len(ids)
        values = dict(packed_text_ids=torch.tensor(ids, device=device),
            text_token_lens=torch.tensor([length], device=device, dtype=torch.int32),
            packed_text_position_ids=torch.arange(rope, rope + length, device=device),
            packed_text_indexes=torch.arange(kv, kv + length, device=device),
            packed_key_value_indexes=torch.arange(kv, device=device),
            key_values_lens=torch.tensor([kv], device=device, dtype=torch.int32))
        return values, [kv + length], [rope + length]

    @torch.no_grad()
    def forward_cache_update_text(self, past_key_values, **data):
        output = self.language_model.forward_inference(
            self.language_model.model.embed_tokens(data['packed_text_ids']),
            data['text_token_lens'], data['packed_text_position_ids'],
            past_key_values=past_key_values, key_values_lens=data['key_values_lens'],
            is_causal=True, mode='und')
        cache = output.past_key_values
        cache.qwen35_next_text_logits = self.language_model.lm_head(output.packed_query_sequence[-1:])
        cache.qwen35_text_length = cache.seq_lens
        return cache

    def prepare_action_latent_upvla_vpp(self, *args, **kwargs):
        return self._move_inputs(super().prepare_action_latent_upvla_vpp(*args, **kwargs))

    def prepare_start_tokens(self, *args, **kwargs):
        return self._move_inputs(super().prepare_start_tokens(*args, **kwargs))

    @torch.no_grad()
    def generate_text(self, past_key_values, packed_key_value_indexes, key_values_lens,
                      packed_start_tokens, packed_query_position_ids, max_length,
                      do_sample=False, temperature=1.0, end_token_id=None):
        from transformers import Qwen2TokenizerFast
        if len(key_values_lens) != 1:
            raise ValueError("Cached text generation requires batch size one")
        tokenizer = getattr(self, "_qa_tokenizer", None)
        if tokenizer is None:
            tokenizer = Qwen2TokenizerFast.from_pretrained(self.language_model.config._name_or_path)
            self._qa_tokenizer = tokenizer
        from .sequence import assistant_prefix_ids
        device = self.language_model.device
        position = int(packed_query_position_ids[0])
        kv_length = int(key_values_lens[0])
        logits = getattr(past_key_values, 'qwen35_next_text_logits', None)
        if getattr(past_key_values, 'qwen35_text_length', None) != kv_length:
            logits = None
        if logits is None:
            tokens = torch.tensor(assistant_prefix_ids(tokenizer), device=device)
            output = self.language_model.forward_inference(
                self.language_model.model.embed_tokens(tokens), [len(tokens)],
                torch.arange(position, position + len(tokens), device=device),
                past_key_values=past_key_values, key_values_lens=[kv_length])
            past_key_values = output.past_key_values
            logits = self.language_model.lm_head(output.packed_query_sequence[-1:])
            position += len(tokens)
            kv_length += len(tokens)
        generated = []
        for step in range(max_length):
            token = Qwen35MoTVLM._sample_next_token(logits, do_sample=do_sample,
                                                   temperature=temperature, top_p=1.0).reshape(1)
            generated.append(token)
            if int(token) in {self.language_model.config.eos_token_id, tokenizer.convert_tokens_to_ids('<|im_end|>'), end_token_id}:
                break
            tokens = token
            output = self.language_model.forward_inference(
                self.language_model.model.embed_tokens(tokens), [len(tokens)],
                torch.arange(position, position + len(tokens), device=device),
                past_key_values=past_key_values, key_values_lens=[kv_length])
            past_key_values = output.past_key_values
            logits = self.language_model.lm_head(output.packed_query_sequence[-1:])
            position += len(tokens)
            kv_length += len(tokens)
        return torch.stack(generated) if generated else torch.empty((0, 1), device=device, dtype=torch.long)

    def chat(self, tokenizer, new_token_ids, image_transform, images, prompt,
             max_length=256, do_sample=False, temperature=1.0):
        from .inference import Qwen35InterleaveInferencer
        inferencer = Qwen35InterleaveInferencer(self, None, tokenizer, None, image_transform, new_token_ids)
        return inferencer.interleave_inference_wo_action(list(images) + [prompt], understanding_output=True,
                    max_think_token_n=max_length, do_sample=do_sample, text_temperature=temperature)[0]

    @torch.no_grad()
    def forward_cache_update_vit(self, past_key_values, precomputed_merged_grids=None,
                                 is_causal=False, **data):
        self._prepare_visual_context(data["packed_position_ids"], data["packed_seqlens"],
                                     data["packed_vit_token_indexes"], data["packed_vit_position_ids"],
                                     data["vit_token_seqlens"], precomputed_merged_grids)
        text = self.language_model.model.embed_tokens(data["packed_text_ids"])
        sequence = text.new_zeros((int(data["packed_seqlens"].sum()), self.hidden_size))
        sequence[data["packed_text_indexes"]] = text
        lengths = data["vit_token_seqlens"]
        features = self.vit_model(data["packed_vit_tokens"], data["packed_vit_position_ids"],
                                 torch.nn.functional.pad(lengths.cumsum(0), (1, 0)).int(), int(lengths.max()))
        sequence[data["packed_vit_token_indexes"]] = features.to(sequence.dtype)
        try:
            return self.language_model.forward_inference(
                sequence, data["packed_seqlens"], data["packed_position_ids"],
                past_key_values=past_key_values, key_values_lens=data["key_values_lens"],
                is_causal=is_causal, mode="und").past_key_values
        finally:
            self.visual_context.clear()

    def prepare_vit_images_multi(
        self,
        curr_kvlens,
        curr_rope,
        entries,
        transforms,
        new_token_ids,
        *,
        trailing_text=None,
        tokenizer=None,
    ):
        """Pack multiple consecutive ViT views (and optional trailing text) into one prefix call.

        ``entries`` is a list of ``(image_or_None, attention_mode)`` pairs in
        exact sequence order. Missing images advance RoPE by 1 without adding
        tokens. The resulting 3-D MRoPE positions, GDN recurrence, and block
        attention mask match sequential single-view calls identically.
        """
        from data.data_utils import patchify
        from .sequence import prompt_token_ids

        if len(curr_kvlens) != 1 or len(curr_rope) != 1:
            raise ValueError("Qwen3.5 packed multi-view prefix requires batch size one")
        kv = int(curr_kvlens[0])
        base_pos = int(curr_rope[0])
        actual_rope = base_pos

        packed_text_ids, packed_text_indexes = [], []
        packed_vit_tokens, packed_vit_position_ids, packed_vit_token_indexes = [], [], []
        vit_token_seqlens, grids = [], []
        packed_position_ids = []
        block_spans = []  # (start_in_query, end_in_query, mode)
        cursor = 0

        for image, mode in entries:
            if image is None:
                base_pos += 1
                actual_rope += 1
                continue
            block_start = cursor
            packed_text_ids.append(new_token_ids["start_of_image"])
            packed_text_indexes.append(cursor)
            cursor += 1

            image_tensor = transforms(image)
            vit_pos = self.get_flattened_position_ids(
                image_tensor.size(1),
                image_tensor.size(2),
                self.vit_patch_size,
                max_num_patches_per_side=self.vit_max_num_patch_per_side,
            )
            vit_toks = patchify(image_tensor, self.vit_patch_size)
            num_img_tokens = int(vit_toks.shape[0])
            h_grid = int(image_tensor.size(1) // self.vit_patch_size)
            w_grid = int(image_tensor.size(2) // self.vit_patch_size)
            grids.append((h_grid, w_grid))

            packed_vit_tokens.append(vit_toks)
            packed_vit_position_ids.append(vit_pos)
            vit_token_seqlens.append(num_img_tokens)
            packed_vit_token_indexes.extend(range(cursor, cursor + num_img_tokens))
            cursor += num_img_tokens

            packed_text_ids.append(new_token_ids["end_of_image"])
            packed_text_indexes.append(cursor)
            cursor += 1

            packed_position_ids.extend([base_pos] * (num_img_tokens + 2))
            base_pos += 1
            actual_rope += max(h_grid, w_grid) + 2
            block_spans.append((block_start, cursor, mode))

        if trailing_text is not None:
            if tokenizer is None:
                raise ValueError("tokenizer is required when trailing_text is provided")
            ids = prompt_token_ids(
                tokenizer,
                new_token_ids,
                tokenizer.encode(trailing_text, add_special_tokens=False),
            )
            text_start = cursor
            packed_text_ids.extend(ids)
            packed_text_indexes.extend(range(cursor, cursor + len(ids)))
            packed_position_ids.extend(range(base_pos, base_pos + len(ids)))
            cursor += len(ids)
            base_pos += len(ids)
            actual_rope += len(ids)
            block_spans.append((text_start, cursor, "causal"))

        if cursor == 0:
            return None, [kv], [actual_rope]

        # Build exact [cursor, kv + cursor] boolean mask matching sequential updates.
        mask = torch.zeros((cursor, kv + cursor), dtype=torch.bool)
        if kv > 0:
            mask[:, :kv] = True
        for start, end, mode in block_spans:
            if start > 0:
                mask[start:end, kv : kv + start] = True
            if mode == "full":
                mask[start:end, kv + start : kv + end] = True
            elif mode == "causal":
                length = end - start
                mask[start:end, kv + start : kv + end] = torch.ones(
                    (length, length), dtype=torch.bool
                ).tril()
            else:
                raise ValueError(f"Unsupported attention mode: {mode!r}")

        inputs = {
            "packed_text_ids": torch.tensor(packed_text_ids, dtype=torch.long),
            "packed_text_indexes": torch.tensor(packed_text_indexes, dtype=torch.long),
            "packed_position_ids": torch.tensor(packed_position_ids, dtype=torch.long),
            "packed_seqlens": torch.tensor([cursor], dtype=torch.int),
            "key_values_lens": torch.tensor([kv], dtype=torch.int),
            "attention_mask": mask,
            "precomputed_merged_grids": grids,
        }
        if packed_vit_tokens:
            inputs["vit_token_seqlens"] = torch.tensor(vit_token_seqlens, dtype=torch.int)
            inputs["packed_vit_tokens"] = torch.cat(packed_vit_tokens, dim=0)
            inputs["packed_vit_position_ids"] = torch.cat(packed_vit_position_ids, dim=0)
            inputs["packed_vit_token_indexes"] = torch.tensor(
                packed_vit_token_indexes, dtype=torch.long
            )
        return self._move_inputs(inputs), [kv + cursor], [actual_rope]

    @torch.no_grad()
    def forward_cache_update_vit_multi(
        self,
        past_key_values,
        precomputed_merged_grids=None,
        attention_mask=None,
        **data,
    ):
        has_vit = "packed_vit_tokens" in data and data["packed_vit_tokens"].shape[0] > 0
        if has_vit:
            # Keep MRoPE metadata computation on CPU to avoid per-image GPU->CPU syncs.
            prev_cpu = self.visual_context.cpu_metadata
            self.visual_context.prepare(
                base_position_ids=data["packed_position_ids"],
                sample_lens=data["packed_seqlens"],
                visual_token_indexes=data["packed_vit_token_indexes"],
                visual_position_ids=data["packed_vit_position_ids"],
                visual_token_seqlens=data["vit_token_seqlens"],
                max_num_patches_per_side=self.vit_max_num_patch_per_side,
                merged_grids=precomputed_merged_grids,
            )
            self.visual_context.cpu_metadata = True
        else:
            prev_cpu = False
            self.visual_context.clear()
        text = self.language_model.model.embed_tokens(data["packed_text_ids"])
        sequence = text.new_zeros((int(data["packed_seqlens"].sum()), self.hidden_size))
        sequence[data["packed_text_indexes"]] = text
        if has_vit:
            lengths = data["vit_token_seqlens"]
            features = self.vit_model(
                data["packed_vit_tokens"],
                data["packed_vit_position_ids"],
                torch.nn.functional.pad(lengths.cumsum(0), (1, 0)).int(),
                int(lengths.max()),
            )
            sequence[data["packed_vit_token_indexes"]] = features.to(sequence.dtype)
        try:
            return self.language_model.forward_inference(
                sequence,
                data["packed_seqlens"],
                data["packed_position_ids"],
                past_key_values=past_key_values,
                key_values_lens=data["key_values_lens"],
                attention_mask=attention_mask,
                mode="und",
            ).past_key_values
        finally:
            self.visual_context.clear()
            self.visual_context.cpu_metadata = prev_cpu
