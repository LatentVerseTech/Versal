# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from typing import List, Union

from PIL import Image
import torch
import numpy as np
from data.data_utils import pil_img2rgb
from modeling.bagelvla.qwen2_navit import NaiveCache
from modeling.bagelvla import Bagel
# from modeling.bagel.qwen2_navit import NaiveCache
# from modeling.bagel import Bagel

VLM_THINK_SYSTEM_PROMPT = '''Generation Instructions: You should first think about the reasoning process in the mind and then provide the user with the answer. 
The reasoning process is enclosed within <think> </think> tags, i.e. <think> reasoning process here </think> answer here'''

GEN_THINK_SYSTEM_PROMPT = '''Generation Instructions: You should first think about the planning process in the mind and then generate the image. 
The planning process is enclosed within <think> </think> tags, i.e. <think> planning process here </think> image here'''


def _sequence_attention_mode(item, *, supported):
    """Return one explicit sequence mask or fail before inference diverges."""

    mode = item.get("attention_mode")
    if mode not in supported:
        name = item.get("name", item.get("type", "sequence item"))
        expected = ", ".join(sorted(supported))
        raise ValueError(
            f"Configured sequence item {name!r} requires an explicit "
            f"attention_mode in {{{expected}}}, got {mode!r}"
        )
    return mode


class InterleaveInferencer:

    def __init__(self,
                 model: Bagel,
                 vae_model,
                 tokenizer,
                 vae_transform,
                 vit_transform,
                 new_token_ids,
                 use_proprio=False,
                 use_intrinsic=False,
                 use_wrist_extrinsic=False,
                 use_wrist_intrinsic=False):
        self.model = model
        self.vae_model = vae_model
        self.tokenizer = tokenizer
        self.vae_transform = vae_transform
        self.vit_transform = vit_transform
        self.new_token_ids = new_token_ids
        self.use_proprio = use_proprio
        self.use_intrinsic = use_intrinsic
        self.use_wrist_extrinsic = use_wrist_extrinsic
        self.use_wrist_intrinsic = use_wrist_intrinsic

    def init_gen_context(self):
        gen_context = {
            'kv_lens': [0],
            'ropes': [0],
            'past_key_values': NaiveCache(self.model.config.llm_config.num_hidden_layers),
        }
        if self.use_proprio:
            gen_context['proprio_latent'] = None
        if self.use_intrinsic:
            gen_context['intrinsic_latent'] = None
        if self.use_wrist_extrinsic:
            gen_context['wrist_extrinsic_latent'] = None
        if self.use_wrist_intrinsic:
            gen_context['wrist_intrinsic_latent'] = None
        return gen_context

    @staticmethod
    def _normalize_wrist_condition(raw):
        if raw is None:
            return None
        result = {}
        for side in ("right", "left"):
            val = raw.get(side)
            if val is None:
                continue
            tensor = val if isinstance(val, torch.Tensor) else torch.from_numpy(np.asarray(val, dtype=np.float32))
            result[side] = tensor.unsqueeze(0) if tensor.ndim == 1 else tensor
        return result

    def set_action_conditions(
        self,
        gen_context,
        *,
        intrinsic=None,
        proprio=None,
        wrist_extrinsic=None,
        wrist_intrinsic=None,
    ):
        """Set single-token action conditions (intrinsic, optional wrist calib, proprio)."""
        if self.use_intrinsic:
            if intrinsic is None:
                raise ValueError("intrinsic is required when use_intrinsic=True")
            value = intrinsic if isinstance(intrinsic, torch.Tensor) else torch.from_numpy(np.asarray(intrinsic))
            gen_context['intrinsic_latent'] = value.unsqueeze(0) if value.ndim == 1 else value
        if self.use_wrist_extrinsic:
            gen_context['wrist_extrinsic_latent'] = self._normalize_wrist_condition(wrist_extrinsic)
        if self.use_wrist_intrinsic:
            gen_context['wrist_intrinsic_latent'] = self._normalize_wrist_condition(wrist_intrinsic)
        if self.use_proprio:
            if proprio is None:
                raise ValueError("proprio is required when use_proprio=True")
            value = proprio if isinstance(proprio, torch.Tensor) else torch.from_numpy(np.asarray(proprio))
            gen_context['proprio_latent'] = value.unsqueeze(0) if value.ndim == 1 else value
        return gen_context

    @staticmethod
    def advance_context_rope(gen_context, slots=1):
        """Advance masked modality slots without adding any KV-cache tokens."""

        gen_context['ropes'] = [rope + slots for rope in gen_context['ropes']]
        return gen_context

    @staticmethod
    def fork_gen_context(gen_context):
        """Fork a context while sharing its immutable KV-prefix tensors.

        Cache updates replace each layer's tensor instead of mutating the old
        tensor in place, so the two branches can safely share the common prefix
        and allocate only their divergent suffixes.
        """

        forked = dict(gen_context)
        forked['kv_lens'] = list(gen_context['kv_lens'])
        forked['ropes'] = list(gen_context['ropes'])
        source_cache = gen_context['past_key_values']
        forked_cache = NaiveCache(source_cache.num_layers)
        forked_cache.key_cache = dict(source_cache.key_cache)
        forked_cache.value_cache = dict(source_cache.value_cache)
        forked['past_key_values'] = forked_cache
        return forked

    @torch.no_grad()
    def update_context_text(self, text, gen_context, debug=False):
        # used for interleave data, currently only support 1 data inference,

        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        generation_input, kv_lens, ropes = self.model.prepare_prompts(
            curr_kvlens=kv_lens,
            curr_rope=ropes,
            prompts=[text],
            tokenizer=self.tokenizer,
            new_token_ids=self.new_token_ids,
        )

        past_key_values = self.model.forward_cache_update_text(past_key_values, **generation_input)
        gen_context['kv_lens'] = kv_lens
        gen_context['ropes'] = ropes
        gen_context['past_key_values'] = past_key_values
        if debug:
            self.model.print_debug_info(generation_input)

        return gen_context

    @torch.no_grad()
    def update_context_image(
        self,
        image,
        gen_context,
        vae=True,
        vit=True,
        debug=False,
        need_vae_type="clean",
        packed_latent_noise=None,
        return_packed_latent_noise=False,
        vit_attention_mode="full",
        image_transform=None,
    ):
        # used for interleave data, currently only support 1 data inference,

        assert vae or vit
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']

        if vae:
            ## update vae
            # image = self.vae_transform.resize_transform(pil_img2rgb(image))
            if need_vae_type == "pure_noise":
                timestep = 1
            elif need_vae_type == "clean":
                timestep = 0
            elif need_vae_type == "frame1":
                timestep = 1  # timestep =1 but not adding noise to input frame
            else:
                raise ValueError(f"Unknown need_vae_type: {need_vae_type}")
            generation_input, kv_lens, ropes = self.model.prepare_vae_images(
                curr_kvlens=kv_lens,
                curr_rope=ropes,
                images=[image],
                transforms=image_transform or self.vae_transform,
                new_token_ids=self.new_token_ids,
                timestep=timestep,
            )
            vae_result = self.model.forward_cache_update_vae(
                self.vae_model,
                past_key_values,
                need_vae_type=need_vae_type,
                packed_latent_noise=packed_latent_noise,
                return_packed_latent_noise=return_packed_latent_noise,
                **generation_input,
            )
            if return_packed_latent_noise:
                past_key_values, packed_latent_noise = vae_result
            else:
                past_key_values = vae_result
            if debug:
                self.model.print_debug_info(generation_input)

        if vit:
            ## update vit
            if vit_attention_mode != "full":
                raise ValueError(
                    "Legacy BAGEL visual cache prefill only supports "
                    f"attention_mode='full', got {vit_attention_mode!r}"
                )
            # image = self.vit_transform.resize_transform(pil_img2rgb(image))
            generation_input, kv_lens, ropes = self.model.prepare_vit_images(
                curr_kvlens=kv_lens,
                curr_rope=ropes,
                images=[image],
                transforms=image_transform or self.vit_transform,
                new_token_ids=self.new_token_ids,
            )
            past_key_values = self.model.forward_cache_update_vit(past_key_values, **generation_input)
            if debug:
                self.model.print_debug_info(generation_input)

        gen_context['kv_lens'] = kv_lens
        gen_context['ropes'] = ropes
        gen_context['past_key_values'] = past_key_values

        if return_packed_latent_noise:
            if not vae or need_vae_type != "pure_noise":
                raise ValueError(
                    "return_packed_latent_noise requires a pure_noise VAE context update"
                )
            return gen_context, packed_latent_noise
        return gen_context

    @torch.no_grad()
    def gen_image(
            self,
            image_shape,
            gen_context,
            cfg_text_scale=4.0,
            cfg_img_scale=1.0,
            cfg_text_precontext=None,
            cfg_img_precontext=None,
            cfg_interval=(0.4, 1.0),
            cfg_renorm_min=0.0,
            cfg_renorm_type="global",
            num_timesteps=50,
            timestep_shift=3.0,
            debug=False,
            show_tqdm=True,
            image_noise=None,  # [None, Image.Image], default none for noise
    ):
        # print(cfg_renorm_type)
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        if image_noise is not None:
            if isinstance(image_noise, list):
                image_noise = [self.vae_transform.resize_transform(pil_img2rgb(img)) for img in image_noise]
            else:
                image_noise = self.vae_transform.resize_transform(pil_img2rgb(image_noise))
        generation_input = self.model.prepare_vae_latent(
            curr_kvlens=kv_lens,
            curr_rope=ropes,
            image_sizes=[image_shape],
            new_token_ids=self.new_token_ids,
            # below are added for inital noise using frame1 instead of randn noise
            image_noises=[image_noise],
            transforms=self.vae_transform,
            vae_model=self.vae_model,
        )
        if debug:
            self.model.print_debug_info(generation_input)

        # text cfg
        cfg_text_past_key_values = cfg_text_precontext['past_key_values']
        kv_lens_cfg = cfg_text_precontext['kv_lens']
        ropes_cfg = cfg_text_precontext['ropes']
        generation_input_cfg_text = self.model.prepare_vae_latent_cfg(
            curr_kvlens=kv_lens_cfg,
            curr_rope=ropes_cfg,
            image_sizes=[image_shape],
        )
        if debug:
            self.model.print_debug_info(generation_input_cfg_text)

        # img cfg
        cfg_img_past_key_values = cfg_img_precontext['past_key_values']
        kv_lens_cfg = cfg_img_precontext['kv_lens']
        ropes_cfg = cfg_img_precontext['ropes']
        generation_input_cfg_img = self.model.prepare_vae_latent_cfg(
            curr_kvlens=kv_lens_cfg,
            curr_rope=ropes_cfg,
            image_sizes=[image_shape],
        )
        if debug:
            self.model.print_debug_info(generation_input_cfg_img)

        unpacked_latent = self.model.generate_image(
            past_key_values=past_key_values,
            cfg_text_past_key_values=cfg_text_past_key_values,
            cfg_img_past_key_values=cfg_img_past_key_values,
            num_timesteps=num_timesteps,
            cfg_text_scale=cfg_text_scale,
            cfg_img_scale=cfg_img_scale,
            cfg_interval=cfg_interval,
            cfg_renorm_min=cfg_renorm_min,
            cfg_renorm_type=cfg_renorm_type,
            timestep_shift=timestep_shift,
            **generation_input,
            cfg_text_packed_position_ids=generation_input_cfg_text['cfg_packed_position_ids'],
            cfg_text_packed_query_indexes=generation_input_cfg_text['cfg_packed_query_indexes'],
            cfg_text_key_values_lens=generation_input_cfg_text['cfg_key_values_lens'],
            cfg_text_packed_key_value_indexes=generation_input_cfg_text['cfg_packed_key_value_indexes'],
            cfg_img_packed_position_ids=generation_input_cfg_img['cfg_packed_position_ids'],
            cfg_img_packed_query_indexes=generation_input_cfg_img['cfg_packed_query_indexes'],
            cfg_img_key_values_lens=generation_input_cfg_img['cfg_key_values_lens'],
            cfg_img_packed_key_value_indexes=generation_input_cfg_img['cfg_packed_key_value_indexes'],
            show_tqdm=show_tqdm,
        )

        image = self.decode_image(unpacked_latent[0], image_shape)
        return image

    def decode_image(self, latent, image_shape):
        H, W = image_shape
        h, w = H // self.model.latent_downsample, W // self.model.latent_downsample

        latent = latent.reshape(1, h, w, self.model.latent_patch_size, self.model.latent_patch_size,
                                self.model.latent_channel)
        latent = torch.einsum("nhwpqc->nchpwq", latent)
        latent = latent.reshape(1, self.model.latent_channel, h * self.model.latent_patch_size,
                                w * self.model.latent_patch_size)
        vae_param = next(self.vae_model.parameters())
        latent = latent.to(device=vae_param.device, dtype=vae_param.dtype)
        image = self.vae_model.decode(latent)
        image = (image * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0) * 255
        image = Image.fromarray((image).to(torch.uint8).cpu().numpy())

        return image

    @torch.no_grad()
    def gen_text(self,
                 gen_context,
                 max_length: int = 500,
                 do_sample: bool = True,
                 temperature: float = 1.0,
                 debug=False):
        gen_context = deepcopy(gen_context)
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']

        generation_input = self.model.prepare_start_tokens(kv_lens, ropes, self.new_token_ids)
        if debug:
            self.model.print_debug_info(generation_input)
        unpacked_latent = self.model.generate_text(
            past_key_values=past_key_values,
            max_length=max_length,
            do_sample=do_sample,
            temperature=temperature,
            end_token_id=self.new_token_ids['eos_token_id'],
            # end_token_id=151652,
            **generation_input,
        )

        output = self.tokenizer.decode(unpacked_latent[:, 0])
        return output

    @torch.no_grad()
    def gen_action(
        self,
        action_shape,
        gen_context,
        cfg_text_scale=4.0,
        cfg_text_precontext=None,
        cfg_interval=(0.0, 1.0),
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        num_timesteps=10,
        timestep_shift=1.0,
        debug=False,
        show_tqdm=True,
        action_noise=None,
        action_dim_mask=None,
        action_default_value=0.0,
    ):
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        generation_input = self.model.prepare_action_latent_upvla_vpp(
                curr_kvlens=kv_lens,
                curr_rope=ropes,
                action_shapes=[action_shape],
                new_token_ids=self.new_token_ids,
                intrinsic_latent=[gen_context['intrinsic_latent']] if self.use_intrinsic else None,
                wrist_extrinsic_latent=[gen_context.get('wrist_extrinsic_latent')] if self.use_wrist_extrinsic else None,
                wrist_intrinsic_latent=[gen_context.get('wrist_intrinsic_latent')] if self.use_wrist_intrinsic else None,
                proprio_latent=[gen_context['proprio_latent']] if self.use_proprio else None,
        )
        if action_noise is not None:
            generation_input["packed_action_init_noises"] = action_noise.clone()
        cfg_text_generation_input = None
        cfg_text_past_key_values = None
        if cfg_text_scale > 1.0:
            if cfg_text_precontext is None:
                raise ValueError("Text CFG needs a text-dropped precontext")
            cfg_text_generation_input = self.model.prepare_action_latent_upvla_vpp(
                    curr_kvlens=cfg_text_precontext['kv_lens'],
                    curr_rope=cfg_text_precontext['ropes'],
                    action_shapes=[action_shape],
                    new_token_ids=self.new_token_ids,
                    intrinsic_latent=[cfg_text_precontext['intrinsic_latent']]
                    if self.use_intrinsic else None,
                    wrist_extrinsic_latent=[cfg_text_precontext.get('wrist_extrinsic_latent')]
                    if self.use_wrist_extrinsic else None,
                    wrist_intrinsic_latent=[cfg_text_precontext.get('wrist_intrinsic_latent')]
                    if self.use_wrist_intrinsic else None,
                    proprio_latent=[cfg_text_precontext['proprio_latent']]
                    if self.use_proprio else None,
            )
            cfg_text_generation_input["packed_action_init_noises"] = generation_input[
                "packed_action_init_noises"
            ].clone()
            cfg_text_past_key_values = cfg_text_precontext['past_key_values']
        if debug:
            self.model.print_debug_info(generation_input)

        return self.model.generate_action_upvla_vpp(
            past_key_values=past_key_values,
            num_timesteps=num_timesteps,
            cfg_text_scale=cfg_text_scale,
            cfg_interval=cfg_interval,
            cfg_renorm_min=cfg_renorm_min,
            cfg_renorm_type=cfg_renorm_type,
            timestep_shift=timestep_shift,
            show_tqdm=show_tqdm,
            cfg_text_generation_input=cfg_text_generation_input,
            cfg_text_past_key_values=cfg_text_past_key_values,
            action_dim_mask=action_dim_mask,
            action_default_value=action_default_value,
            **generation_input,
        )[0]

    @torch.no_grad()
    def interleave_inference_action_sequence(
        self,
        *,
        images_by_name,
        text,
        sequence_config,
        intrinsic,
        proprio,
        action_shape,
        wrist_extrinsic=None,
        wrist_intrinsic=None,
        cfg_text_scale=4.0,
        cfg_interval=(0.0, 1.0),
        timestep_shift=1.0,
        num_timesteps=10,
        cfg_renorm_min=0.0,
        cfg_renorm_type="text_channel",
        action_noise=None,
        action_dim_mask=None,
        action_default_value=0.0,
        debug=False,
        show_tqdm=False,
        vae_seed=None,
    ):
        """Run action generation from the literal Verse training sequence.

        Loss-bearing VAE targets are deliberately omitted: their training
        attention mode is ``noise``, so later action tokens cannot see them.
        The unconditional branch drops only text and retains the current-image,
        pure-noise and state inputs.
        """
        from data.verse.sequence import normalize_sequence_config
        import os

        sequence_config = normalize_sequence_config(sequence_config)
        gen_context = self.init_gen_context()
        cfg_text_context = None
        text_cfg_enabled = float(cfg_text_scale) > 1.0
        pack_prefix = (
            hasattr(self, "update_context_images_batch")
            and not debug
            and os.environ.get("UAM_QWEN35_PACK_PREFIX", "1") == "1"
        )

        from .packed_prefix import action_prefill

        with (
            torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16),
            action_prefill(self, sequence_config, images_by_name, text_cfg_enabled, debug, vae_seed) as request,
        ):
            def update_image(image, context, **kwargs):
                if request is not None:
                    return request.update_image(self, image, context, **kwargs)
                return self.update_context_image(pil_img2rgb(image), context, **kwargs)

            idx = 0
            while idx < len(sequence_config):
                item = sequence_config[idx]
                item_type = item["type"]
                if item_type == "vit_image" and pack_prefix:
                    entries = []
                    while idx < len(sequence_config) and sequence_config[idx]["type"] == "vit_image":
                        vit_item = sequence_config[idx]
                        vit_attention_mode = _sequence_attention_mode(
                            vit_item, supported={"causal", "full"}
                        )
                        image = images_by_name.get(vit_item["name"])
                        entries.append((pil_img2rgb(image) if image is not None else None, vit_attention_mode))
                        idx += 1
                    trailing_text = None
                    if (
                        not text_cfg_enabled
                        and cfg_text_context is None
                        and idx < len(sequence_config)
                        and sequence_config[idx]["type"] == "text"
                    ):
                        _sequence_attention_mode(sequence_config[idx], supported={"causal"})
                        trailing_text = text
                        idx += 1
                    gen_context = self.update_context_images_batch(
                        entries, gen_context, trailing_text=trailing_text
                    )
                    if cfg_text_context is not None:
                        cfg_text_context = self.update_context_images_batch(
                            entries, cfg_text_context, trailing_text=None
                        )
                    continue
                idx += 1
                if item_type == "vit_image":
                    vit_attention_mode = _sequence_attention_mode(
                        item, supported={"causal", "full"}
                    )
                    image = images_by_name.get(item["name"])
                    if image is None:
                        self.advance_context_rope(gen_context)
                        if cfg_text_context is not None:
                            self.advance_context_rope(cfg_text_context)
                    else:
                        gen_context = update_image(
                            image, gen_context, vae=False, vit=True,
                            debug=debug,
                            vit_attention_mode=vit_attention_mode,
                        )
                        if cfg_text_context is not None:
                            cfg_text_context = update_image(
                                image, cfg_text_context,
                                vae=False, vit=True, debug=debug,
                                vit_attention_mode=vit_attention_mode,
                            )
                elif item_type == "text":
                    _sequence_attention_mode(item, supported={"causal"})
                    if text_cfg_enabled and cfg_text_context is None:
                        cfg_text_context = self.fork_gen_context(gen_context)
                    gen_context = self.update_context_text(text, gen_context, debug=debug)
                elif item_type == "vae_image":
                    if item.get("loss", False):
                        _sequence_attention_mode(item, supported={"noise"})
                        # Training's noise split is invisible to all later
                        # splits. Do not cache it for action inference, because
                        # an ordinary inference KV prefix would make it visible.
                        # The target contributes no inference KV, but training
                        # still applies its configured position advance before
                        # the following action/state slot.
                        position_advance = int(item.get("position_advance", 0))
                        if position_advance:
                            self.advance_context_rope(
                                gen_context, slots=position_advance
                            )
                            if cfg_text_context is not None:
                                self.advance_context_rope(
                                    cfg_text_context, slots=position_advance
                                )
                        continue
                    if not item.get("condition", True):
                        continue
                    _sequence_attention_mode(item, supported={"full"})
                    key = item.get("key")
                    keys = [key] if isinstance(key, str) else list(key or [])
                    image = next(
                        (
                            images_by_name.get(candidate)
                            for candidate in (item.get("name"), *keys)
                            if images_by_name.get(candidate) is not None
                        ),
                        None,
                    )
                    if image is None:
                        image = next((value for value in images_by_name.values() if value is not None), None)
                    if image is None:
                        raise ValueError(f"VAE sequence item {item['name']!r} has no image")
                    vae_type = item.get("vae_type", "clean")
                    if cfg_text_context is not None and vae_type == "pure_noise":
                        # Text CFG must differ only in text conditioning.  Reuse
                        # the exact raw VAE noise in both branches while still
                        # evaluating each branch against its own KV prefix.
                        gen_context, shared_latent_noise = update_image(
                            image, gen_context, vae=True, vit=False,
                            need_vae_type=vae_type, debug=debug,
                            return_packed_latent_noise=True,
                        )
                        cfg_text_context = update_image(
                            image, cfg_text_context, vae=True, vit=False,
                            need_vae_type=vae_type, debug=debug,
                            packed_latent_noise=shared_latent_noise,
                        )
                    else:
                        gen_context = update_image(
                            image, gen_context, vae=True, vit=False,
                            need_vae_type=vae_type, debug=debug,
                        )
                        if cfg_text_context is not None:
                            cfg_text_context = update_image(
                                image, cfg_text_context,
                                vae=True, vit=False,
                                need_vae_type=vae_type, debug=debug,
                            )
                elif item_type in {"intrinsic", "wrist_extrinsic", "wrist_intrinsic", "proprio"}:
                    _sequence_attention_mode(item, supported={"full"})
                    # Appended as full-attention query tokens by
                    # prepare_action_latent_upvla_vpp in intrinsic-wrist-proprio order.
                    continue
                elif item_type == "action":
                    _sequence_attention_mode(item, supported={"full"})
                    break
                else:
                    raise ValueError(f"Unsupported action sequence item {item_type!r}")

            if request is not None:
                request.finish()

            self.set_action_conditions(
                gen_context,
                intrinsic=intrinsic,
                proprio=proprio,
                wrist_extrinsic=wrist_extrinsic,
                wrist_intrinsic=wrist_intrinsic,
            )
            if text_cfg_enabled:
                if cfg_text_context is None:
                    cfg_text_context = self.fork_gen_context(gen_context)
                self.set_action_conditions(
                    cfg_text_context,
                    intrinsic=intrinsic,
                    proprio=proprio,
                    wrist_extrinsic=wrist_extrinsic,
                    wrist_intrinsic=wrist_intrinsic,
                )

            return self.gen_action(
                action_shape,
                gen_context,
                cfg_text_scale=float(cfg_text_scale),
                cfg_text_precontext=cfg_text_context,
                cfg_interval=cfg_interval,
                timestep_shift=timestep_shift,
                # Model generation consumes N time points for N-1 Euler updates.
                num_timesteps=int(num_timesteps) + 1,
                cfg_renorm_min=cfg_renorm_min,
                cfg_renorm_type=cfg_renorm_type,
                action_noise=action_noise,
                action_dim_mask=action_dim_mask,
                action_default_value=action_default_value,
                debug=debug,
                show_tqdm=show_tqdm,
            )

    @torch.no_grad()
    def interleave_inference_wo_action(
        self,
        input_lists: List[Union[str, Image.Image]],
        understanding_output=False,
        system_prompt=None,
        max_think_token_n=1000,
        do_sample=False,
        text_temperature=0.3,
        cfg_text_scale=4.0,
        cfg_img_scale=1.0,
        cfg_interval=[0.4, 1.0],
        timestep_shift=3.0,
        num_timesteps=30,
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        image_shapes=(1024, 1024),
        debug=False,
        show_tqdm=True,
        image_noise_mode="noise",  # [noise, frame1], default noise
        image_noise=None,
        use_vae_for_understanding_output=False,
        sequence_config=None,
        sequence_images=None,
    ) -> List[Union[str, Image.Image]]:

        output_list = []
        gen_context = self.init_gen_context()
        cfg_text_context = deepcopy(gen_context)
        cfg_img_context = deepcopy(gen_context)
        if image_noise_mode == "noise":
            assert image_noise is None, f"image_noise must be None when image_noise_mode is 'noise', but got {image_noise_mode}"
        elif image_noise_mode == "frame1":
            assert image_noise is not None, f"image_noise must not be None when image_noise_mode is 'frame1', but got {image_noise_mode}"
        else:
            raise ValueError(f"image_noise_mode must be in ['noise', 'frame1'], but got {image_noise_mode}")
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            if system_prompt:
                gen_context = self.update_context_text(system_prompt, gen_context, debug=debug)
                cfg_img_context = self.update_context_text(system_prompt, cfg_img_context, debug=debug)

            if sequence_config is not None and not understanding_output:
                if not isinstance(sequence_config, list):
                    from data.verse.sequence import normalize_sequence_config
                    sequence_config = normalize_sequence_config(sequence_config)

                image_inputs = [
                    item for item in input_lists
                    if isinstance(item, Image.Image) or item is None
                ]
                text_inputs = [item for item in input_lists if isinstance(item, str)]
                vit_items = [item for item in sequence_config if item.get("type") == "vit_image"]
                images_by_key = {}
                images_by_name = {}
                for index, item in enumerate(vit_items):
                    image = image_inputs[index] if index < len(image_inputs) else None
                    if sequence_images is not None and item["name"] in sequence_images:
                        image = sequence_images[item["name"]]
                    if image is not None:
                        image = pil_img2rgb(image)
                        images_by_name[item.get("name")] = image
                        keys = item.get("key")
                        if isinstance(keys, str):
                            keys = [keys]
                        elif not isinstance(keys, (list, tuple)):
                            keys = []
                        for key in keys:
                            images_by_key.setdefault(key, image)

                text_index = 0
                vae_output_shape_image = None
                text_cfg_enabled = cfg_text_scale > 1.0
                img_cfg_enabled = cfg_img_scale > 1.0
                # A system prompt is intentionally absent from text CFG in the
                # existing behavior, so those branches have diverged already.
                text_cfg_branched = text_cfg_enabled and bool(system_prompt)
                for item in sequence_config:
                    item_type = item.get("type")
                    if item_type == "vit_image":
                        vit_attention_mode = _sequence_attention_mode(
                            item, supported={"causal", "full"}
                        )
                        image = images_by_name.get(item.get("name"))
                        if image is None:
                            # Training advances one RoPE position for a masked
                            # or unavailable ViT view even though it adds no KV.
                            self.advance_context_rope(gen_context)
                            if img_cfg_enabled:
                                self.advance_context_rope(cfg_img_context)
                            if text_cfg_branched:
                                self.advance_context_rope(cfg_text_context)
                            continue
                        gen_context = self.update_context_image(
                            image, gen_context, vae=False, debug=debug,
                            vit_attention_mode=vit_attention_mode,
                        )
                        # Image CFG mirrors a training-time dropped ViT input:
                        # keep no image KV, but retain this view's RoPE slot.
                        if img_cfg_enabled:
                            self.advance_context_rope(cfg_img_context)
                        if text_cfg_branched:
                            cfg_text_context = self.update_context_image(
                                image, cfg_text_context, vae=False, debug=debug,
                                vit_attention_mode=vit_attention_mode,
                            )
                    elif item_type == "text":
                        _sequence_attention_mode(item, supported={"causal"})
                        if not text_inputs:
                            continue
                        text = text_inputs[min(text_index, len(text_inputs) - 1)]
                        text_index += 1
                        if text_cfg_enabled and not text_cfg_branched:
                            # Everything before this text item is byte-for-byte
                            # the same condition prefix. Reuse that exact cache
                            # and branch only where text dropout diverges.
                            cfg_text_context = self.fork_gen_context(gen_context)
                            text_cfg_branched = True
                        gen_context = self.update_context_text(text, gen_context, debug=debug)
                        if img_cfg_enabled:
                            cfg_img_context = self.update_context_text(
                                text, cfg_img_context, debug=debug
                            )
                        # Text dropout in training removes the complete text
                        # item and therefore does not advance the RoPE counter.
                    elif item_type == "vae_image":
                        vae_keys = item.get("key")
                        if isinstance(vae_keys, str):
                            vae_keys = [vae_keys]
                        elif not isinstance(vae_keys, (list, tuple)):
                            vae_keys = []
                        image = next(
                            (images_by_key[key] for key in vae_keys if key in images_by_key),
                            None,
                        )
                        if sequence_images is not None and item["name"] in sequence_images:
                            image = sequence_images[item["name"]]
                            if image is None:
                                raise ValueError(f"Configured VAE slot {item['name']!r} has no image")
                        if image is None:
                            image = next(
                                (candidate for candidate in image_inputs if candidate is not None),
                                None,
                            )
                        if image is None:
                            raise ValueError("Configured VAE input has no available image")
                        vae_input_image = pil_img2rgb(image)
                        vae_output_shape_image = self.vae_transform.resize_transform(
                            vae_input_image
                        )
                        if item.get("loss", False):
                            _sequence_attention_mode(
                                item, supported={"noise", "full"}
                            )
                            # The configured loss item is the image generated by
                            # gen_image below, not another observed condition.
                            # Positions after it are training-only companions
                            # (e.g. VPP pure noise and action tokens).
                            break
                        if not item.get("condition", True):
                            continue
                        _sequence_attention_mode(item, supported={"full"})
                        gen_context = self.update_context_image(
                            vae_input_image,
                            gen_context,
                            vit=False,
                            vae=True,
                            debug=debug,
                        )
                        if text_cfg_branched:
                            cfg_text_context = self.update_context_image(
                                vae_input_image,
                                cfg_text_context,
                                vit=False,
                                vae=True,
                                debug=debug,
                            )
                    elif item_type in {"action", "proprio", "intrinsic", "wrist_extrinsic", "wrist_intrinsic"}:
                        raise ValueError(
                            f"WM inference without action cannot consume sequence item {item_type!r}"
                        )
                    else:
                        raise ValueError(f"Unsupported sequence item type: {item_type!r}")

                if not text_cfg_branched:
                    # CFG is disabled, or the sequence contains no text. The
                    # CFG arguments are unused by the model, but gen_image still
                    # expects a valid context for latent-position preparation.
                    cfg_text_context = self.fork_gen_context(gen_context)
                if vae_output_shape_image is None:
                    raise ValueError("Configured WM inference sequence needs a VAE image item")
                image_shapes = vae_output_shape_image.size[::-1]

            else:
                for i, input_term in enumerate(input_lists):

                    if isinstance(input_term, str):
                        # cfg_text_context: 只跳过最后一轮的字，其余字和图都保留
                        # cfg_img_context: 跳过所有的图，只留字
                        cfg_text_context = self.fork_gen_context(gen_context)
                        gen_context = self.update_context_text(input_term, gen_context, debug=debug)
                        cfg_img_context = self.update_context_text(input_term, cfg_img_context, debug=debug)

                    elif isinstance(input_term, Image.Image):
                        # Pass the original image to the ViT transform. Using
                        # the VAE resize here caused an extra interpolation and
                        # did not match the training data path.
                        input_term = pil_img2rgb(input_term)
                        gen_context = self.update_context_image(
                            input_term,
                            gen_context,
                            vae=False,
                            debug=debug,
                        )

                        cfg_text_context = self.fork_gen_context(gen_context)

                    else:
                        raise ValueError(f"Unsupported input type: {type(input_term)}")
                    if debug:
                        print("gen_context", gen_context)

            if understanding_output:
                gen_text = self.gen_text(
                    gen_context,
                    do_sample=do_sample,
                    temperature=text_temperature,
                    max_length=max_think_token_n,
                    debug=debug)
                output_list.append(gen_text)

            elif sequence_config is None:
                if isinstance(input_lists[0], Image.Image):
                    vae_input_image = pil_img2rgb(input_lists[0])
                else:
                    vae_input_image = pil_img2rgb(input_lists[1])
                vae_output_shape_image = self.vae_transform.resize_transform(vae_input_image)
                print("#" * 10, "Make sure the image to be generated is the first image in input_lists")
                # gen_context = self.update_context_image(input_term, gen_context, vae=not understanding_output, debug=debug)
                gen_context = self.update_context_image(
                    vae_input_image,
                    gen_context,
                    # vae=use_vae_for_understanding_output if understanding_output else True,
                    vit=False,
                    vae=True,
                    debug=debug,
                )
                # Text CFG must mirror training-time text dropout: retain every
                # visual condition (including the clean VAE input) and omit only
                # the instruction tokens.
                if cfg_text_scale > 1.0:
                    cfg_text_context = self.update_context_image(
                        vae_input_image,
                        cfg_text_context,
                        vit=False,
                        vae=True,
                        debug=debug,
                    )
                # gen_context = self.update_context_image(input_term, gen_context, vae=True, debug=debug)

                image_shapes = vae_output_shape_image.size[::-1]

            if not understanding_output:
                img = self.gen_image(
                    image_shapes,
                    gen_context,
                    cfg_text_precontext=cfg_text_context,
                    cfg_img_precontext=cfg_img_context,
                    cfg_text_scale=cfg_text_scale,
                    cfg_img_scale=cfg_img_scale,
                    cfg_interval=cfg_interval,
                    timestep_shift=timestep_shift,
                    # generate_image constructs N time points and therefore
                    # performs N-1 Euler updates. Add the terminal point here
                    # so the public num_timesteps value is the update count.
                    num_timesteps=num_timesteps + 1,
                    cfg_renorm_min=cfg_renorm_min,
                    cfg_renorm_type=cfg_renorm_type,
                    debug=debug,
                    show_tqdm=show_tqdm,
                    image_noise=image_noise,
                )

                output_list.append(img)

        return output_list
