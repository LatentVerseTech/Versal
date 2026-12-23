"""Shared-prefix VLA/VQA inferencer; official-template QA remains opt-in."""
from contextlib import nullcontext
import json
from pathlib import Path
from PIL import Image
import torch
from torch import nn
from transformers import Qwen2VLProcessor

from inference.inferencer import InterleaveInferencer as LegacyInferencer
from .vlm_qwen35_mot import Qwen35MoTVLM


def vlm_view(model):
    # A transient view shares exactly the loaded UAM VLM parameters; it creates
    # no duplicate expert and never reloads a second pretrained model for QA.
    view = Qwen35MoTVLM.__new__(Qwen35MoTVLM)
    nn.Module.__init__(view)
    view.config = model.language_model.config
    view.visual = model.vit_model.vision_model
    view.language_model = model.language_model.model
    view.lm_head = model.language_model.lm_head
    view.rope_deltas = None
    view.training = model.training
    view.inference_logits_to_keep = 1 if getattr(model, "_inference_speed_enabled", False) else 0
    return view


class Qwen35InterleaveInferencer(LegacyInferencer):
    @staticmethod
    def fork_gen_context(gen_context):
        fork = LegacyInferencer.fork_gen_context(gen_context)
        for name in ('qwen35_next_text_logits', 'qwen35_text_length'):
            if hasattr(gen_context['past_key_values'], name):
                setattr(fork['past_key_values'], name, getattr(gen_context['past_key_values'], name))
        return fork

    @torch.no_grad()
    def interleave_inference_wo_action(self, input_lists, understanding_output=False,
                                       system_prompt=None, max_think_token_n=1000,
                                       do_sample=False, text_temperature=0.3,
                                       sequence_format='aligned', vit_attention_mode=None, **kwargs):
        if sequence_format not in ('aligned', 'official'):
            raise ValueError('sequence_format must be aligned or official')
        if sequence_format == 'official' or system_prompt is not None:
            return self.interleave_inference_official(input_lists, understanding_output=understanding_output,
                system_prompt=system_prompt, max_think_token_n=max_think_token_n,
                do_sample=do_sample, text_temperature=text_temperature, **kwargs)
        if vit_attention_mode is None:
            vit_attention_mode = getattr(self, 'vqa_vit_attention_mode', 'full')
        if not understanding_output:
            raise ValueError('Use interleave_inference_action_sequence for actions; WM is unsupported')
        context = self.init_gen_context()
        texts = []
        device = self.model.language_model.device
        autocast = torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
        with autocast:
            for item in input_lists:
                if isinstance(item, Image.Image):
                    if texts:
                        raise ValueError('Aligned single-turn input requires images before question text')
                    if vit_attention_mode is None:
                        raise ValueError('Saved profiles do not define one VQA image attention mode; '
                                         'select dataset_profile or pass vit_attention_mode explicitly')
                    self.update_context_image(item.convert('RGB'), context, vit_attention_mode=vit_attention_mode)
                elif isinstance(item, str):
                    texts.append(item)
                else:
                    raise TypeError(f'Expected image or text, got {type(item)}')
            self.update_context_text(''.join(texts), context)
            output = self.model.generate_text(past_key_values=context['past_key_values'],
                **self.model.prepare_start_tokens(context['kv_lens'], context['ropes'], self.new_token_ids),
                max_length=max_think_token_n, do_sample=do_sample, temperature=text_temperature,
                end_token_id=self.new_token_ids['eos_token_id'])
        self.last_generated_token_ids = output[:, 0].tolist()
        return [self.tokenizer.decode(self.last_generated_token_ids, skip_special_tokens=True)]

    @torch.no_grad()
    def update_context_image(self, image, gen_context, vae=False, vit=True, debug=False,
                             vit_attention_mode="full", **kwargs):
        if vae or not vit:
            raise ValueError("Qwen3.5 VLA supports only ViT image conditioning")
        if vit_attention_mode not in ("full", "causal"):
            raise ValueError("ViT attention mode must be full or causal")
        inputs, lengths, ropes = self.model.prepare_vit_images(
            gen_context["kv_lens"], gen_context["ropes"], [image], self.vit_transform, self.new_token_ids)
        gen_context["past_key_values"] = self.model.forward_cache_update_vit(
            gen_context["past_key_values"], is_causal=vit_attention_mode == "causal", **inputs)
        gen_context.update(kv_lens=lengths, ropes=ropes)
        return gen_context

    @torch.no_grad()
    def interleave_inference_official(self, input_lists, understanding_output=False,
                                       system_prompt=None, max_think_token_n=1000,
                                       do_sample=False, text_temperature=0.3, **kwargs):
        if not understanding_output:
            raise ValueError("Qwen3.5 VLA has no WM generation; use interleave_inference_action_sequence for actions")
        path = self.model.language_model.config._name_or_path
        processor = getattr(self, "_processor", None)
        if processor is None:
            processor = Qwen2VLProcessor.from_pretrained(path)
            self._processor = processor
        content, images = [], []
        for item in input_lists:
            if isinstance(item, Image.Image):
                images.append(item.convert("RGB"))
                content.append({"type": "image"})
            elif isinstance(item, str):
                content.append({"type": "text", "text": item})
            else:
                raise TypeError(f"Expected PIL image or text, got {type(item)}")
        messages = [] if system_prompt is None else [{"role": "system", "content": system_prompt}]
        messages.append({"role": "user", "content": content})
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        area = getattr(getattr(self.vit_transform, "resize_transform", None), "max_area", 65536)
        inputs = processor(text=[text], images=images or None, return_tensors="pt",
                           min_pixels=min(65536, area), max_pixels=area)
        inputs.pop("token_type_ids", None)
        device = self.model.language_model.device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        inputs["mm_token_type_ids"] = (inputs["input_ids"] == self.model.language_model.config.image_token_id).long()
        context = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
        with context:
            output = vlm_view(self.model).generate(**inputs, max_new_tokens=max_think_token_n,
                                                   do_sample=do_sample, temperature=text_temperature)
        generated = output[0, inputs["input_ids"].shape[1]:].tolist()
        self.last_generated_token_ids = generated
        return [processor.tokenizer.decode(generated, skip_special_tokens=True)]

    # Also preserve the public spelling used by VQA-only callers.
    interleave_inference = interleave_inference_wo_action

    @torch.no_grad()
    def update_context_images_batch(self, entries, gen_context, *, trailing_text=None):
        """Pack multiple consecutive ViT views (and optional text) into one prefix call."""
        inputs, lengths, ropes = self.model.prepare_vit_images_multi(
            gen_context["kv_lens"],
            gen_context["ropes"],
            entries,
            self.vit_transform,
            self.new_token_ids,
            trailing_text=trailing_text,
            tokenizer=self.tokenizer,
        )
        if inputs is not None:
            gen_context["past_key_values"] = self.model.forward_cache_update_vit_multi(
                gen_context["past_key_values"], **inputs
            )
        gen_context.update(kv_lens=lengths, ropes=ropes)
        return gen_context

    def interleave_inference_action_sequence(self, *, sequence_config=None, action_shape=None,
                                            timestep_shift=None, **kwargs):
        profile = getattr(self, 'inference_profile', None)
        if sequence_config is None:
            if profile is None or profile['sequence'] is None:
                raise ValueError('Select dataset_profile when loading, or provide sequence_config')
            sequence_config = profile['sequence']
        if action_shape is None:
            horizons = [item['horizon'] for item in sequence_config
                        if item['type'] == 'action' and 'horizon' in item]
            if not horizons and profile is not None:
                horizon = profile['unified_action_args'].get('action_horizon')
                horizons = [horizon] if horizon is not None else []
            if len(horizons) != 1:
                raise ValueError('Provide action_shape or a saved profile with one action horizon')
            action_shape = (horizons[0], self.model.language_model.config.action_dim)
        if timestep_shift is None:
            timestep_shift = self.model.config.timestep_shift
        # Offline ACT supplies deterministic CPU noise. Legacy gen_action
        # replaces the already device-moved model inputs with that tensor.
        # Unlike accelerate-dispatched BAGEL, this adapter has no device hooks.
        if torch.is_tensor(kwargs.get('action_noise')):
            kwargs['action_noise'] = kwargs['action_noise'].to(self.model.language_model.device)
        return super().interleave_inference_action_sequence(sequence_config=sequence_config,
            action_shape=action_shape, timestep_shift=timestep_shift, **kwargs)


def checkpoint_options(checkpoint):
    """Prefer checkpoint-local model options; retain legacy run-argument inspection."""
    if checkpoint is None:
        return {}, {}
    from .inference_config import FILENAME, TEXT_KEYS, checkpoint_folder, read_inference_config
    if (checkpoint_folder(checkpoint) / FILENAME).is_file():
        saved = read_inference_config(checkpoint)
        return saved['text_options'], saved['model_options']
    checkpoint = Path(checkpoint)
    folder = checkpoint if checkpoint.is_dir() else checkpoint.parent
    for root in (folder, *list(folder.parents)[:3]):
        path = root / "model_args.json"
        if not path.is_file():
            continue
        values = json.loads(path.read_text())
        if values.get("model_family") != "uam_qwen35":
            raise ValueError(f"Checkpoint run {root} is not a uam_qwen35 model")
        text_keys = TEXT_KEYS
        top_keys = ("max_action_lens", "vit_max_num_patch_per_side", "interpolate_pos", "connector_act")
        text = {key: values[key] for key in text_keys if key in values}
        top = {key: values[key] for key in top_keys if key in values}
        training = root / "training_args.json"
        if training.is_file():
            training = json.loads(training.read_text())
            top.update({key: training[key] for key in ("timestep_shift", "visual_und", "action_pred", "action_noise_repeats", "action_repeat_sampling")
                        if key in training})
        return text, top
    return {}, {}


def load_for_inference(model_path, checkpoint=None, device="cuda", dtype=torch.bfloat16,
                       dataset_profile=None, inference_config_path=None,
                       legacy_sequence_contract=None, **config_kwargs):
    from data.data_utils import add_special_tokens
    from data.transforms import ImageTransform
    from . import Bagel, BagelConfig, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
    from safetensors.torch import load_file
    from .inference_config import read_inference_config, select_profile, visual_options
    from modeling.bagelvla.vla_utils import ActionFlowSampler
    saved = read_inference_config(checkpoint, config_path=inference_config_path,
                                  legacy_sequence_contract=legacy_sequence_contract)
    profile = select_profile(saved, dataset_profile)
    transform_args, attention_mode = visual_options(saved, profile)
    text_options, top_options = ((dict(saved['text_options']), dict(saved['model_options']))
                                if saved is not None else checkpoint_options(checkpoint))
    for key in ("max_action_lens", "vit_max_num_patch_per_side", "timestep_shift"):
        if key in config_kwargs:
            top_options[key] = config_kwargs.pop(key)
    text_options.update(config_kwargs)
    config = Qwen2Config.from_pretrained(model_path, **text_options)
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device(device):
            language = Qwen2ForCausalLM.from_pretrained(model_path, config=config)
            vision_config = SiglipVisionConfig.from_pretrained(model_path)
            vision = SiglipVisionModel.from_pretrained(model_path, config=vision_config)
            model = Bagel(language, vision, BagelConfig(llm_config=config, vit_config=vision_config, **top_options),
                          action_flow_sampler=ActionFlowSampler(saved['action_flow_sampling'] if saved else 'beta'))
    finally:
        torch.set_default_dtype(previous_dtype)
    tokenizer = Qwen2VLProcessor.from_pretrained(model_path).tokenizer
    tokenizer, token_ids, _ = add_special_tokens(tokenizer)
    model.language_model.resize_token_embeddings(len(tokenizer))
    if checkpoint:
        checkpoint = Path(checkpoint)
        if checkpoint.is_dir():
            checkpoint = checkpoint / "model.safetensors"
        state = load_file(str(checkpoint))
        # UAMQwen35 restores missing aliases only for tied models.
        # Untied checkpoints must contain their independent language head.
        model.load_state_dict(state, strict=True)
    model.eval()
    runner = Qwen35InterleaveInferencer(model, None, tokenizer, None,
        ImageTransform(**transform_args), token_ids,
        use_proprio=config.use_proprio, use_intrinsic=config.use_intrinsic,
        use_wrist_extrinsic=getattr(config, 'use_wrist_extrinsic', False),
        use_wrist_intrinsic=getattr(config, 'use_wrist_intrinsic', False))
    runner.vqa_vit_attention_mode = attention_mode
    runner.inference_config = saved
    runner.inference_profile = profile
    runner.inference_profiles = saved['profiles'] if saved else {}
    runner.unified_action_args = profile['unified_action_args'] if profile else None
    runner.action_statistics = None
    if profile is not None and profile['group'] in saved['action_statistics']:
        from data.action_space import select_statistics_for_dataset
        runner.action_statistics = select_statistics_for_dataset(
            saved['action_statistics'][profile['group']], profile['source'])
    return runner


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--prompt", default="用一句话介绍你自己。")
    parser.add_argument("--image")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--sequence_format", choices=['aligned', 'official'], default='aligned')
    parser.add_argument('--dataset_profile')
    parser.add_argument('--inference_config_path')
    parser.add_argument('--legacy_sequence_contract')
    parser.add_argument('--vit_attention_mode', choices=['full', 'causal'])
    args = parser.parse_args()
    inferencer = load_for_inference(args.model_path, args.checkpoint, dataset_profile=args.dataset_profile,
        inference_config_path=args.inference_config_path, legacy_sequence_contract=args.legacy_sequence_contract)
    items = ([Image.open(args.image)] if args.image else []) + [args.prompt]
    print(inferencer.interleave_inference_wo_action(items, understanding_output=True,
                max_think_token_n=args.max_new_tokens, sequence_format=args.sequence_format,
                vit_attention_mode=args.vit_attention_mode)[0])
