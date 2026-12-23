"""UAM packed train/decode contract backed by native Qwen3.5 MoT math."""
import copy
import torch
from torch import nn

from modeling.bagelvla.qwen2_navit import NaiveCache, BaseNavitOutputWithPast
from .configuration_uam_qwen35 import UAMQwen35TextConfig
from .hybrid_cache import Qwen35HybridCache
from .loading import load_component
from .modeling_qwen35_mot import Qwen35MoTModel
from .visual_context import PackedVisualContext


def fork_cache(source, clone_states=True):
    """KV tensors are immutable; only the recurrent/conv workspace needs a copy."""
    result = Qwen35HybridCache(source.layer_types)
    for index, state in source.gdn_states.items():
        result.set_gdn_state(index, state.clone() if clone_states else state)
    result.attention_states = dict(source.attention_states)
    result.seen_tokens = source.seen_tokens
    return result


class UAMQwen35ForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = Qwen35MoTModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.visual_context = PackedVisualContext()

    @property
    def device(self):
        return self.model.embed_tokens.weight.device

    @classmethod
    def from_pretrained(cls, path, config=None, torch_dtype=None, **kwargs):
        config = config or UAMQwen35TextConfig.from_pretrained(path)
        model = cls(config)
        if torch_dtype is not None:
            model.to(dtype=torch_dtype)
        def map_key(key):
            if key.startswith("model.language_model.") or key.startswith("language_model."):
                mapped = model.model._map_official_und_key(key)
                if mapped is None:
                    raise RuntimeError(f"Unknown official text parameter {key}")
                return "model." + mapped
            if key == "lm_head.weight" and not config.tie_word_embeddings:
                # In action-only tied mode, the official input embedding is
                # authoritative; never overwrite it with an untied output head.
                return key
        required = {"model." + key for key in model.model.state_dict() if ".act." not in key and "adaln" not in key}
        if not config.tie_word_embeddings:
            required.add("lm_head.weight")
        model.pretrained_audit = load_component(model, path, map_key, required)
        return model

    def init_moe(self):
        self.model.copy_und_to_branches()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def resize_token_embeddings(self, size):
        old = self.model.embed_tokens
        # Official Qwen has reserved vocabulary rows. Never truncate them merely
        # because len(tokenizer) is smaller than the pretrained embedding table.
        size = max(int(size), old.num_embeddings)
        if size == old.num_embeddings:
            return old
        new = nn.Embedding(size, old.embedding_dim, device=old.weight.device, dtype=old.weight.dtype)
        with torch.no_grad():
            new.weight[:old.num_embeddings].copy_(old.weight)
            new.weight[old.num_embeddings:].copy_(old.weight.mean(0))
        self.model.embed_tokens = new
        if self.config.tie_word_embeddings:
            self.lm_head = nn.Linear(old.embedding_dim, size, bias=False,
                                     device=old.weight.device, dtype=old.weight.dtype)
            self.lm_head.weight = new.weight
        else:
            head = nn.Linear(old.embedding_dim, size, bias=False,
                             device=old.weight.device, dtype=old.weight.dtype)
            with torch.no_grad():
                head.weight[:self.lm_head.out_features].copy_(self.lm_head.weight)
            self.lm_head = head
        self.config.vocab_size = size
        return new

    def forward(self, packed_sequence, sample_lens, attention_mask, packed_position_ids,
                packed_und_token_indexes=None, packed_gen_token_indexes=None,
                packed_act_token_indexes=None, packed_proprio_token_indexes=None,
                action_time_embedding=None, action_repeat_layout=None):
        if packed_gen_token_indexes is not None and packed_gen_token_indexes.numel():
            raise ValueError("GEN tokens are unsupported in Qwen3.5 VLA")
        positions = self.visual_context.build_mrope_position_ids(packed_position_ids)
        if action_repeat_layout is not None:
            positions = positions.index_select(-1, action_repeat_layout.mapping)
        output = self.model(inputs_embeds=packed_sequence, sample_lens=sample_lens,
                          position_ids=positions, attention_mask=attention_mask,
                          packed_und_token_indexes=packed_und_token_indexes,
                          packed_act_token_indexes=packed_act_token_indexes,
                          packed_act_condition_indexes=packed_proprio_token_indexes,
                          action_time_embedding=action_time_embedding,
                          action_repeat_layout=action_repeat_layout,
                          use_cache=False)
        return output.last_hidden_state

    @torch.no_grad()
    def forward_inference(self, packed_query_sequence, query_lens, packed_query_position_ids,
                          packed_query_indexes=None, past_key_values=None,
                          packed_key_value_indexes=None, key_values_lens=None,
                          update_past_key_values=True, is_causal=True, mode="und",
                          packed_act_token_indexes=None, packed_proprio_token_indexes=None,
                          action_time_embedding=None, attention_mask=None, **kwargs):
        if mode not in ("und", "act"):
            raise ValueError(f"Unsupported Qwen3.5 route: {mode}")
        if mode == "act" and update_past_key_values:
            raise ValueError("Action denoising cannot update the observation context cache")
        if len(query_lens) != 1:
            raise ValueError("UAM Qwen3.5 cached inference requires batch size one")
        cache = past_key_values or NaiveCache(self.config.num_hidden_layers)
        # Use an existing dictionary slot: legacy fork_gen_context copies these
        # dictionaries, preserving hybrid state without any inferencer edits.
        source = cache.value_cache[0]
        if source is None:
            source = self.model.create_cache()
        if not isinstance(source, Qwen35HybridCache):
            raise TypeError("Cache was created by a different model backend")
        if key_values_lens is not None and int(key_values_lens[0]) != source.seen_tokens:
            raise ValueError("UAM KV lengths disagree with the Qwen3.5 hybrid cache")
        # Both native and packed GDN kernels clone mutable inputs internally.
        # A shallow container fork therefore avoids a redundant state copy.
        work = fork_cache(source, clone_states=not getattr(self, "_inference_speed_enabled", False))
        n = packed_query_sequence.shape[0]
        indexes = torch.arange(n, device=packed_query_sequence.device)
        und_mask = torch.ones(n, dtype=torch.bool, device=indexes.device)
        for act in (packed_act_token_indexes, packed_proprio_token_indexes):
            if act is not None:
                und_mask[act] = False
        if attention_mask is not None:
            mask = attention_mask.to(device=indexes.device)
        elif is_causal:
            mask = indexes[:, None] + source.seen_tokens >= torch.arange(source.seen_tokens + n, device=indexes.device)
        else:
            mask = torch.ones(n, source.seen_tokens + n, dtype=torch.bool, device=indexes.device)
        positions = self.visual_context.build_mrope_position_ids(packed_query_position_ids)
        output = self.model(inputs_embeds=packed_query_sequence, sample_lens=[n],
                            position_ids=positions, attention_mask=[mask],
                            packed_und_token_indexes=indexes[und_mask],
                            packed_act_token_indexes=packed_act_token_indexes,
                            packed_act_condition_indexes=packed_proprio_token_indexes,
                            past_key_values=work, use_cache=True,
                            update_context_cache=update_past_key_values,
                            action_time_embedding=action_time_embedding)
        if update_past_key_values:
            cache.value_cache[0] = work
            cache.key_cache[0] = packed_query_sequence.new_empty((work.seen_tokens, 0))
        return BaseNavitOutputWithPast(packed_query_sequence=output.last_hidden_state, past_key_values=cache)
