"""Pack the two CFG action branches without mixing their attention/state.

Only the read-only action decoder is batched. Both prefix encodings remain
checkpoint-native; unequal attention prefixes are padded with masked zeros.
"""

import copy
import torch
import torch.nn.functional as F


def pack_branches(conditional, unconditional, family):
    a, b = conditional, unconditional
    na, nb = int(a["packed_seqlens"][0]), int(b["packed_seqlens"][0])
    ka, kb = int(a["key_values_lens"][0]), int(b["key_values_lens"][0])
    device = a["packed_seqlens"].device
    refreshers = []

    def join(x, y, *, pad=False):
        if x is None and y is None:
            return None
        if x is None or y is None:
            raise ValueError("CFG branch cache structures differ")

        def merged():
            if pad:
                length = max(x.shape[-2], y.shape[-2])
                return torch.cat(
                    (
                        F.pad(x, (0, 0, 0, length - x.shape[-2])),
                        F.pad(y, (0, 0, 0, length - y.shape[-2])),
                    ),
                    dim=0,
                )
            return torch.cat((x, y), dim=0)

        target = merged()
        refreshers.append(lambda: target.copy_(merged()))
        return target

    d = {}
    for key in (
        "packed_text_ids",
        "packed_action_position_ids",
        "packed_position_ids",
        "packed_intrinsic_latent",
        "packed_wrist_extrinsic_latent",
        "packed_wrist_extrinsic_sides",
        "packed_wrist_intrinsic_latent",
        "packed_wrist_intrinsic_sides",
        "packed_proprio_latent",
    ):
        if a.get(key) is not None:
            d[key] = join(a[key], b[key])
    for key in (
        "packed_action_token_indexes",
        "packed_text_indexes",
        "packed_intrinsic_token_indexes",
        "packed_wrist_extrinsic_token_indexes",
        "packed_wrist_intrinsic_token_indexes",
        "packed_proprio_token_indexes",
    ):
        if a.get(key) is not None:
            d[key] = torch.cat((a[key], b[key] + na))
    d["packed_seqlens"] = torch.tensor([na, nb], dtype=torch.int32, device=device)
    d["key_values_lens"] = torch.tensor([ka, kb], dtype=torch.int32, device=device)
    d["packed_indexes"] = torch.cat(
        (a["packed_indexes"], b["packed_indexes"] + ka + na)
    )
    d["packed_key_value_indexes"] = torch.cat(
        (a["packed_key_value_indexes"], b["packed_key_value_indexes"] + ka + na)
    )
    ca, cb = a["past_key_values"], b["past_key_values"]
    cache = copy.copy(ca)
    if family == "uam_qwen35":
        from modeling.uam_qwen35.hybrid_cache import (
            Qwen35HybridCache,
            GatedDeltaNetState,
            AttentionKVState,
        )

        ca, cb = ca.value_cache[0], cb.value_cache[0]
        hybrid = Qwen35HybridCache(ca.layer_types)
        hybrid.seen_tokens = max(ca.seen_tokens, cb.seen_tokens)
        hybrid._allow_readonly_packed_batch = True
        for layer in ca.gdn_context_states:
            sa, sb = (
                ca.get_gdn_context_states(layer)["und"],
                cb.get_gdn_context_states(layer)["und"],
            )
            state = GatedDeltaNetState(
                join(sa.conv_state, sb.conv_state),
                join(sa.recurrent_state, sb.recurrent_state),
            )
            hybrid.set_gdn_context_states(layer, {"und": state, "act": state})
        for layer in ca.attention_states:
            sa, sb = ca.get_attention_state(layer), cb.get_attention_state(layer)
            hybrid.set_attention_state(
                layer,
                AttentionKVState(
                    join(sa.key, sb.key, pad=True), join(sa.value, sb.value, pad=True)
                ),
            )
        cache.value_cache = {0: hybrid}
        d["_attention_masks"] = []
        for length, prefix in ((na, ca.seen_tokens), (nb, cb.seen_tokens)):
            mask = torch.ones(
                length, hybrid.seen_tokens + length, dtype=torch.bool, device=device
            )
            mask[:, prefix : hybrid.seen_tokens] = False
            d["_attention_masks"].append(mask)
    else:
        cache.key_cache = {
            i: join(ca.key_cache[i], cb.key_cache[i]) for i in ca.key_cache
        }
        cache.value_cache = {
            i: join(ca.value_cache[i], cb.value_cache[i]) for i in ca.value_cache
        }
    d["past_key_values"] = cache

    def refresh():
        # These tensor copies are captured once per complete Euler sampler,
        # never once per denoising step. New observations reach both branches.
        for update in refreshers:
            update()

    return d, refresh
