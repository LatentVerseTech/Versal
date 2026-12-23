"""BAGEL MoT training with local expert residuals and shared scatters."""
import os
import torch
from modeling.action_expert import (
    ActionTimeCondition,
    CompactActionModulation,
    action_modulation,
    active_action_time,
    condition_action,
    gate_action,
)
from modeling.routed_hidden import split_routes, merge_routes


def _build_local_action_time(act_indexes, act_all_len, time):
    """Prepare local action indices and optional dense rowmap for BAGEL AdaLN."""
    if act_indexes is None:
        return None, time
    local_actions = torch.arange(act_indexes.numel(), device=act_indexes.device)
    if (time is not None and isinstance(time, ActionTimeCondition)
            and time.inverse is not None and time.rowmap is None
            and act_indexes.is_cuda and os.environ.get("UAM_BAGEL_DENSE_ADALN", "0") == "1"):
        rowmap = act_indexes.new_full((act_all_len,), -1)
        rowmap.index_copy_(0, time.rows, time.inverse)
        time = time._replace(rowmap=rowmap)
    return local_actions, time


def forward_routed_action_layer(layer, packed, sample_lens, attention_mask,
                                position_embeddings, und_indexes, gen_indexes,
                                act_indexes, proprio_indexes, time,
                                prebuilt_routes=None, local_actions=None):
    is_tuple = isinstance(packed, tuple)
    if prebuilt_routes is not None:
        routes, names = prebuilt_routes
    else:
        routes = [und_indexes, gen_indexes]
        names = ['', '_moe_gen']
        if act_indexes is not None:
            routes.append(act_indexes if proprio_indexes is None else torch.cat((act_indexes, proprio_indexes)))
            names.append('_moe_act')
    if is_tuple:
        values = packed
        width = values[0].shape[-1]
    else:
        # The caller's UND/GEN/ACT partition includes physical padding tokens.
        # Retain the general packed path if a nonstandard caller leaves holes.
        if sum(indexes.numel() for indexes in routes) != packed.shape[0]:
            return None
        width = packed.shape[-1]
        values = split_routes(packed, routes, [width] * len(routes))

    if local_actions is None and act_indexes is not None:
        local_actions, time = _build_local_action_time(act_indexes, routes[-1].numel(), time)

    attn_modulation = action_modulation(layer, 'action_attn_adaln', time)
    mlp_modulation = action_modulation(layer, 'action_mlp_adaln', time)
    attn_adaln = getattr(layer, 'action_attn_adaln', None)
    mlp_adaln = getattr(layer, 'action_mlp_adaln', None)
    use_dense_attn = (attn_adaln is not None and isinstance(attn_modulation, CompactActionModulation)
                      and attn_modulation.rowmap is not None)
    use_dense_mlp = (mlp_adaln is not None and isinstance(mlp_modulation, CompactActionModulation)
                     and mlp_modulation.rowmap is not None)

    normalized = []
    for name, value in zip(names, values):
        ln = getattr(layer, 'input_layernorm' + name)
        if name == '_moe_act' and use_dense_attn:
            act_idx, act_t = active_action_time(local_actions, time)
            norm = attn_adaln.normalize(value, ln, act_idx, act_t, attn_modulation, plus_one_weight=False)
        else:
            norm = ln(value)
            if name == '_moe_act':
                norm = condition_action(layer, 'action_attn_adaln', norm, value, local_actions, time, attn_modulation)
        normalized.append(norm)

    if (os.environ.get('UAM_BAGEL_ROUTED_PROJECTIONS', '1') == '1'
            and getattr(layer.self_attn, '_supports_routed_tuple', False)):
        updates = layer.self_attn(
            packed_sequence=tuple(normalized),
            sample_lens=sample_lens, attention_mask=attention_mask,
            packed_position_embeddings=position_embeddings,
            packed_und_token_indexes=und_indexes, packed_gen_token_indexes=gen_indexes,
            packed_act_token_indexes=act_indexes, packed_proprio_token_indexes=proprio_indexes,
            routed_indexes=routes, routed_names=names)
    else:
        mixed = layer.self_attn(
            packed_sequence=merge_routes(normalized, routes, width),
            sample_lens=sample_lens, attention_mask=attention_mask,
            packed_position_embeddings=position_embeddings,
            packed_und_token_indexes=und_indexes, packed_gen_token_indexes=gen_indexes,
            packed_act_token_indexes=act_indexes, packed_proprio_token_indexes=proprio_indexes)
        updates = split_routes(mixed, routes, [width] * len(routes))

    results = []
    for name, residual, update in zip(names, values, updates):
        if name == '' and layer.freeze_und:
            # Match the packed index-replacement path: keep explicit zero
            # parameter gradients so optimizer step counters do not change.
            update = update.detach() + update * 0
        if name == '_moe_act' and use_dense_attn:
            act_idx, act_t = active_action_time(local_actions, time)
            hidden = attn_adaln.gated_residual(residual, update, act_idx, act_t, attn_modulation)
        else:
            if name == '_moe_act':
                update = gate_action(layer, 'action_attn_adaln', update, local_actions, time, attn_modulation)
            hidden = residual + update

        post_ln = getattr(layer, 'post_attention_layernorm' + name)
        if name == '_moe_act' and use_dense_mlp:
            act_idx, act_t = active_action_time(local_actions, time)
            norm = mlp_adaln.normalize(hidden, post_ln, act_idx, act_t, mlp_modulation, plus_one_weight=False)
        else:
            norm = post_ln(hidden)
            if name == '_moe_act':
                norm = condition_action(layer, 'action_mlp_adaln', norm, hidden, local_actions, time, mlp_modulation)

        update = getattr(layer, 'mlp' + name)(norm)
        if name == '' and layer.freeze_und:
            # Match the packed index-replacement path: keep explicit zero
            # parameter gradients so optimizer step counters do not change.
            update = update.detach() + update * 0
        if name == '_moe_act' and use_dense_mlp:
            act_idx, act_t = active_action_time(local_actions, time)
            results.append(mlp_adaln.gated_residual(hidden, update, act_idx, act_t, mlp_modulation))
        else:
            if name == '_moe_act':
                update = gate_action(layer, 'action_mlp_adaln', update, local_actions, time, mlp_modulation)
            results.append(hidden + update)

    return tuple(results) if is_tuple else merge_routes(results, routes, width)
