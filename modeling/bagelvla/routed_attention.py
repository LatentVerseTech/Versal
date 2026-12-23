"""Local MoT projections with one shared scatter destination per tensor."""
import torch
from modeling.routed_hidden import split_partition, merge_partition


def projection_routes(packed, und, gen, act, proprio):
    indexes, names = [und, gen], ['', '_moe_gen']
    if act is not None:
        act_all = act if proprio is None else torch.cat((act, proprio))
        indexes.append(act_all)
        names.append('_moe_act')
    if sum(index.numel() for index in indexes) != packed.shape[0]:
        return None
    return indexes, names


def project_qkv_routed(module, hidden_values, indexes, names, out_dtype):
    queries, keys, values = [], [], []
    for name, hidden in zip(names, hidden_values):
        query = getattr(module, 'q_proj' + name)(hidden).to(out_dtype)
        key = getattr(module, 'k_proj' + name)(hidden).to(out_dtype)
        value = getattr(module, 'v_proj' + name)(hidden).to(out_dtype)
        query = getattr(module, 'q_norm' + name)(query.view(-1, module.num_heads, module.head_dim))
        key = getattr(module, 'k_norm' + name)(key.view(-1, module.num_key_value_heads, module.head_dim))
        value = value.view(-1, module.num_key_value_heads, module.head_dim)
        if name == '' and module.config.freeze_und:
            # Preserve explicit zero grads and optimizer step counters.
            query, key, value = (x.detach() + x * 0 for x in (query, key, value))
        queries.append(query.to(out_dtype))
        keys.append(key.to(out_dtype))
        values.append(value)
    return tuple(merge_partition(parts, indexes) for parts in (queries, keys, values))


def project_qkv(module, packed, routes):
    indexes, names = routes
    return project_qkv_routed(module, split_partition(packed, indexes), indexes, names, packed.dtype)


def project_output_routed(module, packed, indexes, names):
    return tuple(
        getattr(module, 'o_proj' + name)(hidden).to(packed.dtype)
        for name, hidden in zip(names, split_partition(packed, indexes))
    )


def project_output(module, packed, routes):
    indexes, names = routes
    values = project_output_routed(module, packed, indexes, names)
    return merge_partition(values, indexes)
