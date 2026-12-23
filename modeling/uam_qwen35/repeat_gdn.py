"""Two varlen GDN scans for isolated action branches with a shared prefix.

Adapted from the camera-relative branch_compact execution. Projection/MLP
work remains shared; only the short convolution history is copied per branch.
"""
import os
import torch
from .route_ops import route_select


class _ExpandHistory(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, indexes, layout, history):
        ctx.layout, ctx.history = layout, history
        return values.index_select(0, indexes)

    @staticmethod
    def backward(ctx, grad):
        pieces = []
        offset = 0
        for _, prefix, suffix, repeats in ctx.layout:
            prefix_grad = grad[offset:offset+prefix].clone()
            offset += prefix
            if not suffix:
                pieces.append(prefix_grad)
                continue
            context = min(prefix, ctx.history)
            size = repeats*(context+suffix)
            branches = grad[offset:offset+size].reshape(repeats, context+suffix, *grad.shape[1:])
            if context:
                prefix_grad[-context:] += branches[:, :context].sum(0)
            pieces.extend((prefix_grad, branches[:, context:].reshape(repeats*suffix, *grad.shape[1:])))
            offset += size
        return torch.cat(pieces), None, None, None


class _VectorizedExpandHistory(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, gather, keep, rows, branches, valid):
        ctx.save_for_backward(keep, rows, branches, valid)
        return values.index_select(0, gather)

    @staticmethod
    def backward(ctx, grad):
        keep, rows, branches, valid = ctx.saved_tensors
        result = grad.index_select(0, keep)
        if rows.numel():
            extra = grad.index_select(0, branches.flatten()).reshape(*branches.shape, *grad.shape[1:])
            mask = valid.reshape(*valid.shape, *([1] * (grad.ndim-1)))
            extra = torch.where(mask, extra, 0).sum(1)
            result.index_add_(0, rows, extra)
        return result, None, None, None, None, None


def _history_reduction_metadata(layout, history, device):
    rows, branches = [], []
    offset = 0
    max_repeats = max(repeats for _, _, suffix, repeats in layout if suffix)
    for start, prefix, suffix, repeats in layout:
        offset += prefix
        context = min(prefix, history)
        if not suffix:
            continue
        for i in range(context):
            rows.append(start+prefix-context+i)
            branches.append([offset+r*(context+suffix)+i for r in range(repeats)]
                            + [-1]*(max_repeats-repeats))
        offset += repeats*(context+suffix)
    index = torch.tensor(branches, dtype=torch.long, device=device).reshape(len(rows), max_repeats)
    return torch.tensor(rows, dtype=torch.long, device=device), index.clamp_min(0), index >= 0


def _metadata(layout, history, device):
    gather, keep, ids = [], [], []
    prefixes, suffixes, prefix_lengths, suffix_lengths, order = [], [], [], [], []
    offset = seq = 0
    for start, prefix, suffix, repeats in layout:
        gather.extend(range(start, start+prefix))
        keep.extend(range(offset, offset+prefix))
        ids.extend([seq]*prefix)
        offset += prefix
        seq += 1
        context = min(prefix, history)
        for repeat in range(repeats if suffix else 0):
            gather.extend(range(start+prefix-context, start+prefix))
            a = start+prefix+repeat*suffix
            gather.extend(range(a, a+suffix))
            keep.extend(range(offset+context, offset+context+suffix))
            ids.extend([seq]*(context+suffix))
            offset += context+suffix
            seq += 1
        prefixes.extend(range(start, start+prefix))
        suffixes.extend(range(start+prefix, start+prefix+repeats*suffix))
        prefix_lengths.append(prefix)
        suffix_lengths.extend([suffix]*repeats if suffix else [])
    p = s = 0
    total = sum(prefix_lengths)
    for _, prefix, suffix, repeats in layout:
        order.extend(range(p, p+prefix))
        order.extend(range(total+s, total+s+suffix*repeats))
        p += prefix
        s += suffix*repeats
    def scan(indexes, lengths):
        cu_cpu = torch.tensor([0]+lengths, dtype=torch.int32, device='cpu').cumsum(0, dtype=torch.int32)
        return torch.tensor(indexes, device=device, dtype=torch.long), cu_cpu, cu_cpu.to(device)
    return (torch.tensor(gather, device=device, dtype=torch.long),
            torch.tensor(keep, device=device, dtype=torch.long),
            torch.tensor(ids, device=device, dtype=torch.int32)[None],
            scan(prefixes, prefix_lengths), scan(suffixes, suffix_lengths),
            torch.tensor(order, device=device, dtype=torch.long))


def compact_repeat_gdn(module, packed, plan):
    from causal_conv1d import causal_conv1d_fn
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    anchor = packed[0] if isinstance(packed, tuple) else packed
    expert = module.experts['und']
    history = expert.conv1d.weight.shape[-1]-1
    if history not in plan.repeat_kernel_metadata:
        plan.repeat_kernel_metadata[history] = _metadata(plan.repeat_layout, history, anchor.device)
    gather, keep, seq_ids, prefix_meta, suffix_meta, order = plan.repeat_kernel_metadata[history]
    projection = module._project_routes(packed, plan.route_ids, plan.route_indexes)
    if os.environ.get('UAM_QWEN35_VECTOR_HISTORY', '1') == '1':
        key = ('history_reduce', history)
        if key not in plan.repeat_kernel_metadata:
            plan.repeat_kernel_metadata[key] = _history_reduction_metadata(plan.repeat_layout, history, anchor.device)
        expanded = _VectorizedExpandHistory.apply(projection.mixed_qkv, gather, keep, *plan.repeat_kernel_metadata[key])
    else:
        expanded = _ExpandHistory.apply(projection.mixed_qkv, gather, plan.repeat_layout, history)
    route_key = ('conv_route_ids', history)
    if route_key not in plan.repeat_kernel_metadata:
        plan.repeat_kernel_metadata[route_key] = plan.route_ids.index_select(0, gather)
    route_ids = plan.repeat_kernel_metadata[route_key]
    convolutions = {}
    for route in plan.active_routes:
        current = module.experts[('und', 'gen', 'act')[route]]
        convolutions[route] = causal_conv1d_fn(expanded.T[None], current.conv1d.weight.squeeze(1),
                                             seq_idx=seq_ids, activation='silu')
    mixed = (next(iter(convolutions.values())) if len(convolutions)==1 else
             torch.where((route_ids==2)[None, None], convolutions[2], convolutions[0]))
    mixed = route_select(mixed[0].T, keep, True)
    q, k, v = torch.split(mixed, [expert.key_dim, expert.key_dim, expert.value_dim], dim=-1)
    q = q.reshape(-1, expert.num_k_heads, expert.head_k_dim)
    k = k.reshape_as(q)
    v = v.reshape(-1, expert.num_v_heads, expert.head_v_dim)
    groups = expert.num_v_heads//expert.num_k_heads
    if groups>1 and os.environ.get('UAM_QWEN35_GVA', '0') != '1':
        q, k = q.repeat_interleave(groups, 1), k.repeat_interleave(groups, 1)
    partitions = None
    if os.environ.get('UAM_QWEN35_SCAN_PARTITION', '1') == '1':
        from .routed_hidden import split_partition
        parts = [split_partition(x, (prefix_meta[0], suffix_meta[0]))
                 for x in (q, k, v, projection.decay, projection.beta)]
        partitions = tuple(tuple(pair[i][None] for pair in parts) for i in range(2))
    def scan(metadata, number, initial=None, final=False):
        indexes, cu_cpu, cu = metadata
        selected = (list(partitions[number]) if partitions is not None else
                    [route_select(x, indexes, True)[None] for x in (q, k, v, projection.decay, projection.beta)])
        fixed_norm = (os.environ.get('UAM_QWEN35_REPEAT_QK_NORM', '1') == '1'
                      and selected[0].shape[-1] <= 512)
        if fixed_norm:
            from .stable_l2norm import stable_l2norm
            selected[0], selected[1] = stable_l2norm(selected[0]), stable_l2norm(selected[1])
        return chunk_gated_delta_rule(*selected[:3], g=selected[3], beta=selected[4],
            initial_state=initial, output_final_state=final, use_qk_l2norm_in_kernel=not fixed_norm,
            cu_seqlens=cu, cu_seqlens_cpu=cu_cpu, chunk_size=expert.chunk_size)
    prefix_out, states = scan(prefix_meta, 0, final=True)
    active = [(i, repeats) for i, (_, _, suffix, repeats) in enumerate(plan.repeat_layout) if suffix]
    counts = {repeats for _, repeats in active}
    if len(counts)==1:
        repeats = next(iter(counts))
        parent_key = ('parents', history)
        if parent_key not in plan.repeat_kernel_metadata:
            plan.repeat_kernel_metadata[parent_key] = torch.tensor([i for i, _ in active], device=states.device)
        parents = route_select(states, plan.repeat_kernel_metadata[parent_key], True)
        initial = parents[:, None].expand(-1, repeats, *states.shape[1:]).reshape(-1, *states.shape[1:])
    else:
        initial = torch.cat([states[i:i+1].expand(repeats, *states.shape[1:])
                             for i, repeats in active], 0)
    suffix_out, _ = scan(suffix_meta, 1, initial=initial)
    if partitions is not None:
        from .routed_hidden import merge_partition
        core = merge_partition((prefix_out[0], suffix_out[0]), (prefix_meta[0], suffix_meta[0]))
    else:
        core = route_select(torch.cat((prefix_out[0], suffix_out[0])), order, True)
    module.last_kernel_stats.update(routed_conv_calls=len(convolutions), fla_chunk_calls=2)
    for route in plan.active_routes:
        module.experts[('und', 'gen', 'act')[route]].last_kernel_backend.update(
            conv='causal_conv1d_varlen_repeat', delta_rule='fla_chunk_varlen_repeat')
    return module._finish_routes(core, projection, plan.route_ids, plan.route_indexes)
