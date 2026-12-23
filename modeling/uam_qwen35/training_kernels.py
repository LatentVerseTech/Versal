"""Training-only execution shortcuts; preserve samples, routes, masks and loss."""
import torch


@torch.compile(fullgraph=True, dynamic=True)
def compiled_rms_norm(x, weight, eps):
    values = x.float()
    output = values * torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + eps)
    return (output * (1.0 + weight.float())).type_as(x)


@torch.compile(fullgraph=True, dynamic=True)
def compiled_gated_norm(x, gate, weight, eps):
    values = x.float()
    output = values * torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + eps)
    output = weight * output.to(x.dtype)
    return (output * torch.nn.functional.silu(gate.float())).to(x.dtype)


class BatchedTrainingMask:
    """Per-forward metadata shared by all decoder layers; masks remain exact."""
    def __init__(self, masks):
        from torch.nn import functional as F
        self.masks = masks
        lengths = [m.shape[0] for m in masks]
        width = max(lengths)
        device = masks[0].device
        self.batch_size, self.width = len(lengths), width
        # Unique integer indices avoid per-layer CUDA nonzero synchronization
        # and the duplicate-index atomic gradient accumulation of padded gathers.
        self.unpad_indexes = torch.tensor(
            [i * width + j for i, length in enumerate(lengths) for j in range(length)],
            dtype=torch.long, device=device)
        self.padded = torch.stack([F.pad(m,(0,width-l,0,width-l),
            value=False if m.dtype == torch.bool else -float('inf')) for m,l in zip(masks,lengths)])[:, None]

    @classmethod
    def from_layout(cls, lengths, splits, modes, device):
        """Same causal/full/noise masks, with batch-wide elementwise operations.

        Only O(tokens) integer metadata is uploaded. No document-wise GPU fills
        or padded CPU float-mask copies; no change to attention or sample order.
        """
        from data.data_utils import validate_flex_attention_layout
        lengths, splits, modes = validate_flex_attention_layout(lengths, splits, modes)
        if not lengths or 'padding' in modes:
            raise ValueError('Batched layout requires physical, non-padding documents')
        width = max(lengths)
        ends, starts, noise = [], [], []
        cursor = 0
        for length in lengths:
            row_end, row_start, row_noise = [], [], []
            offset = 0
            while offset < length:
                size, mode = splits[cursor], modes[cursor]
                end = offset + size
                row_end.extend(range(offset + 1, end + 1) if mode == 'causal' else [end] * size)
                row_start.extend([offset] * size)
                row_noise.extend([int(mode == 'noise')] * size)
                offset, cursor = end, cursor + 1
            ends.append(row_end + [0] * (width - length))
            starts.append(row_start + [0] * (width - length))
            noise.append(row_noise + [0] * (width - length))
        query_end, query_start, key_noise = torch.tensor(
            [ends, starts, noise], dtype=torch.int32, device=device).unbind(0)
        key = torch.arange(width, device=device)[None, None, :]
        allowed = (key < query_end[:, :, None]) & (
            (key_noise[:, None, :] == 0) | (key >= query_start[:, :, None]))
        result = cls.__new__(cls)
        result.batch_size, result.width = len(lengths), width
        result.padded = torch.zeros(allowed.shape, dtype=torch.float32, device=device).masked_fill_(
            ~allowed, -float('inf'))[:, None]
        result.unpad_indexes = torch.tensor(
            [i * width + j for i, length in enumerate(lengths) for j in range(length)],
            dtype=torch.long, device=device)
        result.masks = [result.padded[i, 0, :length, :length] for i, length in enumerate(lengths)]
        result.layout_spec = (lengths, splits, modes)
        return result

    def __getitem__(self, index):
        return self.masks[index]

    def __len__(self):
        return len(self.masks)

    def with_repeated_masks(self, masks):
        # Preserve one batched attention call per layer when the expanded
        # padding is bounded; use per-document attention for very uneven packs.
        if len(masks) * max(mask.shape[0] for mask in masks)**2 <= 64_000_000:
            return type(self)(masks)
        return masks


def batched_attention(module, q, k, v, mask):
    import os
    plan = getattr(mask, 'repeat_attention_plan', None)
    if (plan is not None and module.attention_dropout == 0
            and os.environ.get('UAM_REPEAT_FLASH_ATTENTION', '0') == '1'):
        from modeling.repeat_attention import repeat_segment_attention
        return repeat_segment_attention(q, k, v, plan, scale=module.scaling)
    from torch.nn import functional as F
    from flash_attn.bert_padding import index_first_axis, index_put_first_axis
    def gather(x):
        padded = index_put_first_axis(x, mask.unpad_indexes, mask.batch_size * mask.width)
        return padded.reshape(mask.batch_size, mask.width, *x.shape[1:]).permute(0,2,1,3)
    q,k,v = gather(q),gather(k),gather(v)
    # In torch 2.11, GQA + an explicit mask falls back to math SDPA.
    # Explicit KV expansion enables memory-efficient SDPA with the same mask.
    groups = q.shape[1] // k.shape[1]
    if groups > 1:
        k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
    output = F.scaled_dot_product_attention(q,k,v,attn_mask=mask.padded,
        dropout_p=module.attention_dropout, is_causal=False, scale=module.scaling)
    flattened = output.permute(0,2,1,3).reshape(
        mask.batch_size * mask.width, output.shape[1], output.shape[-1])
    return index_first_axis(flattened, mask.unpad_indexes)


def varlen_gdn_forward(module, packed_sequence, route_plan):
    """Native causal-conv1d + FLA varlen kernels, with explicit document resets.

    Output-position routing is preserved: both expert convolutions see the same
    already-routed input history, then each token selects its expert result.
    This is not separate UND/ACT recurrences and never detaches the UND prefix.
    """
    from causal_conv1d import causal_conv1d_fn
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    ids = route_plan.route_ids
    projection = module._project_routes(packed_sequence, ids, route_plan.route_indexes)
    if getattr(module, 'train_unique_routes', False):
        cu_cpu, cu, seq_ids = route_plan.training_varlen_metadata
    else:
        lengths = [b-a for a,b in zip(route_plan.sample_offsets, route_plan.sample_offsets[1:])]
        cu_cpu = torch.tensor(route_plan.sample_offsets, dtype=torch.int64, device='cpu')
        cu = cu_cpu.to(packed_sequence.device)
        seq_ids = torch.repeat_interleave(torch.arange(len(lengths), device=ids.device, dtype=torch.int32),
            torch.tensor(lengths, device=ids.device), output_size=packed_sequence.shape[0])[None, :]
    values = projection.mixed_qkv.T.unsqueeze(0)
    convolutions = {route: causal_conv1d_fn(values,
        module.experts[mode].conv1d.weight.squeeze(1), seq_idx=seq_ids, activation='silu')
        for route, mode in ((0, 'und'), (2, 'act')) if route in route_plan.active_routes}
    if len(convolutions) == 1:
        mixed = next(iter(convolutions.values()))
    else:
        mixed = torch.where((ids == 2)[None, None, :], convolutions[2], convolutions[0])
    mixed = mixed.transpose(1, 2)
    expert = module.experts['und']
    q, k, v = torch.split(mixed, [expert.key_dim, expert.key_dim, expert.value_dim], dim=-1)
    n = packed_sequence.shape[0]
    q = q.reshape(1,n,expert.num_k_heads,expert.head_k_dim)
    k = k.reshape_as(q)
    v = v.reshape(1,n,expert.num_v_heads,expert.head_v_dim)
    repeats = expert.num_v_heads // expert.num_k_heads
    if repeats > 1:
        q, k = q.repeat_interleave(repeats,dim=2), k.repeat_interleave(repeats,dim=2)
    output, _ = chunk_gated_delta_rule(q, k, v, g=projection.decay[None], beta=projection.beta[None],
        initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu, cu_seqlens_cpu=cu_cpu, chunk_size=expert.chunk_size)
    module.last_kernel_stats.update(routed_conv_calls=len(convolutions), fla_chunk_calls=1)
    for route, mode in ((0, 'und'), (2, 'act')):
        if route in route_plan.active_routes:
            module.experts[mode].last_kernel_backend.update(conv='causal_conv1d_varlen', delta_rule='fla_chunk_varlen')
    return module._finish_routes(output[0], projection, ids, route_plan.route_indexes)
