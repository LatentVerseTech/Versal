"""Differentiable action branches inside a model forward; pack interfaces stay unchanged."""
from dataclasses import dataclass
import torch
from modeling.action_repeat_sampling import apply_action_repeat_sampling


@dataclass
class ActionRepeatLayout:
    mapping: torch.Tensor
    first: torch.Tensor
    branch: torch.Tensor
    sample_lens: list
    spans: tuple
    masks: object
    repeats: int

    def indexes(self, old):
        if old is None:
            return None, None
        lookup = self.mapping.new_full((self.first.numel(),), -1)
        lookup[old] = torch.arange(old.numel(), device=old.device)
        rows = lookup[self.mapping]
        selected = rows >= 0
        return selected.nonzero().flatten(), rows[selected]

    @classmethod
    def build(cls, length, sample_lens, actions, masks, split_lens, attn_modes, repeats):
        from data.data_utils import create_sparse_mask
        from torch.nn.attention.flex_attention import create_block_mask
        if isinstance(repeats, bool) or int(repeats) != repeats or repeats < 1:
            raise ValueError("action_noise_repeats must be a positive integer")
        device = actions.device
        sparse = masks is None
        cpu_mask = create_sparse_mask(sample_lens, split_lens, attn_modes, 'cpu') if sparse else None
        mapping, branches, lengths, spans, dense = [], [], [], [], []
        old_actions = actions.detach().cpu()
        offset = cursor = 0
        for sample_index, declared in enumerate(sample_lens):
            size = min(int(declared), length-offset)
            if size <= 0:
                break  # Flex's synthetic pack padding is not an observation.
            mask = None if sparse else masks[sample_index].detach().cpu()
            local_actions = old_actions[(old_actions >= offset) & (old_actions < offset+size)]
            cut = int(local_actions.min())-offset if local_actions.numel() else size
            # Include state/intrinsics/delimiters whenever their queries see a
            # noisy action. The retained prefix must be causally closed.
            while 0 < cut < size:
                if sparse:
                    q, k = torch.arange(offset, offset+cut), torch.arange(offset+cut, offset+size)
                    zero = q.new_zeros(())
                    cross = cpu_mask(zero, zero, q[:, None], k[None, :])
                else:
                    cross = mask[:cut, cut:]
                    cross = cross if cross.dtype == torch.bool else torch.isfinite(cross)
                open_rows = cross.any(1).nonzero().flatten()
                if not open_rows.numel():
                    break
                cut = int(open_rows[0])
            count = repeats if local_actions.numel() else 1
            suffix = size-cut
            local_map = list(range(cut)) + list(range(cut, size))*count
            local_branch = [-1]*cut + [r for r in range(count) for _ in range(suffix)]
            spans.append((cursor, cut, suffix, count))
            mapping.extend(offset+i for i in local_map)
            branches.extend(local_branch)
            lengths.append(len(local_map))
            if not sparse:
                take = torch.tensor(local_map)
                branch = torch.tensor(local_branch)
                same = (branch[None, :] < 0) | (branch[:, None] == branch[None, :])
                expanded = mask[take[:, None], take[None, :]]
                expanded = expanded.masked_fill(~same, False if mask.dtype == torch.bool else -float('inf'))
                dense.append(expanded.to(device))
            offset += size
            cursor += len(local_map)
        mapping = torch.tensor(mapping, device=device, dtype=torch.long)
        branch = torch.tensor(branches, device=device, dtype=torch.long)
        first = mapping.new_full((length,), mapping.numel())
        first.scatter_reduce_(0, mapping, torch.arange(mapping.numel(), device=device), reduce='amin')
        if sparse:
            original_mask = create_sparse_mask(sample_lens, split_lens, attn_modes, device)
            n = mapping.numel()
            def mask_mod(b, h, q, k):
                # Flex evaluates the padded edge blocks as well.
                q_safe, k_safe = q.clamp(max=n-1), k.clamp(max=n-1)
                isolated = (branch[k_safe] < 0) | (branch[q_safe] == branch[k_safe])
                return (q < n) & (k < n) & isolated & original_mask(b, h, mapping[q_safe], mapping[k_safe])
            dense = create_block_mask(mask_mod, B=1, H=None, Q_LEN=n, KV_LEN=n,
                                      device=device, BLOCK_SIZE=128, _compile=device.type == 'cuda')
        elif hasattr(masks, 'with_repeated_masks'):
            dense = masks.with_repeated_masks(dense)
        if hasattr(dense, '__dict__') and (sparse or hasattr(masks, 'layout_spec')):
            from modeling.repeat_attention import build_repeat_attention_plan
            original_lengths, original_splits, original_modes = ((sample_lens, split_lens, attn_modes) if sparse else masks.layout_spec)
            dense.repeat_attention_plan = build_repeat_attention_plan(spans, original_lengths, original_splits, original_modes, device)
        return cls(mapping, first, branch, lengths, tuple(spans), dense, int(repeats))


def repeat_action_inputs(layout, indexes, positions, times, noise, sampler, sampling="iid"):
    """One time per chunk/branch; iid preserves the reader's first branch draw."""
    expanded, rows = layout.indexes(indexes)
    branch = layout.branch[expanded]
    starts = (positions == 0).long().cumsum(0)-1
    if (starts < 0).any():
        raise ValueError("Action chunks must start at position zero")
    draws = sampler.sample_fm_time(int(starts[-1])+1, noise=True).to(times.device)
    sampled = times[rows].float().clone()
    noisy = sampler.process_timestep(times) > 0
    # Sampling stays in the sampler's native coordinate (including logit-normal).
    for repeat in range(1, layout.repeats):
        if repeat > 1:
            draws = sampler.sample_fm_time(int(starts[-1])+1, noise=True).to(times.device)
        use = (branch == repeat) & noisy[rows]
        sampled[use] = draws[starts[rows[use]]]
    new_noise = torch.randn((rows.numel(), noise.shape[-1]), device=noise.device, dtype=noise.dtype)
    new_noise[branch <= 0] = noise[rows[branch <= 0]]
    sampled, new_noise = apply_action_repeat_sampling(
        layout, branch, starts, rows, times, sampled, new_noise, sampler, sampling)
    return expanded, rows, sampled, new_noise


def average_repeated_loss(values, rows, original_rows, repeats):
    output = values.new_zeros((original_rows, *values.shape[1:]))
    return output.index_add(0, rows, values) / repeats
