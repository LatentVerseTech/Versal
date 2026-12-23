"""Exact causal/full/noise attention as batched variable-length segments.

Queries are evaluated once. Each segment gathers its visible keys, including
shared prefix keys; gather backward sums every branch's prefix gradients.
"""
from dataclasses import dataclass
import torch
from torch.nn import functional as F


@dataclass
class AttentionSegments:
    queries: torch.Tensor
    keys: torch.Tensor
    cu_queries: torch.Tensor
    cu_keys: torch.Tensor
    query_lengths: tuple
    key_lengths: tuple
    causal: bool


def build_repeat_attention_plan(spans, document_lens, split_lens, modes, device):
    splits, offset = [], 0
    for size, mode in zip(split_lens, modes):
        splits.append((offset, offset + int(size), mode))
        offset += int(size)
    groups = {False: [], True: []}
    offset = 0
    for (start, cut, suffix, repeats), declared in zip(spans, document_lens):
        size = cut + suffix
        local = [(max(a-offset, 0), min(b-offset, size), mode, i)
                 for i, (a, b, mode) in enumerate(splits)
                 if a < offset+size and b > offset]

        def mapped(a, b, branch):
            return ([start+j for j in range(a, min(b, cut))]
                    + [start+cut+branch*suffix+j-cut for j in range(max(a, cut), b)])

        for a, b, mode, split_id in local:
            if mode == 'padding':
                continue
            if mode not in ('causal', 'full', 'noise'):
                raise ValueError(f'Unsupported attention mode: {mode}')
            pieces = [(a, min(b, cut), 0)] if a < cut else []
            if b > cut:
                pieces += [(max(a, cut), b, r) for r in range(repeats)]
            for qa, qb, branch in pieces:
                keys = []
                for ka, kb, key_mode, key_id in local:
                    if ka >= qb:
                        break
                    if key_mode != 'padding' and (key_mode != 'noise' or key_id == split_id):
                        keys.extend(mapped(ka, min(kb, qb), branch))
                queries = mapped(qa, qb, branch)
                groups[mode == 'causal'].append((queries, keys))
        offset += int(declared)

    result = []
    for causal, sequences in groups.items():
        if not sequences:
            continue
        qlens, klens = zip(*[(len(q), len(k)) for q, k in sequences])
        cuq, cuk = [0], [0]
        for nq, nk in zip(qlens, klens):
            cuq.append(cuq[-1]+nq)
            cuk.append(cuk[-1]+nk)
        result.append(AttentionSegments(
            torch.tensor([i for q, _ in sequences for i in q], dtype=torch.long, device=device),
            torch.tensor([i for _, k in sequences for i in k], dtype=torch.long, device=device),
            torch.tensor(cuq, dtype=torch.int32, device=device),
            torch.tensor(cuk, dtype=torch.int32, device=device),
            tuple(qlens), tuple(klens), causal))
    return tuple(result)


def repeat_segment_attention(q, k, v, plan, scale=None):
    """Input/output are [tokens, heads, head_dim], with native GQA keys."""
    outputs, indexes = [], []
    for group in plan:
        query = q.index_select(0, group.queries)
        key, value = k.index_select(0, group.keys), v.index_select(0, group.keys)
        if q.is_cuda:
            from flash_attn import flash_attn_varlen_func
            out = flash_attn_varlen_func(query, key, value,
                group.cu_queries, group.cu_keys,
                max(group.query_lengths), max(group.key_lengths),
                dropout_p=0.0, softmax_scale=scale, causal=group.causal)
        else:
            pieces, qa, ka = [], 0, 0
            for nq, nk in zip(group.query_lengths, group.key_lengths):
                mask = None
                if group.causal:
                    mask = torch.arange(nk)[None, :] <= torch.arange(nq)[:, None]+nk-nq
                out = F.scaled_dot_product_attention(
                    query[qa:qa+nq].transpose(0, 1)[None],
                    key[ka:ka+nk].transpose(0, 1)[None],
                    value[ka:ka+nk].transpose(0, 1)[None],
                    attn_mask=mask, enable_gqa=True, scale=scale)
                pieces.append(out[0].transpose(0, 1))
                qa, ka = qa+nq, ka+nk
            out = torch.cat(pieces)
        outputs.append(out)
        indexes.append(group.queries)
    if not outputs:
        return q*0 + (k.sum()+v.sum())*0
    indexes, values = torch.cat(indexes), torch.cat(outputs)
    if q.is_cuda:
        from flash_attn.bert_padding import index_put_first_axis
        return index_put_first_axis(values, indexes, q.shape[0])
    return torch.zeros_like(q).index_copy(0, indexes, values)
