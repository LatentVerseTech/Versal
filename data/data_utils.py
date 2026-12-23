# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0


import math
import random
from itertools import accumulate
from PIL import Image

import torch
from torch.nn.attention.flex_attention import or_masks, and_masks


ATTENTION_MODES = frozenset({"causal", "full", "noise"})
FLEX_ATTENTION_MODES = ATTENTION_MODES | {"padding"}


def validate_flex_attention_layout(document_lens, split_lens, attn_modes):
    """Validate the packed layout before constructing a FlexAttention mask."""
    document_lens = [int(length) for length in document_lens]
    split_lens = [int(length) for length in split_lens]
    attn_modes = list(attn_modes)

    if len(split_lens) != len(attn_modes):
        raise ValueError(
            f"split_lens and attn_modes must have equal length, got "
            f"{len(split_lens)} and {len(attn_modes)}"
        )
    if any(length <= 0 for length in document_lens):
        raise ValueError(f"document lengths must be positive, got {document_lens}")
    if any(length <= 0 for length in split_lens):
        raise ValueError(f"split lengths must be positive, got {split_lens}")
    invalid_modes = sorted(set(attn_modes) - FLEX_ATTENTION_MODES)
    if invalid_modes:
        raise ValueError(
            f"unsupported attention modes {invalid_modes}; "
            f"expected one of {sorted(FLEX_ATTENTION_MODES)}"
        )
    if sum(document_lens) != sum(split_lens):
        raise ValueError(
            f"document and split lengths cover different token counts: "
            f"{sum(document_lens)} != {sum(split_lens)}"
        )

    # Every document must end at a split boundary. Otherwise a flattened split
    # would silently span two packed samples and differ from the dense masks.
    document_boundaries = set(accumulate(document_lens))
    split_boundaries = set(accumulate(split_lens))
    if not document_boundaries.issubset(split_boundaries):
        missing = sorted(document_boundaries - split_boundaries)
        raise ValueError(f"document boundaries are not split boundaries: {missing}")

    # Padding is an internal, fully masked final document/split only.
    padding_indexes = [idx for idx, mode in enumerate(attn_modes) if mode == "padding"]
    if padding_indexes and (
        padding_indexes != [len(attn_modes) - 1]
        or split_lens[-1] != document_lens[-1]
    ):
        raise ValueError("padding must be the final split and its own final document")

    return document_lens, split_lens, attn_modes


def create_sparse_mask(document_lens, split_lens, attn_modes, device):
    document_lens, split_lens, attn_modes = validate_flex_attention_layout(
        document_lens, split_lens, attn_modes
    )

    def causal_mask(b, h, q_idx, kv_idx):
        return q_idx >= kv_idx

    def full_and_noise_mask(b, h, q_idx, kv_idx):
        return (full_and_noise_seq_id[q_idx] == full_and_noise_seq_id[kv_idx]) & (full_and_noise_seq_id[q_idx] >= 0)

    def remove_noise_mask(b, h, q_idx, kv_idx):
        return (~((noise_seq_id[kv_idx] >= 0) & (noise_seq_id[q_idx] != noise_seq_id[kv_idx])))

    def sample_mask(b, h, q_idx, kv_idx):
        return (
            (document_id[q_idx] == document_id[kv_idx])
            & valid_token[q_idx]
            & valid_token[kv_idx]
        )

    split_lengths = torch.tensor(split_lens, dtype=torch.int64, device=device)
    split_ids = torch.arange(len(split_lens), dtype=torch.int64, device=device)
    mode_is_full_or_noise = torch.tensor(
        [mode in {"full", "noise"} for mode in attn_modes],
        dtype=torch.bool,
        device=device,
    )
    mode_is_noise = torch.tensor(
        [mode == "noise" for mode in attn_modes],
        dtype=torch.bool,
        device=device,
    )
    split_is_valid = torch.tensor(
        [mode != "padding" for mode in attn_modes],
        dtype=torch.bool,
        device=device,
    )
    full_and_noise_seq_id = torch.repeat_interleave(
        torch.where(mode_is_full_or_noise, split_ids, -1), split_lengths
    )
    noise_seq_id = torch.repeat_interleave(
        torch.where(mode_is_noise, split_ids, -1), split_lengths
    )
    valid_token = torch.repeat_interleave(split_is_valid, split_lengths)

    document_lengths = torch.tensor(document_lens, dtype=torch.int64, device=device)
    document_id = torch.repeat_interleave(
        torch.arange(len(document_lens), dtype=torch.int64, device=device),
        document_lengths,
    )

    return and_masks(or_masks(causal_mask, full_and_noise_mask), remove_noise_mask, sample_mask)


def patchify(image, patch_size):
    p = patch_size
    c, h, w = image.shape
    assert h % p == 0 and w % p == 0
    image = image.reshape(c, h // p, p, w // p, p)
    image = torch.einsum("chpwq->hwpqc", image)
    image = image.reshape(-1, p**2 * c)
    return image


def get_flattened_position_ids_extrapolate(img_h, img_w, patch_size, max_num_patches_per_side):
    num_patches_h, num_patches_w = img_h // patch_size, img_w // patch_size
    coords_h = torch.arange(0, num_patches_h)
    coords_w = torch.arange(0, num_patches_w)
    pos_ids = (coords_h[:, None] * max_num_patches_per_side + coords_w).flatten()
    return pos_ids


def get_flattened_position_ids_interpolate(img_h, img_w, patch_size, max_num_patches_per_side):
    num_patches_h, num_patches_w = img_h // patch_size, img_w // patch_size
    boundaries = torch.arange(1 / max_num_patches_per_side, 1.0, 1 / max_num_patches_per_side)
    fractional_coords_h = torch.arange(0, 1 - 1e-6, 1 / num_patches_h)
    fractional_coords_w = torch.arange(0, 1 - 1e-6, 1 / num_patches_w)
    bucket_coords_h = torch.bucketize(fractional_coords_h, boundaries, right=True)
    bucket_coords_w = torch.bucketize(fractional_coords_w, boundaries, right=True)
    pos_ids = (bucket_coords_h[:, None] * max_num_patches_per_side + bucket_coords_w).flatten()
    return pos_ids


def prepare_attention_mask_per_sample(split_lens, attn_modes, device="cpu"):
    """
    nested_split_lens: A list of N lists of ints. Each int indicates the length of a split within 
        a sample, where each sample contains multiple splits with different attn modes.
    nested_attn_modes: whether to use full attn in each split.
    """
    sample_len = sum(split_lens)
    attention_mask = torch.zeros((sample_len, sample_len), dtype=torch.bool, device=device)

    csum = 0
    for s, attn_mode in zip(split_lens, attn_modes):
        assert attn_mode in ['causal', 'full', 'noise']
        if attn_mode == "causal":
            attention_mask[csum:csum + s, csum:csum + s] = torch.ones((s, s), device=device).tril()
            attention_mask[csum:csum + s, :csum] = 1
        else:
            attention_mask[csum:csum + s, csum:csum + s] = torch.ones((s, s))
            attention_mask[csum:csum + s, :csum] = 1
        csum += s

    csum = 0
    for s, attn_mode in zip(split_lens, attn_modes):
        if attn_mode == "noise":
            attention_mask[:, csum : csum + s] = torch.zeros((sample_len, s))
            attention_mask[csum : csum + s, csum : csum + s] = torch.ones((s, s))
        csum += s

    attention_mask = torch.zeros_like(attention_mask, dtype=torch.float).masked_fill_(
        ~attention_mask, float("-inf")
    )

    return attention_mask


def split_integer_exp_decay(S, ng_sample_decay=1.0):
    if ng_sample_decay == 1.0:
        N = random.randint(1, S)
    else:
        base = (1 - ng_sample_decay) / (1 - math.pow(ng_sample_decay, S))
        p = [base * math.pow(ng_sample_decay, i) for i in range(S)]
        N = random.choices(list(range(1, S + 1)), p, k=1)[0]
    cumsum = [0] + sorted(random.sample(range(1, S), N - 1)) + [S]
    result = [cumsum[i+1] - cumsum[i] for i in range(len(cumsum) - 1)]
    return result, cumsum


def pil_img2rgb(image):
    if image.mode == "RGBA" or image.info.get("transparency", None) is not None:
        image = image.convert("RGBA")
        white = Image.new(mode="RGB", size=image.size, color=(255, 255, 255))
        white.paste(image, mask=image.split()[3])
        image = white
    else:
        image = image.convert("RGB")

    return image


def add_special_tokens(tokenizer):
    all_special_tokens = []
    for k, v in tokenizer.special_tokens_map.items():
        if isinstance(v, str):
            all_special_tokens.append(v)
        elif isinstance(v, list):
            all_special_tokens += v

    new_tokens = []

    if '<|im_start|>' not in all_special_tokens:
        new_tokens.append('<|im_start|>')

    if '<|im_end|>' not in all_special_tokens:
        new_tokens.append('<|im_end|>')

    if '<|vision_start|>' not in all_special_tokens:
        new_tokens.append('<|vision_start|>')

    if '<|vision_end|>' not in all_special_tokens:
        new_tokens.append('<|vision_end|>')

    num_new_tokens = tokenizer.add_tokens(new_tokens)
    bos_token_id = tokenizer.convert_tokens_to_ids('<|im_start|>')
    eos_token_id = tokenizer.convert_tokens_to_ids('<|im_end|>')
    start_of_image = tokenizer.convert_tokens_to_ids('<|vision_start|>')
    end_of_image = tokenizer.convert_tokens_to_ids('<|vision_end|>')

    new_token_ids = dict(
        bos_token_id=bos_token_id, 
        eos_token_id=eos_token_id, 
        start_of_image=start_of_image, 
        end_of_image=end_of_image, 
    )

    return tokenizer, new_token_ids, num_new_tokens


def len2weight(x, loss_reduction='square'):
    if x == 0:
        return x
    if loss_reduction == 'token':
        return 1
    if loss_reduction == 'sample':
        return 1 / x
    if loss_reduction == 'square':
        return 1 / (x ** 0.5)
    raise NotImplementedError(loss_reduction)
