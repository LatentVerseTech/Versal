"""One image-first, answer-ready prefix shared by VLA and VQA.

    [vision_start VIS vision_end]* im_start QUESTION im_end
    im_start assistant\n</think>\n\n [ACT conditions/actions OR answer im_end]

Images retain their configured decoder mask. No data reading, task sampling,
action normalization, timestep sampling or loss reduction is changed here.
"""
CONTRACT = 'qwen35_image_first_answer_ready_v1'
ASSISTANT_PREFIX = '<|im_start|>assistant\n</think>\n\n'


def assistant_prefix_ids(tokenizer):
    return tuple(tokenizer.encode(ASSISTANT_PREFIX, add_special_tokens=False))


def prompt_token_ids(tokenizer, special_token_ids, question_ids):
    return (special_token_ids['bos_token_id'], *question_ids,
            special_token_ids['eos_token_id'], *assistant_prefix_ids(tokenizer))


def build_packed_training_sequence(sample, *, tokenizer, special_token_ids):
    """Existing PackedDataset hook; token-only, shallow-copy and idempotent.

    An explicit assistant target borrows the prefix's last token as its seed,
    so the first answer token is supervised, not silently dropped. Concatenated
    VLA and VQA prefixes are identical, including this seed and its position.
    """
    if sample.get('qwen35_sequence_contract') == CONTRACT:
        return sample
    plan = sample.get('sequence_plan', ())
    texts = iter(sample.get('text_ids_list', ()))
    adapted, extra, seed = [], 0, None
    has_question = False
    for index, original in enumerate(plan):
        item = dict(original)
        kind = item['type']
        if kind == 'vae_image':
            raise ValueError('Qwen3.5 aligned sequence does not support VAE/WM')
        if kind == 'vit_image' and item.get('attention_mode') not in ('full', 'causal'):
            raise ValueError('Declare vit_image attention_mode explicitly')
        if kind == 'vit_image' and has_question:
            raise ValueError('Aligned single-turn sequence requires all images before the question')
        if kind != 'text':
            if seed is not None:
                raise ValueError('Assistant target must immediately follow its question')
            adapted.append(item)
            continue
        raw_ids = next(texts, None)
        if raw_ids is None:
            raise ValueError('Missing text_ids_list entry')
        ids = tuple(raw_ids)
        role = item.get('chat_role')
        carries_ce = bool(item.get('loss', False))
        if item.get('special_token_loss', 0):
            raise ValueError('Aligned text uses answer-only CE, not special_token_loss')
        if role == 'assistant':
            if item.get('enable_cfg', 0):
                raise ValueError('VQA answers cannot use independent text dropout')
            if seed is None:
                raise ValueError('Assistant target requires a preceding question')
            tokens = (seed, *ids, special_token_ids['eos_token_id'])
            offsets = tuple(range(len(ids) + 1)) if carries_ce else ()
            labels = (*ids, special_token_ids['eos_token_id']) if carries_ce else ()
            seed = None
        elif role in (None, 'user', 'context'):
            if has_question:
                raise ValueError('Aligned single-turn sequence requires one combined question text')
            has_question = True
            if carries_ce:
                raise ValueError('Supervised answer must explicitly set chat_role=assistant')
            tokens = prompt_token_ids(tokenizer, special_token_ids, ids)
            following = plan[index + 1] if index + 1 < len(plan) else {}
            if following.get('type') == 'text' and following.get('chat_role') == 'assistant':
                if item.get('enable_cfg', 0):
                    raise ValueError('A VQA question with an answer cannot use independent text dropout')
                seed, tokens = tokens[-1], tokens[:-1]
            offsets, labels = (), ()
        else:
            raise ValueError(f'Unsupported Qwen3.5 chat role: {role}')
        item['packed_text_override'] = dict(input_ids=tokens, ce_input_offsets=offsets,
            ce_label_ids=labels, sequence_contract=CONTRACT)
        item.update(attention_mode='causal', split_start=True, split_end=True)
        extra += len(tokens) - len(ids) - 2
        adapted.append(item)
    if seed is not None:
        raise ValueError('Missing assistant target')
    if next(texts, None) is not None:
        raise ValueError('Extra text_ids_list entries')
    result = dict(sample)
    result.update(sequence_plan=adapted, num_tokens=int(sample.get('num_tokens', 0)) + extra,
                  qwen35_sequence_contract=CONTRACT)
    return result
