"""Verse prompt sampling shared by training and checkpoint-driven inference."""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from jinja2 import StrictUndefined, Undefined, UndefinedError, meta, nodes
from jinja2.sandbox import SandboxedEnvironment

def _as_candidates(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence):
        return [str(item) for item in value if item is not None]
    raise TypeError(f"Expected a key or list of keys, got {type(value).__name__}")


def _nested_get(value: Any, key: str):
    if isinstance(value, Mapping) and key in value:
        return value[key]
    current = value
    for part in key.split("."):
        if isinstance(current, Mapping):
            if part not in current:
                return None
            current = current[part]
        elif isinstance(current, Sequence) and not isinstance(current, (str, bytes)):
            try:
                current = current[int(part)]
            except (IndexError, TypeError, ValueError):
                return None
        else:
            return None
    return current


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (float, np.floating)):
        return math.isnan(float(value))
    return False


def _to_text(value: Any) -> str | None:
    if _is_missing(value):
        return None
    if isinstance(value, bytes):
        return _to_text(value.decode("utf-8"))
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Sequence):
        return next((_to_text(item) for item in value if _to_text(item)), None)
    return str(value)


def subtask_ranges(reader, episode_index: int, config: dict) -> list[dict]:
    episode_record = reader.episode_record(episode_index)
    episode_length = reader.episode_lengths[int(episode_index)]
    records = None
    for key in _as_candidates(config.get("metadata_key")):
        candidate = _nested_get(episode_record, key)
        if isinstance(candidate, list) and candidate:
            records = candidate
            break
    ranges = []
    if records:
        start_keys = _as_candidates(config.get("start_key"))
        end_keys = _as_candidates(config.get("end_key"))
        id_keys = _as_candidates(config.get("id_key"))
        for position, record in enumerate(records):
            start = next(
                (_nested_get(record, key) for key in start_keys if _nested_get(record, key) is not None),
                0 if position == 0 else None,
            )
            end = next(
                (_nested_get(record, key) for key in end_keys if _nested_get(record, key) is not None),
                episode_length - 1 if position == len(records) - 1 else None,
            )
            if start is None or end is None:
                continue
            start, end = int(start), int(end)
            if not config.get("end_inclusive", True):
                end -= 1
            start = max(0, start)
            end = min(end, episode_length - 1)
            if start <= end:
                ranges.append({
                    "record": record,
                    "start_index": start,
                    "end_index": end,
                    "index": next(
                        (
                            _nested_get(record, key)
                            for key in id_keys
                            if _nested_get(record, key) is not None
                        ),
                        position,
                    ),
                    "is_last": position == len(records) - 1,
                })
    if ranges:
        return sorted(ranges, key=lambda item: item["start_index"])
    return [
        {
            "record": {},
            "start_index": 0,
            "end_index": episode_length - 1,
            "index": 0,
            "is_last": True,
        }
    ]



def subtask_context(reader, episode_index, frame_index, config):
    for context in subtask_ranges(reader, episode_index, config):
        if context['start_index'] <= frame_index <= context['end_index']:
            return context
    return dict(record={}, start_index=0,
                end_index=reader.episode_lengths[int(episode_index)] - 1,
                index=0, is_last=True)


def resolve_value(reader, episode_index, frame_index, context, keys):
    episode = reader.episode_record(episode_index)
    for key in _as_candidates(keys):
        if key.startswith('episode.'):
            value = _nested_get(episode, key[len('episode.'):])
        elif key.startswith('subtask.'):
            value = _nested_get(context.get('record', {}), key[len('subtask.'):])
        else:
            frame_key = key[len('frame.'):] if key.startswith('frame.') else key
            if reader.has_frame_key(frame_key):
                value = reader.read_value(episode_index, frame_index, frame_key)
            else:
                value = None
                for container in (context.get('record', {}), episode):
                    value = _nested_get(container, key)
                    if not _is_missing(value):
                        break
        if not _is_missing(value):
            return value
    return None


class MissingPrompt(ValueError):
    """The selected template cannot be rendered from this sample's text."""


@dataclass
class Prompt:
    text: str
    variant: str
    window: list[dict]


@lru_cache(maxsize=256)
def _template(source):
    env = SandboxedEnvironment(undefined=StrictUndefined, autoescape=False,
                               keep_trailing_newline=True)
    env.globals.clear()
    env.filters = {
        'tojson': _json_text,
        'join': lambda value, separator='': separator.join(value),
    }
    ast = env.parse(source)
    allowed = (nodes.Template, nodes.Output, nodes.TemplateData, nodes.Name,
               nodes.Filter, nodes.Const, nodes.Getitem)
    if any(not isinstance(node, allowed) for node in ast.find_all(nodes.Node)):
        raise ValueError('Verse templates support variables, indexing, tojson and join only')
    for node in ast.find_all(nodes.Filter):
        if node.name not in env.filters:
            raise ValueError(f'Unsupported Verse template filter: {node.name}')
    return env.from_string(source), frozenset(meta.find_undeclared_variables(ast))


def _json_text(value):
    if isinstance(value, Undefined):
        # Preserve Jinja's missing-value error for an out-of-range list index.
        str(value)
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def _weights(values, label):
    weights = np.asarray(list(values), dtype=float)
    if not len(weights) or not np.all(np.isfinite(weights)) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError(f'{label} must have finite nonnegative weights with a positive sum')
    return weights / weights.sum()


def validate_text_config(item):
    """Validate only the current training schema; inference can retain old items."""
    if 'sampling' not in item or 'render' not in item:
        raise ValueError(f"Text item {item.get('name')!r} requires sampling and render")
    retired = {'detail_probability', 'detail_keywords', 'missing_text_policy'} & item.keys()
    if retired:
        raise ValueError(f'Retired text options: {sorted(retired)}; use sampling/render')
    sampling = item['sampling']
    window = sampling['window']
    if window.get('start') != 'current_subtask' or window.get('on_insufficient') != 'truncate':
        raise ValueError('window requires start=current_subtask and on_insufficient=truncate')
    counts = window['count_weights']
    if any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in counts):
        raise ValueError('count_weights keys must be positive integers')
    _weights(counts.values(), 'count_weights')
    for name, field in sampling.items():
        if name == 'window':
            continue
        if 'window_ref' in field:
            if field['window_ref'] != 'window':
                raise ValueError('task_list.window_ref must reference window')
            p = float(field.get('detail_probability', 0.5))
            if not 0 <= p <= 1:
                raise ValueError('detail_probability must be in [0, 1]')
            if field.get('on_missing', 'instruction') not in {'instruction', 'use_available'}:
                raise ValueError('task_list.on_missing must be instruction or use_available')
            for candidate in ('concise', 'detail'):
                reference = field.get(candidate, {}).get('key_ref')
                if reference is not None and reference not in item:
                    raise ValueError(f'Unknown key_ref: {reference}')
        else:
            reference = field.get('key_ref')
            if reference is not None and reference not in item:
                raise ValueError(f'Unknown key_ref: {reference}')
    render = item['render']
    if render.get('on_missing', 'resample') != 'resample':
        raise ValueError('render.on_missing must be resample')
    variants = render['variants']
    _weights((v.get('weight', 1) for v in variants), 'template weights')
    names = [v['name'] for v in variants]
    if len(set(names)) != len(names):
        raise ValueError('Template names must be unique')
    for variant in variants:
        _, required = _template(variant['template'])
        unknown = required - (sampling.keys() - {'window'})
        if unknown:
            raise ValueError(f'Unknown template fields: {sorted(unknown)}')


def choose_template(item, rng):
    variants = item['render']['variants']
    probabilities = _weights((v.get('weight', 1) for v in variants), 'template weights')
    return variants[int(rng.choice(len(variants), p=probabilities))]


def render_fields(variant, fields):
    template, required = _template(variant['template'])
    missing = sorted(name for name in required if fields.get(name) is None)
    if missing:
        raise MissingPrompt(f"template={variant['name']} missing_fields={missing}")
    try:
        text = template.render(**fields)
    except UndefinedError as exc:
        raise MissingPrompt(f"template={variant['name']} reason={exc}") from exc
    if not text.strip():
        raise MissingPrompt(f"template={variant['name']} reason=empty_rendered_text")
    return text


def sample_prompt(reader, item, episode_index, frame_index, config, rng):
    """Sample once; the returned window also controls action padding."""
    variant = choose_template(item, rng)
    _, required = _template(variant['template'])
    sampling = item['sampling']
    current = subtask_context(reader, episode_index, frame_index, config)
    ranges = subtask_ranges(reader, episode_index, config)
    position = next((i for i, entry in enumerate(ranges)
                     if entry['start_index'] <= frame_index <= entry['end_index']), None)
    if position is None:
        ranges, position = [current], 0
    counts = sampling['window']['count_weights']
    count = int(rng.choice(list(counts), p=_weights(counts.values(), 'count_weights')))
    window = ranges[position:position + count]

    def read(reference, context, at_frame):
        keys = item.get(reference) if reference is not None else None
        return _to_text(resolve_value(reader, episode_index, at_frame, context, keys))

    fields = {}
    # Config order makes multiple independently sampled fields reproducible
    # across workers, regardless of Python's hash randomization.
    for name in sampling:
        if name not in required:
            continue
        field = sampling[name]
        if 'window_ref' not in field:
            fields[name] = read(field.get('key_ref'), current, frame_index)
            continue
        texts = []
        for offset, context in enumerate(window):
            # Frame-level captions for future subtasks are read at their start.
            at_frame = frame_index if offset == 0 else context['start_index']
            concise = read(field.get('concise', {}).get('key_ref'), context, at_frame)
            detail = read(field.get('detail', {}).get('key_ref'), context, at_frame)
            if concise and detail:
                text = detail if rng.random() < field.get('detail_probability', 0.5) else concise
            else:
                text = concise or detail
            if text is None and field.get('on_missing', 'instruction') == 'instruction':
                text = read('instruction_key', context, at_frame)
            texts.append(text)
        fields[name] = texts if texts and all(text is not None for text in texts) else None
    return Prompt(render_fields(variant, fields), variant['name'], window)


def action_end_index(item, windows, episode_end):
    boundary = item.get('end_boundary')
    if boundary is None:
        return episode_end
    if (boundary.get('subtask') != 'last' or boundary.get('anchor') != 'end'
            or boundary.get('inclusive', True) is not True):
        raise ValueError('end_boundary requires subtask=last, anchor=end, inclusive=true')
    reference = boundary['window_ref']
    if reference not in windows or not windows[reference]:
        raise ValueError(f'Unresolved action window: {reference}')
    return min(episode_end, int(windows[reference][-1]['end_index']))


def inference_prompt(reader, item, episode_index, frame_index=0, config=None, seed=42):
    """Old checkpoints keep their episode prompt; new checkpoints use templates."""
    if 'render' in item:
        validate_text_config(item)
        return sample_prompt(reader, item, episode_index, frame_index,
                             config or DEFAULT_SUBTASK, np.random.default_rng(seed))
    record = reader.episode_record(episode_index)
    key = item.get('instruction_key', 'episode.task')
    if key and isinstance(key, str) and key.startswith('episode.'):
        value = _nested_get(record, key[len('episode.'):])
        if value is not None:
            return Prompt(str(value), 'legacy', [])
    return Prompt(str(record.get('task', '')), 'legacy', [])


def external_prompt(item, text, seed=42):
    """WM image/text cases provide one task, without episode segment metadata."""
    if 'render' not in item:
        return text
    variant = choose_template(item, np.random.default_rng(seed))
    value = _to_text(text)
    return render_fields(variant, {'task_list': [value] if value else None, 'global_task': value})


DEFAULT_SUBTASK = dict(metadata_key='segments', id_key='segment_index',
                       start_key='start_frame_index', end_key='end_frame_index',
                       end_inclusive=True, min_sample_frames=1)


def default_text_config():
    # A fresh dictionary per caller; source overrides must never mutate defaults.
    return {
        'sampling': {
            'window': {'start': 'current_subtask', 'count_weights': {1: 8, 2: 1, 3: 1},
                       'on_insufficient': 'truncate'},
            'task_list': {'window_ref': 'window', 'concise': {'key_ref': 'concise_key'},
                          'detail': {'key_ref': 'detail_key'}, 'detail_probability': 0.5,
                          'on_missing': 'instruction'},
            'global_task': {'key_ref': 'instruction_key'},
        },
        'render': {'on_missing': 'resample', 'variants': [
            {'name': 'json', 'weight': 1,
             'template': '{"task_list":{{ task_list | tojson }},"global_task":{{ global_task | tojson }}}'},
            {'name': 'task_text', 'weight': 1, 'template': '{{ task_list | join("\\n") }}'},
        ]},
    }
