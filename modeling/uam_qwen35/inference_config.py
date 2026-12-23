"""Checkpoint-local input contracts; no dataset readers or model weights needed."""
import copy
import hashlib
import inspect
import json
from pathlib import Path
import warnings

from .sequence import CONTRACT

FILENAME = 'qwen35_inference_config.json'
TEXT_KEYS = ('action_dim', 'proprio_dim', 'intrinsic_dim', 'use_proprio', 'use_intrinsic',
             'use_wrist_extrinsic', 'wrist_extrinsic_dim', 'use_wrist_intrinsic', 'wrist_intrinsic_dim',
             'action_intermediate_size', 'action_hidden_size', 'action_adaln', 'moe_act',
             'tie_word_embeddings')
TOP_KEYS = ('max_action_lens', 'vit_max_num_patch_per_side', 'interpolate_pos', 'connector_act')
TRAIN_KEYS = ('timestep_shift', 'visual_und', 'action_pred', 'action_noise_repeats', 'action_repeat_sampling')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def transform_options(values):
    from data.transforms import ImageTransform
    # Record defaults too: a future change in ImageTransform must not change a checkpoint.
    bound = inspect.signature(ImageTransform).bind(**values)
    bound.apply_defaults()
    result = dict(bound.arguments)
    if result['image_stride'] != 32:
        raise ValueError('Qwen3.5 inference requires image_stride=32')
    ImageTransform(**result)
    return result


def build_inference_config(dataset_meta, dataset_config_file, model_args, training_args,
                           action_statistics_by_dataset=None, datasets=None, *, checkpoint_recovery=False):
    from data.action_space import resolve_unified_action_config, checkpoint_tcp_offsets
    from data.verse.sequence import resolve_sequence_config
    from data.verse.sources import load_dataset_sources
    model_args = vars(model_args) if not isinstance(model_args, dict) else model_args
    training_args = vars(training_args) if not isinstance(training_args, dict) else training_args
    statistics = copy.deepcopy(action_statistics_by_dataset or {})
    profiles = {}
    loaded = {dataset.dataset_name: dataset for dataset in (datasets or [])}
    for group_name, group in dataset_meta.items():
        if not isinstance(group, dict) or 'vit_image_transform_args' not in group:
            continue
        transform = transform_options(group['vit_image_transform_args'])
        verse = group.get('dataset_type', group_name) == 'verse_dataset'
        sources = [dict(name=group_name)]
        resolved_sources = verse and group_name in loaded
        if resolved_sources:
            sources = loaded[group_name].sources
        elif verse and group.get('dataset_list_file'):
            sources, _ = load_dataset_sources(group['dataset_list_file'], Path(dataset_config_file).parent)
        elif verse and group.get('source_configs'):
            sources = group['source_configs']
        for source in sources:
            if resolved_sources:
                sequence = copy.deepcopy(source['sequence'])
                action = copy.deepcopy(source['unified_action_args'])
                if action:
                    action['action_horizon'] = source['action_horizon']
                    action['action_sampling'] = copy.deepcopy(source['action_sampling'])
            else:
                sequence = resolve_sequence_config(group.get('sequence'), source.get('sequence')) if verse else None
                action = resolve_unified_action_config(
                    group.get('unified_action_args'), source.get('unified_action_args'),
                    tcp_offset_eef_m=(checkpoint_tcp_offsets(
                        group.get('unified_action_args') or {}, source, source['name'],
                        statistics.get(group_name, {}),
                    ) if checkpoint_recovery else source.get('tcp_offset_eef_m')),
                ) if verse else {}
            # The actual statistics are embedded below; never depend on a mutable external path.
            action.pop('statistics_path', None)
            key = f'{group_name}/{source["name"]}' if verse else group_name
            if key in profiles:
                raise ValueError(f'Duplicate inference profile: {key}')
            modes = sorted({item['attention_mode'] for item in sequence if item['type'] == 'vit_image'}) if sequence else []
            profiles[key] = dict(group=group_name, source=source['name'],
                                 vit_image_transform_args=transform, sequence=sequence,
                                 vit_attention_modes=modes, unified_action_args=action)
            if action and group_name not in statistics:
                raise ValueError(f'Missing action statistics for inference profile {key}')
    if not profiles:
        raise ValueError('No Qwen3.5 inference image transform found in training datasets')
    result = dict(schema_version=1, model_family='uam_qwen35', sequence_contract=CONTRACT,
                  text_options={k: model_args[k] for k in TEXT_KEYS if k in model_args},
                  model_options={k: model_args[k] for k in TOP_KEYS if k in model_args},
                  action_flow_sampling=model_args.get('action_flow_sampling', 'beta'),
                  profiles=profiles, action_statistics=statistics,
                  action_statistics_sha256=_digest(statistics))
    result['model_options'].update({k: training_args[k] for k in TRAIN_KEYS if k in training_args})
    return result


def validate_inference_config(value):
    if value.get('schema_version') != 1 or value.get('model_family') != 'uam_qwen35':
        raise ValueError('Unsupported Qwen3.5 inference config schema/model family')
    if value.get('sequence_contract') != CONTRACT:
        raise ValueError(f'Unsupported sequence_contract={value.get("sequence_contract")!r}; expected {CONTRACT!r}')
    if not value.get('profiles'):
        raise ValueError('Inference config has no dataset profiles')
    if _digest(value.get('action_statistics', {})) != value.get('action_statistics_sha256'):
        raise ValueError('Inference action statistics checksum mismatch')
    for profile in value['profiles'].values():
        transform_options(profile['vit_image_transform_args'])
        if profile['unified_action_args'] and profile['group'] not in value['action_statistics']:
            raise ValueError('Inference profile is missing its action statistics')
    return value


def write_inference_config(folder, value):
    validate_inference_config(value)
    path = Path(folder) / FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)
    return path


def checkpoint_folder(checkpoint):
    path = Path(checkpoint)
    return path if path.is_dir() else path.parent


def read_inference_config(checkpoint=None, *, config_path=None, legacy_sequence_contract=None):
    if config_path is not None:
        return validate_inference_config(json.loads(Path(config_path).read_text()))
    if checkpoint is None:
        return None
    folder = checkpoint_folder(checkpoint)
    local = folder / FILENAME
    if local.is_file():
        return validate_inference_config(json.loads(local.read_text()))
    # Never use a run-root manifest for an older checkpoint: resume can overwrite it.
    if legacy_sequence_contract != CONTRACT:
        raise ValueError(f'Checkpoint has no {FILENAME}; its sequence version is unknown. '
                         f'For a known aligned checkpoint pass legacy_sequence_contract={CONTRACT!r}, '
                         'or supply a versioned inference_config_path. Older prefixes require their original implementation.')
    import yaml
    for root in (folder, *list(folder.parents)[:3]):
        if not (root / 'model_args.json').is_file():
            continue
        model = json.loads((root / 'model_args.json').read_text())
        if model.get('model_family') != 'uam_qwen35':
            raise ValueError(f'Checkpoint run {root} is not a uam_qwen35 model')
        training = json.loads((root / 'training_args.json').read_text())
        data = json.loads((root / 'data_args.json').read_text())
        snapshot = root / Path(data['dataset_config_file']).name
        if not snapshot.is_file():
            raise FileNotFoundError(f'Missing saved dataset snapshot {snapshot}; provide inference_config_path')
        meta = yaml.safe_load(snapshot.read_text())
        for group in meta.values():
            if not isinstance(group, dict) or group.get('dataset_type') != 'verse_dataset':
                continue
            # Resolve saved source metadata next to the snapshot, never through
            # a mutable original training path. Offset compatibility is handled
            # by checkpoint_tcp_offsets when rebuilding the contract below.
            if group.get('dataset_list_file'):
                group['dataset_list_file'] = str(root / Path(group['dataset_list_file']).name)
        groups = [name for name, group in meta.items() if group.get('predict_action', False)]
        stats = {}
        if groups:
            payload = json.loads((root / 'action_stats.json').read_text())
            stats = {groups[0]: payload} if len(groups) == 1 else payload
        warnings.warn('Recovering legacy checkpoint inputs from run snapshots; verify these snapshots '
                      'belong to this checkpoint, since older runs may have overwritten them.', UserWarning,
                      stacklevel=2)
        return build_inference_config(meta, snapshot, model, training, stats, checkpoint_recovery=True)
    raise FileNotFoundError('Legacy checkpoint has no saved run configuration; provide inference_config_path')


def select_profile(config, name=None):
    if config is None:
        if name is not None:
            raise ValueError('dataset_profile requires a saved inference config')
        return None
    profiles = config['profiles']
    if name is not None:
        if name not in profiles:
            raise ValueError(f'Unknown dataset_profile {name!r}; choose from {list(profiles)}')
        return profiles[name]
    if len(profiles) == 1:
        return next(iter(profiles.values()))
    return None


def visual_options(config, profile):
    if config is None:
        return transform_options(dict(image_stride=32, max_image_area=65536)), 'full'
    candidates = [profile] if profile is not None else list(config['profiles'].values())
    transforms = {json.dumps(p['vit_image_transform_args'], sort_keys=True) for p in candidates}
    if len(transforms) != 1:
        raise ValueError(f'Training used different image transforms; select dataset_profile from {list(config["profiles"])}')
    modes = {mode for p in candidates for mode in p['vit_attention_modes']}
    # An unspecified VQA mode is deliberately unresolved, not silently full.
    return candidates[0]['vit_image_transform_args'], next(iter(modes)) if len(modes) == 1 else None
