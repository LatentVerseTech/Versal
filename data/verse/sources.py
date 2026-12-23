from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from numbers import Integral
from pathlib import Path
from typing import Any

import yaml


def resolve_excluded_episode_ids(
    source: dict[str, Any],
    available_episode_ids: Iterable[int] | None = None,
) -> tuple[int, ...]:
    """Normalize and validate a source-level episode exclusion list."""

    raw_ids = source.get("exclude_episode_ids")
    if raw_ids is None:
        excluded: tuple[int, ...] = ()
    else:
        if isinstance(raw_ids, Integral) and not isinstance(raw_ids, bool):
            raw_ids = [raw_ids]
        if not isinstance(raw_ids, Sequence) or isinstance(raw_ids, (str, bytes)):
            raise TypeError(
                f"Source {source.get('name')!r} exclude_episode_ids must be "
                "an integer or a sequence of integers"
            )
        normalized = []
        for episode_id in raw_ids:
            if not isinstance(episode_id, Integral) or isinstance(episode_id, bool):
                raise TypeError(
                    f"Source {source.get('name')!r} has a non-integer excluded "
                    f"episode ID: {episode_id!r}"
                )
            episode_id = int(episode_id)
            if episode_id < 0:
                raise ValueError(
                    f"Source {source.get('name')!r} has a negative excluded "
                    f"episode ID: {episode_id}"
                )
            normalized.append(episode_id)
        excluded = tuple(sorted(set(normalized)))

    if available_episode_ids is not None and excluded:
        available = {int(episode_id) for episode_id in available_episode_ids}
        unknown = [episode_id for episode_id in excluded if episode_id not in available]
        if unknown:
            raise ValueError(
                f"Source {source.get('name')!r} excludes unknown episode IDs: "
                f"{unknown}"
            )
    return excluded


def _expand_path(value: str, base_dir: Path) -> str:
    expanded = os.path.expanduser(os.path.expandvars(value))
    if "$" in expanded:
        raise ValueError(f"Unresolved environment variable in dataset path: {value!r}")
    path = Path(expanded)
    if not path.is_absolute():
        path = base_dir / path
    return str(path.resolve())


def load_dataset_sources(
    dataset_list_file: str | os.PathLike[str],
    config_dir: str | os.PathLike[str] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Load an independently maintained, weighted dataset source list.

    Supported layouts are either ``datasets: [ ... ]`` or
    ``datasets: {name: { ... }}``. Relative source paths are resolved against
    the source-list file, while a relative source-list path is resolved against
    the main dataset config.
    """

    config_base = Path(config_dir or os.getcwd())
    list_path = Path(
        os.path.expanduser(os.path.expandvars(os.fspath(dataset_list_file)))
    )
    if not list_path.is_absolute():
        list_path = config_base / list_path
    list_path = list_path.resolve()
    if not list_path.is_file():
        raise FileNotFoundError(f"Dataset list file does not exist: {list_path}")

    with list_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    entries = payload.get("datasets") if isinstance(payload, dict) else payload
    if isinstance(entries, dict):
        normalized_entries = []
        for name, config in entries.items():
            if not isinstance(config, dict):
                raise TypeError(f"Dataset source {name!r} must be a mapping")
            config = dict(config)
            config.setdefault("name", name)
            normalized_entries.append(config)
        entries = normalized_entries
    if not isinstance(entries, list) or not entries:
        raise ValueError(
            f"{list_path} must contain a non-empty 'datasets' list or mapping"
        )

    sources: list[dict[str, Any]] = []
    for index, raw_source in enumerate(entries):
        if not isinstance(raw_source, dict):
            raise TypeError(f"Dataset source #{index} must be a mapping")
        source = dict(raw_source)
        if not source.pop("enabled", True):
            continue
        source.setdefault("name", f"source_{index}")
        data_dir = source.pop("path", source.get("data_dir"))
        if not data_dir:
            raise ValueError(f"Dataset source {source['name']!r} has no data_dir")
        source["data_dir"] = _expand_path(str(data_dir), list_path.parent)
        source["weight"] = float(source.get("weight", 1.0))
        if source["weight"] < 0:
            raise ValueError(
                f"Dataset source {source['name']!r} has a negative weight"
            )
        sources.append(source)

    if not sources:
        raise ValueError(f"No enabled datasets in {list_path}")
    if not any(source["weight"] > 0 for source in sources):
        raise ValueError(f"At least one dataset in {list_path} needs weight > 0")
    return sources, str(list_path)


def dataset_source_count(dataset_config, dataset_group="verse_posttrain") -> int:
    """Count enabled, positive-weight sources using the training inventory loader."""
    path = Path(os.path.expandvars(os.path.expanduser(os.fspath(dataset_config)))).resolve()
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    sources, _ = load_dataset_sources(config[dataset_group]["dataset_list_file"], path.parent)
    return sum(source["weight"] > 0 for source in sources)


def build_verse_inference_sequences(
    dataset_meta: dict[str, Any] | None,
    dataset_config_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any] | None:
    """Resolve the effective Verse sequence layouts for WM inference."""

    from .sequence import resolve_sequence_config, wm_inference_sequence

    if not isinstance(dataset_meta, dict):
        return None
    config_dir = (
        Path(dataset_config_path).expanduser().resolve().parent
        if dataset_config_path is not None
        else None
    )
    verse_groups = []
    for group_name, group in dataset_meta.items():
        if not isinstance(group, dict):
            continue
        if group.get("dataset_type", group_name) != "verse_dataset":
            continue
        verse_groups.append((group_name, group))
    if not verse_groups:
        return None
    if len(verse_groups) > 1:
        raise ValueError(
            "Standalone WM autoinference cannot choose between multiple Verse "
            f"dataset groups: {[name for name, _ in verse_groups]}"
        )

    group_name, group = verse_groups[0]
    group_sequence = group.get("sequence")
    profiles = {
        "group": group_name,
        "default": wm_inference_sequence(
            resolve_sequence_config(group_sequence)
        ),
        "sources": {},
    }
    dataset_list_file = group.get("dataset_list_file")
    if dataset_list_file is not None and config_dir is not None:
        sources, _ = load_dataset_sources(dataset_list_file, config_dir=config_dir)
        profiles["sources"] = {
            source["name"]: wm_inference_sequence(
                resolve_sequence_config(
                    group_sequence, source.get("sequence")
                )
            )
            for source in sources
        }
    return profiles
