from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def _referenced_yaml_path(value: str, source_dir: Path) -> Path | None:
    expanded = os.path.expanduser(os.path.expandvars(value))
    if "$" in expanded or Path(expanded).suffix.lower() not in {".yaml", ".yml"}:
        return None
    candidate = Path(expanded)
    if not candidate.is_absolute():
        candidate = source_dir / candidate
    candidate = candidate.resolve()
    return candidate if candidate.is_file() else None


def snapshot_dataset_configs(
    dataset_config_file: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
) -> Path:
    """Copy a dataset YAML and all YAML references into a run directory.

    YAML-valued references are rewritten to paths relative to the copied file,
    so the run remains self-contained when the original configs move.
    Dataset paths and other non-YAML scalar values are left unchanged.
    """

    root_source = Path(dataset_config_file).expanduser().resolve()
    if not root_source.is_file():
        raise FileNotFoundError(f"Dataset config does not exist: {root_source}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_anchor = root_source.parent
    destination_by_source: dict[Path, Path] = {}

    def destination_for(source: Path) -> Path:
        if source in destination_by_source:
            return destination_by_source[source]
        try:
            relative = source.relative_to(source_anchor)
            destination = output_dir / relative
        except ValueError:
            candidate = output_dir / source.name
            idx = 1
            while candidate in destination_by_source.values():
                candidate = output_dir / f"{source.stem}_{idx}{source.suffix}"
                idx += 1
            destination = candidate
        destination_by_source[source] = destination
        return destination

    processing: set[Path] = set()
    completed: set[Path] = set()

    def copy_one(source: Path) -> Path:
        source = source.resolve()
        destination = destination_for(source)
        if source in completed or source in processing:
            return destination
        processing.add(source)
        with source.open("r", encoding="utf-8") as stream:
            payload = yaml.safe_load(stream)

        def rewrite(value: Any) -> Any:
            if isinstance(value, dict):
                return {key: rewrite(item) for key, item in value.items()}
            if isinstance(value, list):
                return [rewrite(item) for item in value]
            if isinstance(value, str):
                referenced = _referenced_yaml_path(value, source.parent)
                if referenced is not None:
                    referenced_destination = copy_one(referenced)
                    return os.path.relpath(referenced_destination, destination.parent)
            return value

        rewritten = rewrite(payload)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as stream:
            yaml.safe_dump(rewritten, stream, sort_keys=False, allow_unicode=True)
        processing.remove(source)
        completed.add(source)
        return destination

    return copy_one(root_source)
