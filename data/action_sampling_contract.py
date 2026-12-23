"""Lightweight temporal contracts shared by offline scheduling and action codecs."""

ACTION_SAMPLING_ORIGIN = "previous_action_with_initial_state_v3"


def statistics_support_current_sampling(statistics: dict) -> bool:
    """Accept measured current stats or an explicit frozen-normalizer transfer.

    A transfer changes only normalization scales, never label generation. Keep
    the original statistics' sampling origin intact: copied quantiles are NOT
    measurements of the current sampler. Source hashes make this choice auditable.
    Old caches without this explicit contract retain the original rejection.
    """
    if statistics.get("action_sampling_origin") == ACTION_SAMPLING_ORIGIN:
        return True
    transfer = statistics.get("normalization_transfer")
    if not isinstance(transfer, dict):
        return False
    sources = transfer.get("sources")
    return (
        transfer.get("version") == 1
        and transfer.get("mode") == "fixed_quantiles"
        and transfer.get("target_action_sampling_origin") == ACTION_SAMPLING_ORIGIN
        and isinstance(sources, dict) and bool(sources)
        and all(
            isinstance(source, dict)
            and isinstance(source.get("path"), str) and bool(source["path"])
            and isinstance(source.get("sha256"), str)
            and len(source["sha256"]) == 64
            and all(c in "0123456789abcdef" for c in source["sha256"])
            for source in sources.values()
        )
    )



LEGACY_ACTION_SAMPLING_ORIGIN = "current_action_v1"


def checkpoint_action_sampling_origin(statistics: dict) -> str:
    """Select an inference codec from frozen run statistics, never live configs.

    Untagged pre-versioning statistics used t + k*step. A valid explicit
    normalizer transfer uses the current labels while retaining old quantiles.
    Unknown or malformed contracts must not silently downgrade to legacy.
    """
    if statistics_support_current_sampling(statistics):
        return ACTION_SAMPLING_ORIGIN
    if (statistics.get("action_sampling_origin") in (None, LEGACY_ACTION_SAMPLING_ORIGIN)
            and statistics.get("normalization_transfer") is None):
        return LEGACY_ACTION_SAMPLING_ORIGIN
    raise ValueError("Unsupported checkpoint action sampling contract")


def load_resume_action_statistics(checkpoint, *, model_only=False):
    """Read the frozen normalizer only when restoring a full training run."""
    import json
    from pathlib import Path

    if checkpoint is None or model_only:
        return {}
    checkpoint = Path(checkpoint)
    run_dir = checkpoint.parent
    if run_dir.name == "checkpoints":
        run_dir = run_dir.parent
    path = run_dir / "action_stats.json"
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid resume statistics: {path}")
    return payload


def resume_statistics_for_group(payload, group_name):
    if not payload:
        return None
    if "slot_config" in payload:
        return payload
    if group_name not in payload:
        raise ValueError(f"Resume statistics have no dataset group {group_name!r}")
    return payload[group_name]


def training_action_sampling_origin(statistics, resume_statistics=None):
    """Fresh training uses current labels; full resumes retain saved semantics."""
    if resume_statistics is None:
        return ACTION_SAMPLING_ORIGIN
    if statistics != resume_statistics:
        raise ValueError("Full resume requires unchanged checkpoint action statistics")
    return checkpoint_action_sampling_origin(resume_statistics)
