# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import errno
import json
import multiprocessing as mp
import multiprocessing.util as mp_util
import os
import shutil
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .action_sampling_contract import (
    ACTION_SAMPLING_ORIGIN, LEGACY_ACTION_SAMPLING_ORIGIN,
    checkpoint_action_sampling_origin, statistics_support_current_sampling,
)
from .statistics_sampling import sampling_matches as statistics_sampling_matches, weighted_spool_quantiles


ARM_ACTION_LAYOUT = {
    "tcp_xyz": (0, 3),
    "tcp_rot": (3, 9),
    "tcp_joint": (9, 16),
    "g": (16, 17),
    "hand_xyz": (17, 32),
    "hand_joint": (32, 60),
}

# Canonical model order: right arm 0-59, left arm 60-119, optional body 120-139.
ARM_OFFSETS = {
    "right": 0,
    "left": 60,
}


def _as_int_list(value: Any) -> List[int]:
    if value is None:
        return []
    if isinstance(value, int):
        return [value]
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        if "-" in value:
            start, end = value.split("-", 1)
            return list(range(int(start), int(end) + 1))
        return [int(value)]
    values = []
    for item in value:
        values.extend(_as_int_list(item))
    return values


def _deep_merge_config(base: Any, override: Any) -> Any:
    if not isinstance(base, dict) or not isinstance(override, dict):
        return copy.deepcopy(override)
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged:
            merged[key] = _deep_merge_config(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


EEF_REFERENCE_OPTIONS = (
    "action_eef_reference_frame",
    "proprio_eef_reference_frame",
)
WRIST_HAND_XYZ_REPRESENTATION = "absolute"


def _eef_reference_mode(value: Any, option: str) -> str:
    if value not in ("camera", "wrist"):
        raise ValueError(f"{option} must be 'camera' or 'wrist', got {value!r}")
    return value


def _has_representations(config):
    return "representations" in config or any(
        "representations" in slot for slot in config.get("slots", [])
    )


def _validate_representations(value):
    if not isinstance(value, dict) or set(value) - {"action", "proprio"}:
        raise ValueError("representations must map action/proprio to camera/wrist outputs")
    for role, branches in value.items():
        if not isinstance(branches, dict) or not branches:
            raise ValueError(f"representations.{role} must contain at least one output")
        for mode, options in branches.items():
            _eef_reference_mode(mode, f"representations.{role}")
            if not isinstance(options, dict) or set(options) - {"target", "normalization"}:
                raise ValueError("Representation options support target and normalization only")
            if "normalization" in options and not isinstance(options["normalization"], dict):
                raise ValueError("Representation normalization must be a mapping")


def representation_slots(slot_config, role="action"):
    """Compile output slots AFTER native fields have been merged by logical name.

    Missing roles inherit defaults; explicit roles replace the complete output
    set. Source slots stay intact for TCP anchors, dataset aliases and snapshots.
    The primary output at the old target keeps its old name for control clients.
    """
    if role not in {"action", "proprio"}:
        raise ValueError(f"Unknown representation role {role!r}")
    defaults = slot_config.get("representations", {})
    _validate_representations(defaults)
    modes = {
        kind: next(iter(defaults[kind])) if kind in defaults else
        slot_config.get(f"{kind}_eef_reference_frame", "camera")
        for kind in ("action", "proprio")
    }
    outputs = []
    for original in slot_config.get("slots", []):
        local = original.get("representations", {})
        _validate_representations(local)
        if UnifiedSlotCodec._eef_side(original) is None:
            if local:
                raise ValueError(f"representations require an EEF slot: {original['name']}")
            outputs.append(copy.deepcopy(original))
            continue
        if not _has_representations(slot_config):
            outputs.append(copy.deepcopy(original))
            continue
        branches = local.get(role, defaults.get(role, {modes[role]: {}}))
        for mode, options in branches.items():
            if len(branches) > 1 and "target" not in options:
                raise ValueError("Every output in a multi-representation role needs an explicit target")
            output = copy.deepcopy(original)
            output.pop("representations", None)
            output["source_slot_name"] = original["name"]
            output["source_target"] = copy.deepcopy(original["target"])
            for kind in ("action", "proprio"):
                output[f"_{kind}_reference_frame"] = modes[kind]
            output[f"_{role}_reference_frame"] = mode
            output["representation"] = mode
            output["target"] = copy.deepcopy(options.get("target", original["target"]))
            if len(_as_int_list(output["target"])) != len(_as_int_list(original["target"])):
                raise ValueError(f"Representation width differs from source slot {original['name']}")
            if _as_int_list(output["target"]) != _as_int_list(original["target"]):
                output["name"] = f"{original['name']}__{mode}"
            if "normalization" in options:
                norm = output.get("normalization", "none")
                if isinstance(norm, str):
                    norm = {"type": norm}
                output["normalization"] = _deep_merge_config(norm, options["normalization"])
            outputs.append(output)
    return outputs


def _uses_wrist_actions(slot_config):
    return any(
        UnifiedSlotCodec._eef_side(slot) is not None and
        slot.get("_action_reference_frame", slot_config.get("action_eef_reference_frame", "camera")) == "wrist"
        for slot in representation_slots(slot_config)
    )


def _reject_source_eef_reference_options(value: Any) -> None:
    if isinstance(value, dict):
        for key, nested in value.items():
            if key in (*EEF_REFERENCE_OPTIONS, "use_tcp_offset", "wrist_camera_relative", "representations", "proprio_dim"):
                raise ValueError(
                    f"{key} is training-group-only; datasets may not override it"
                )
            _reject_source_eef_reference_options(nested)
    elif isinstance(value, list):
        for nested in value:
            _reject_source_eef_reference_options(nested)


def resolve_unified_action_config(
    default_config: Optional[Dict[str, Any]],
    source_override: Optional[Dict[str, Any]],
    *,
    tcp_offset_eef_m: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Merge one source's slot-key overrides into the group action config.

    ``slot_config.slots`` is merged by stable slot ``name`` rather than list
    position, allowing dataset-list entries to specify only native field keys.
    EEF action/proprio reference frames belong to the training group only.
    """

    default_config = copy.deepcopy(default_config or {})
    source_override = copy.deepcopy(source_override or {})
    _reject_source_eef_reference_options(source_override)
    use_tcp_offset = default_config.get("use_tcp_offset", True)
    if not isinstance(use_tcp_offset, bool):
        raise ValueError("use_tcp_offset must be a boolean in unified_action_args")
    wrist_camera_relative = default_config.get("wrist_camera_relative", False)
    if not isinstance(wrist_camera_relative, bool):
        raise ValueError("wrist_camera_relative must be a boolean in unified_action_args")
    offsets = {}
    if use_tcp_offset and tcp_offset_eef_m is not None:
        if not isinstance(tcp_offset_eef_m, dict) or set(tcp_offset_eef_m) - {"left", "right"}:
            raise ValueError("tcp_offset_eef_m must map left/right to XYZ offsets in metres")
        for side, offset in tcp_offset_eef_m.items():
            vector = np.asarray(offset, dtype=np.float64)
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError(f"tcp_offset_eef_m.{side} must be a finite XYZ vector")
            if np.any(vector):
                offsets[side] = vector.tolist()
    raw_slot_config = default_config.get("slot_config", {})
    if "representations" in raw_slot_config:
        _validate_representations(raw_slot_config["representations"])
    if _has_representations(raw_slot_config) and any(
        key in default_config or key in raw_slot_config for key in EEF_REFERENCE_OPTIONS
    ):
        raise ValueError("Do not mix representations with legacy EEF reference keys")
    reference_modes = {
        key: _eef_reference_mode(default_config.get(key, "camera"), key)
        for key in EEF_REFERENCE_OPTIONS
    }
    default_slot_config = default_config.pop("slot_config", {})
    if "wrist_camera_relative" in default_slot_config:
        slot_wcr = default_slot_config.pop("wrist_camera_relative")
        if not isinstance(slot_wcr, bool):
            raise ValueError("wrist_camera_relative must be a boolean")
        if "wrist_camera_relative" in default_config and slot_wcr != wrist_camera_relative:
            raise ValueError("Conflicting wrist_camera_relative; configure it in unified_action_args")
        wrist_camera_relative = slot_wcr
    for key, mode in reference_modes.items():
        if key in default_slot_config and default_slot_config[key] != mode:
            raise ValueError(f"Conflicting {key}; configure it in unified_action_args")
        default_slot_config.pop(key, None)
    override_slot_config = source_override.pop("slot_config", {})
    default_action_sampling = default_config.pop("action_sampling", None)
    override_has_action_sampling = "action_sampling" in source_override
    override_action_sampling = source_override.pop("action_sampling", None)
    merged = _deep_merge_config(default_config, source_override)
    action_sampling = (
        override_action_sampling
        if override_has_action_sampling
        else default_action_sampling
    )
    if action_sampling is not None:
        merged["action_sampling"] = copy.deepcopy(action_sampling)

    default_slots = list(default_slot_config.pop("slots", []))
    override_slots = list(override_slot_config.pop("slots", []))
    slot_config = _deep_merge_config(default_slot_config, override_slot_config)
    slots = [copy.deepcopy(slot) for slot in default_slots]
    positions = {
        slot.get("name"): index
        for index, slot in enumerate(slots)
        if slot.get("name") is not None
    }
    for slot_override in override_slots:
        if not isinstance(slot_override, dict) or not slot_override.get("name"):
            raise ValueError("Every unified action slot override needs a name")
        name = slot_override["name"]
        if name in positions:
            slots[positions[name]] = _deep_merge_config(
                slots[positions[name]], slot_override
            )
        else:
            positions[name] = len(slots)
            slots.append(copy.deepcopy(slot_override))
    overrides_by_name = {slot["name"]: slot for slot in override_slots}
    defaults_by_name = {slot["name"]: slot for slot in default_slots}
    for slot in slots:
        normalization = slot.get("normalization", {})
        default_normalization = defaults_by_name.get(slot["name"], {}).get("normalization", {})
        if (isinstance(default_normalization, dict)
                and default_normalization.get("scope") == "embodiment"
                and (not isinstance(normalization, dict) or normalization.get("scope") != "embodiment")):
            raise ValueError(f"Source may not override embodiment scope for slot {slot['name']!r}")
        if isinstance(normalization, dict) and normalization.get("scope") == "embodiment":
            # An active embodiment slot must explicitly identify its population.
            # Missing/disabled slots need no group mapping in the inventory.
            active = any((slot.get(kind) or {}).get("key") for kind in ("proprio", "action"))
            if active and normalization.get("type", "none") != "none":
                source_norm = overrides_by_name.get(slot["name"], {}).get("normalization", {})
                group = source_norm.get("group") if isinstance(source_norm, dict) else None
                if not isinstance(group, str) or not group.strip():
                    raise ValueError(
                        f"Embodiment slot {slot['name']!r} requires a source normalization.group"
                    )
                normalization["group"] = group
        # Offset metadata belongs to the source entry; the training group owns
        # the switch. Store effective offsets in the statistics/checkpoint contract.
        slot.pop("tcp_offset_eef_m", None)
        side = slot["name"].split("_", 1)[0]
        if slot["name"] == f"{side}_arm_eef_xyz" and side in offsets:
            if any((slot.get(kind) or {}).get("key") for kind in ("proprio", "action")):
                slot["tcp_offset_eef_m"] = offsets[side]
    slot_config["slots"] = slots
    # Preserve the legacy camera/camera slot_config exactly, including its
    # statistics cache signature. Local modes must participate in that signature.
    if "wrist" in reference_modes.values():
        slot_config.update(reference_modes)
    if wrist_camera_relative:
        slot_config["wrist_camera_relative"] = True
    merged["slot_config"] = slot_config
    return merged


def _target_dims_for_field(field: str, arm: str) -> List[int]:
    if field not in ARM_ACTION_LAYOUT:
        raise ValueError(
            f"Unknown action field {field!r}. Available fields: {sorted(ARM_ACTION_LAYOUT)}"
        )
    if arm not in ARM_OFFSETS:
        raise ValueError(f"Unknown arm {arm!r}. Available arms: {sorted(ARM_OFFSETS)}")
    start, end = ARM_ACTION_LAYOUT[field]
    offset = ARM_OFFSETS[arm]
    return list(range(offset + start, offset + end))


class UnifiedActionSpace:
    """Map dataset-specific actions into the shared 2-arm 120-D action space.

    The mapper is intentionally config driven. Existing datasets can keep their
    native action tensor by leaving ``enabled`` false or omitting the config.
    """

    def __init__(
        self,
        enabled: bool = False,
        total_dim: int = 120,
        default_value: float = 0.0,
        arm: str = "right",
        source_layout: Optional[Dict[str, Any]] = None,
        source_to_unified: Optional[Any] = None,
        loss_dims: Optional[Any] = None,
        **_: Any,
    ):
        self.enabled = bool(enabled)
        self.total_dim = int(total_dim)
        self.default_value = float(default_value)
        self.arm = arm
        self.source_layout = source_layout or {}
        self.source_to_unified = source_to_unified or {}
        self.explicit_loss_dims = loss_dims

        self.mapping = self._build_mapping()
        if self.enabled and not self.mapping:
            raise ValueError(
                "Unified action space is enabled, but no source_layout or "
                "source_to_unified mapping was provided."
            )

        if loss_dims is None:
            self.loss_dims = sorted({target for _, target in self.mapping})
        else:
            self.loss_dims = sorted(set(_as_int_list(loss_dims)))
        self._validate_dims(self.loss_dims, "loss_dims")

    @classmethod
    def from_config(cls, config: Optional[Dict[str, Any]]) -> Optional["UnifiedActionSpace"]:
        if not config:
            return None
        return cls(**config)

    def _validate_dims(self, dims: Sequence[int], name: str) -> None:
        bad = [dim for dim in dims if dim < 0 or dim >= self.total_dim]
        if bad:
            raise ValueError(
                f"{name} contains dims outside [0, {self.total_dim}): {bad}"
            )

    def _build_mapping(self) -> List[Tuple[int, int]]:
        mapping: List[Tuple[int, int]] = []

        def add_source_layout(layout: Dict[str, Any], arm: str, prefix: str) -> None:
            for field, source_dims in layout.items():
                source = _as_int_list(source_dims)
                target = _target_dims_for_field(field, arm)
                if len(source) != len(target):
                    raise ValueError(
                        f"{prefix}.{field} has {len(source)} dims, but target "
                        f"{arm}.{field} requires {len(target)} dims."
                    )
                mapping.extend(zip(source, target))

        for field_or_arm, source_dims in self.source_layout.items():
            if field_or_arm in ARM_OFFSETS and isinstance(source_dims, dict):
                add_source_layout(source_dims, field_or_arm, f"source_layout.{field_or_arm}")
            else:
                add_source_layout({field_or_arm: source_dims}, self.arm, "source_layout")

        if isinstance(self.source_to_unified, dict):
            items = self.source_to_unified.items()
        else:
            items = self.source_to_unified
        for item in items:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                src, dst = item
            else:
                raise ValueError(
                    "source_to_unified must be a dict or a list of [source, target] pairs."
                )
            source_dims = _as_int_list(src)
            target_dims = _as_int_list(dst)
            if len(source_dims) != len(target_dims):
                raise ValueError(
                    "source_to_unified range pairs must have equal lengths, got "
                    f"{src!r} ({len(source_dims)}) and {dst!r} ({len(target_dims)})."
                )
            mapping.extend(zip(source_dims, target_dims))

        self._validate_dims([target for _, target in mapping], "target mapping")
        return mapping

    def transform(self, action: Any) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        action_tensor = torch.as_tensor(action, dtype=torch.float32)
        if action_tensor.ndim == 1:
            action_tensor = action_tensor.unsqueeze(0)
        if not self.enabled:
            return action_tensor, None

        if action_tensor.ndim != 2:
            raise ValueError(
                f"Action tensor must be 2-D [chunk, dim], got shape {tuple(action_tensor.shape)}"
            )

        output = torch.full(
            (action_tensor.shape[0], self.total_dim),
            self.default_value,
            dtype=action_tensor.dtype,
        )
        for source_dim, target_dim in self.mapping:
            if source_dim < 0 or source_dim >= action_tensor.shape[-1]:
                raise ValueError(
                    f"Source action dim {source_dim} is out of range for action "
                    f"shape {tuple(action_tensor.shape)}"
                )
            output[:, target_dim] = action_tensor[:, source_dim]

        loss_mask = torch.zeros_like(output, dtype=torch.float32)
        if self.loss_dims:
            loss_mask[:, self.loss_dims] = 1.0
        return output, loss_mask

    @property
    def source_dim(self) -> int:
        if not self.mapping:
            return 0
        return max(source for source, _ in self.mapping) + 1

    def project_to_source(
        self,
        unified_action: Any,
        source_dim: Optional[int] = None,
    ) -> torch.Tensor:
        """Project a unified action tensor back to dataset-native source dims."""
        action_tensor = torch.as_tensor(unified_action, dtype=torch.float32)
        if action_tensor.ndim == 1:
            action_tensor = action_tensor.unsqueeze(0)
        if not self.enabled:
            return action_tensor
        if action_tensor.ndim != 2:
            raise ValueError(
                f"Unified action tensor must be 2-D [chunk, dim], got shape {tuple(action_tensor.shape)}"
            )
        if action_tensor.shape[-1] != self.total_dim:
            raise ValueError(
                f"Expected unified action dim {self.total_dim}, got shape {tuple(action_tensor.shape)}"
            )
        output_dim = int(source_dim or self.source_dim)
        output = torch.zeros(
            (action_tensor.shape[0], output_dim),
            dtype=action_tensor.dtype,
            device=action_tensor.device,
        )
        for source_dim_i, target_dim in self.mapping:
            if source_dim_i >= output_dim:
                continue
            output[:, source_dim_i] = action_tensor[:, target_dim]
        return output


_STATISTICS_READERS = None
_STATISTICS_READER_FINALIZER = None
ACTION_DIAGNOSTICS_VERSION = 5

def minimum_real_action_steps(
    action_horizon: int, max_padding_fraction: float
) -> int:
    """Return required real steps, treating padding fraction 1 as one real step.

    A sampled action chunk always needs at least one real target. Therefore
    ``max_padding_fraction=1`` means "no padding cap", not an all-padding
    chunk. Whether the final base is legal also depends on the sampling step.
    """

    action_horizon = int(action_horizon)
    max_padding_fraction = float(max_padding_fraction)
    if action_horizon < 1:
        raise ValueError("action_horizon must be at least 1")
    if not 0.0 <= max_padding_fraction <= 1.0:
        raise ValueError("max_padding_fraction must be in [0, 1]")
    return max(
        1,
        int(np.ceil(action_horizon * (1.0 - max_padding_fraction))),
    )


def resolve_action_sampling(
    config: dict[str, Any] | None,
    *,
    source_fps: float | None = None,
) -> dict[str, Any]:
    """Resolve config-driven temporal sampling into a source-frame step.

    ``none`` is exactly the historical contiguous chunk. ``stride`` selects an
    integer number of source frames per action step. ``interpolate`` accepts a
    positive fractional step, or derives it from ``source_fps / target_fps``.
    All modes place action[t-1] at time 0 and action[t] at time 1; the first
    output is at time step. Only the episode start uses state[0] as action[-1].
    """

    config = dict(config or {})
    mode = str(config.pop("mode", "none")).strip().lower()
    if mode not in {"none", "stride", "interpolate"}:
        raise ValueError(
            "action_sampling.mode must be none, stride, or interpolate"
        )
    unknown = sorted(set(config) - {"step", "target_fps"})
    if unknown:
        raise ValueError(f"Unknown action_sampling fields: {unknown}")
    if mode == "none":
        if "target_fps" in config or (
            "step" in config and not np.isclose(float(config["step"]), 1.0)
        ):
            raise ValueError(
                "action_sampling mode=none cannot change step or target_fps"
            )
        return {"mode": "none", "step": 1.0}

    has_step = "step" in config
    has_target_fps = "target_fps" in config
    if has_step == has_target_fps:
        raise ValueError(
            f"action_sampling mode={mode} needs exactly one of step or target_fps"
        )
    if has_target_fps:
        target_fps = float(config["target_fps"])
        if not np.isfinite(target_fps) or target_fps <= 0:
            raise ValueError("action_sampling.target_fps must be positive and finite")
        if source_fps is None:
            raise ValueError(
                "action_sampling.target_fps requires the dataset source fps"
            )
        source_fps = float(source_fps)
        if not np.isfinite(source_fps) or source_fps <= 0:
            raise ValueError("Dataset source fps must be positive and finite")
        step = source_fps / target_fps
    else:
        step = float(config["step"])
    if not np.isfinite(step) or step <= 0:
        raise ValueError("action_sampling.step must be positive and finite")
    if mode == "stride":
        rounded = round(step)
        if rounded < 1 or not np.isclose(step, rounded):
            raise ValueError(
                "action_sampling mode=stride requires a positive integer step"
            )
        step = float(rounded)
    return {"mode": mode, "step": float(step)}


def action_sample_positions(
    length: int,
    *,
    base_index: int,
    action_horizon: int,
    action_sampling: dict[str, Any] | None = None,
    sampling_origin: str = ACTION_SAMPLING_ORIGIN,
) -> tuple[np.ndarray, np.ndarray]:
    """Return action-array positions t-1+(k+1)*step and real-step masks.

    Every segment uses adjacent actions, including action[t-1] -> action[t].
    Positions below zero use state[0] as the virtual action[-1]. All other
    segments use real actions; state[t] remains the proprio/delta reference.
    Readers of partial windows must include the preceding action for step<1.
    Offline legacy checkpoints may explicitly select the historical t+k*step grid.
    """

    length = int(length)
    if length < 1:
        raise ValueError("Cannot sample an empty action episode")
    sampling = resolve_action_sampling(action_sampling)
    if sampling_origin == LEGACY_ACTION_SAMPLING_ORIGIN:
        # Exact pre-versioning grid, including its original boundary tolerance.
        requested = int(base_index) + np.arange(action_horizon, dtype=np.float64) * float(sampling["step"])
        tolerance = 1e-9 * max(1.0, float(length))
        return np.clip(requested, 0.0, float(length - 1)), requested <= float(length - 1) + tolerance
    if sampling_origin != ACTION_SAMPLING_ORIGIN:
        raise ValueError(f"Unknown action sampling origin: {sampling_origin!r}")
    requested = int(base_index) - 1 + (
        np.arange(action_horizon, dtype=np.float64) + 1
    ) * float(sampling["step"])
    # Keep mathematically integral targets off the preceding interpolation bin.
    rounded = np.rint(requested)
    requested = np.where(np.isclose(requested, rounded, rtol=0, atol=1e-10), rounded, requested)
    tolerance = 1e-9 * max(1.0, float(length))
    valid = requested <= float(length - 1) + tolerance
    return np.clip(requested, -1.0, float(length - 1)), valid


def valid_action_base_count(
    episode_length: int,
    *,
    action_horizon: int,
    max_padding_fraction: float,
    action_sampling: dict[str, Any] | None = None,
    sampling_origin: str = ACTION_SAMPLING_ORIGIN,
) -> int:
    """Count legal integer base frames under the selected sampling contract."""

    episode_length = int(episode_length)
    if episode_length < 1:
        return 0
    sampling = resolve_action_sampling(action_sampling)
    minimum_real = minimum_real_action_steps(
        action_horizon, max_padding_fraction
    )
    if sampling_origin == LEGACY_ACTION_SAMPLING_ORIGIN:
        required_offset = (minimum_real - 1) * float(sampling["step"])
    elif sampling_origin == ACTION_SAMPLING_ORIGIN:
        required_offset = minimum_real * float(sampling["step"]) - 1
    else:
        raise ValueError(f"Unknown action sampling origin: {sampling_origin!r}")
    tolerance = 1e-9 * max(1.0, float(episode_length))
    max_base = int(np.floor(episode_length - 1 - required_offset + tolerance))
    return max(0, min(episode_length, max_base + 1))


def statistics_have_current_diagnostics(statistics: Any) -> bool:
    """Return whether an action-statistics payload has the current diagnostics.

    Audit-enabled preparation uses this to invalidate old ``action_stats.json``
    files automatically.  The diagnostics are deliberately versioned
    independently from the normalization schema because they are descriptive
    only and are never consumed by the model or normalizer.
    """

    if isinstance(statistics, (str, Path)):
        try:
            statistics = json.loads(Path(statistics).read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return False
    if not isinstance(statistics, dict):
        return False
    if not isinstance(statistics.get("groups"), dict):
        return False
    diagnostics = statistics.get("diagnostics")
    if not isinstance(diagnostics, dict):
        return False
    return all(
        isinstance(diagnostics.get(name), dict)
        and diagnostics[name].get("version") == ACTION_DIAGNOSTICS_VERSION
        and isinstance(diagnostics[name].get("datasets"), dict)
        for name in ("adjacent_step_gap", "magnitude_by_horizon")
    )


def statistics_match_action_config(
    statistics: Any,
    *,
    action_horizon: int,
    max_padding_fraction: float,
    slot_config: dict[str, Any],
    source_slot_configs: dict[str, Any] | None = None,
    source_action_samplings: dict[str, Any] | None = None,
    source_excluded_episode_ids: dict[str, Any] | None = None,
    require_diagnostics: bool = True,
    statistics_sampling: dict[str, Any] | None = None,
    sampling_origin: str = ACTION_SAMPLING_ORIGIN,
) -> bool:
    """Match normalization config and, when requested, the diagnostic version."""

    if isinstance(statistics, (str, Path)):
        try:
            statistics = json.loads(Path(statistics).read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return False
    if require_diagnostics:
        if not statistics_have_current_diagnostics(statistics):
            return False
    elif (
        not isinstance(statistics, dict)
        or statistics.get("version") != 1
        or statistics.get("normalization") != "q01_q99_to_minus_one_one_unclipped"
        or not isinstance(statistics.get("groups"), dict)
    ):
        return False
    samplings = source_action_samplings or statistics.get("source_action_samplings", {})
    if sampling_origin == LEGACY_ACTION_SAMPLING_ORIGIN:
        try:
            if checkpoint_action_sampling_origin(statistics) != sampling_origin:
                return False
        except ValueError:
            return False
    elif sampling_origin != ACTION_SAMPLING_ORIGIN:
        return False
    elif any(float(value.get("step", 1.0)) != 1.0 for value in samplings.values()) and (
        not statistics_support_current_sampling(statistics)
    ):
        return False
    # An explicit scan policy requests measured quantiles, not a transferred
    # normalizer assembled from different historical populations.
    if statistics.get("normalization_transfer") is not None and statistics_sampling is not None:
        return False
    if not statistics_sampling_matches(statistics, statistics_sampling):
        return False
    try:
        sampling_matches = (
            int(statistics.get("action_horizon", -1)) == int(action_horizon)
            and np.isclose(
                float(statistics.get("max_padding_fraction", -1.0)),
                float(max_padding_fraction),
            )
        )
    except (AttributeError, TypeError, ValueError):
        return False
    if not sampling_matches or statistics.get("slot_config") != slot_config:
        return False
    if _uses_wrist_actions(slot_config) and (
        statistics.get("wrist_hand_xyz_representation") != WRIST_HAND_XYZ_REPRESENTATION
    ):
        return False
    if source_slot_configs is not None and (
        statistics.get("source_slot_configs") != source_slot_configs
    ):
        return False
    dataset_scoped = any(
        isinstance(slot.get("normalization"), dict)
        and slot["normalization"].get("scope", "global") == "dataset"
        for slot in representation_slots(slot_config)
    )
    if dataset_scoped:
        dataset_groups = statistics.get("dataset_groups")
        if not isinstance(dataset_groups, dict):
            return False
        if source_slot_configs is not None:
            for dataset_name, source_config in source_slot_configs.items():
                required_groups = {
                    slot["normalization"]["group"]
                    for slot in representation_slots(source_config)
                    if isinstance(slot.get("normalization"), dict)
                    and slot["normalization"].get("scope", "global")
                    == "dataset"
                    and all(
                        slot.get(kind, {}).get("key")
                        for kind in ("proprio", "action")
                    )
                }
                current_groups = dataset_groups.get(dataset_name, {})
                if not isinstance(current_groups, dict) or not required_groups.issubset(
                    current_groups
                ):
                    return False
    # Every active source must have its own declared embodiment population.
    # Do not accept a same-named dataset/global group as a substitute.
    for source_config in (source_slot_configs or {"default": slot_config}).values():
        for slot in representation_slots(source_config):
            normalization = slot.get("normalization", {})
            if (not isinstance(normalization, dict)
                    or normalization.get("scope") != "embodiment"
                    or normalization.get("type", "none") == "none"
                    or not all((slot.get(kind) or {}).get("key") for kind in ("proprio", "action"))):
                continue
            groups = statistics.get("embodiment_groups", {})
            group = groups.get(normalization.get("group")) if isinstance(groups, dict) else None
            if not isinstance(group, dict):
                return False
            components = _as_int_list(normalization.get("components", list(range(len(_as_int_list(slot["target"]))))))
            try:
                lo = np.asarray(group["q01"], dtype=float)[components]
                hi = np.asarray(group["q99"], dtype=float)[components]
                counts = np.asarray(group["count"], dtype=float)[components]
                if not (np.isfinite(lo).all() and np.isfinite(hi).all()
                        and np.isfinite(counts).all() and np.all(lo <= hi) and np.all(counts > 0)):
                    return False
            except (KeyError, TypeError, ValueError, IndexError):
                return False
    if source_action_samplings is not None and (
        statistics.get("source_action_samplings") != source_action_samplings
    ):
        return False
    return source_excluded_episode_ids is None or (
        statistics.get("source_excluded_episode_ids", {})
        == source_excluded_episode_ids
    )


def _normalize_rows(values: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return values / np.clip(np.linalg.norm(values, axis=-1, keepdims=True), eps, None)


def matrix9_to_rot6d(values: np.ndarray) -> np.ndarray:
    """Encode row-major 3x3 rotations as the first two matrix rows."""
    values = np.asarray(values)
    matrices = values if values.shape[-2:] == (3, 3) else values.reshape(*values.shape[:-1], 3, 3)
    return matrices[..., :2, :].reshape(*matrices.shape[:-2], 6).astype(np.float32)


def rot6d_to_matrix(values: np.ndarray) -> np.ndarray:
    """Decode the repository's row-wise 6D rotation representation to SO(3)."""
    values = np.asarray(values, dtype=np.float32)
    rows = values.reshape(*values.shape[:-1], 2, 3)
    first = _normalize_rows(rows[..., 0, :])
    second = rows[..., 1, :] - np.sum(
        rows[..., 1, :] * first, axis=-1, keepdims=True
    ) * first
    second = _normalize_rows(second)
    third = np.cross(first, second)
    return np.stack((first, second, third), axis=-2).astype(np.float32)


def _rotation_geodesic_degrees(
    values: np.ndarray, reference: np.ndarray | None = None
) -> np.ndarray:
    """Measure Rot6D rotations from identity or matching reference rotations."""

    rotations = np.asarray(rot6d_to_matrix(values), dtype=np.float64)
    if reference is None:
        relative = rotations
    else:
        reference_rotations = np.asarray(rot6d_to_matrix(reference), dtype=np.float64)
        relative = rotations @ np.swapaxes(reference_rotations, -1, -2)
    cosine = np.clip(
        (np.trace(relative, axis1=-2, axis2=-1) - 1.0) * 0.5,
        -1.0,
        1.0,
    )
    return np.rad2deg(np.arccos(cosine)).astype(np.float32)


def project_to_rotation(values: np.ndarray) -> np.ndarray:
    """Project noisy 3x3 annotations to SO(3) before taking relative poses."""
    original = np.asarray(values)
    output_shape = original.shape if original.shape[-2:] == (3, 3) else (*original.shape[:-1], 3, 3)
    matrices = np.asarray(values, dtype=np.float64).reshape(-1, 3, 3)
    u, _, vh = np.linalg.svd(matrices)
    rotations = u @ vh
    negative = np.linalg.det(rotations) < 0
    if np.any(negative):
        u[negative, :, -1] *= -1
        rotations[negative] = u[negative] @ vh[negative]
    return rotations.reshape(output_shape)


def _rotation_matrices_to_quaternions(values: np.ndarray) -> np.ndarray:
    """Convert SO(3) matrices to normalized scalar-first quaternions."""

    matrices = np.asarray(values, dtype=np.float64).reshape(-1, 3, 3)
    quaternions = np.empty((len(matrices), 4), dtype=np.float64)
    trace = np.trace(matrices, axis1=1, axis2=2)
    positive = trace > 0.0
    if np.any(positive):
        scale = 2.0 * np.sqrt(np.maximum(trace[positive] + 1.0, 0.0))
        current = matrices[positive]
        quaternions[positive, 0] = 0.25 * scale
        quaternions[positive, 1] = (current[:, 2, 1] - current[:, 1, 2]) / scale
        quaternions[positive, 2] = (current[:, 0, 2] - current[:, 2, 0]) / scale
        quaternions[positive, 3] = (current[:, 1, 0] - current[:, 0, 1]) / scale

    remaining = ~positive
    diagonal = np.diagonal(matrices, axis1=1, axis2=2)
    largest = np.argmax(diagonal, axis=1)
    for axis in range(3):
        mask = remaining & (largest == axis)
        if not np.any(mask):
            continue
        current = matrices[mask]
        j = (axis + 1) % 3
        k = (axis + 2) % 3
        scale = 2.0 * np.sqrt(
            np.maximum(
                1.0 + current[:, axis, axis] - current[:, j, j] - current[:, k, k],
                0.0,
            )
        )
        quaternions[mask, axis + 1] = 0.25 * scale
        quaternions[mask, 0] = (current[:, k, j] - current[:, j, k]) / scale
        quaternions[mask, j + 1] = (
            current[:, j, axis] + current[:, axis, j]
        ) / scale
        quaternions[mask, k + 1] = (
            current[:, k, axis] + current[:, axis, k]
        ) / scale
    return _normalize_rows(quaternions)


def _quaternions_to_rotation_matrices(values: np.ndarray) -> np.ndarray:
    quaternions = _normalize_rows(np.asarray(values, dtype=np.float64))
    w, x, y, z = np.moveaxis(quaternions, -1, 0)
    output = np.empty((*quaternions.shape[:-1], 3, 3), dtype=np.float64)
    output[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    output[..., 0, 1] = 2.0 * (x * y - z * w)
    output[..., 0, 2] = 2.0 * (x * z + y * w)
    output[..., 1, 0] = 2.0 * (x * y + z * w)
    output[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    output[..., 1, 2] = 2.0 * (y * z - x * w)
    output[..., 2, 0] = 2.0 * (x * z - y * w)
    output[..., 2, 1] = 2.0 * (y * z + x * w)
    output[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return output


def interpolate_rotation_matrices(
    start: np.ndarray,
    end: np.ndarray,
    fraction: np.ndarray,
) -> np.ndarray:
    """Shortest-path batched SLERP between row-major rotation matrices."""

    start = project_to_rotation(start)
    end = project_to_rotation(end)
    output_shape = start.shape
    first = _rotation_matrices_to_quaternions(start)
    second = _rotation_matrices_to_quaternions(end)
    fraction = np.asarray(fraction, dtype=np.float64).reshape(-1, 1)
    dot = np.sum(first * second, axis=-1, keepdims=True)
    second = np.where(dot < 0.0, -second, second)
    dot = np.clip(np.abs(dot), 0.0, 1.0)

    close = dot > 0.9995
    theta = np.arccos(dot)
    denominator = np.sin(theta)
    safe_denominator = np.where(close, 1.0, denominator)
    first_weight = np.sin((1.0 - fraction) * theta) / safe_denominator
    second_weight = np.sin(fraction * theta) / safe_denominator
    spherical = first_weight * first + second_weight * second
    linear = (1.0 - fraction) * first + fraction * second
    quaternions = _normalize_rows(np.where(close, linear, spherical))
    return _quaternions_to_rotation_matrices(quaternions).reshape(output_shape)


def _read_source(frame, source: dict[str, Any], *, allow_missing: bool) -> np.ndarray | None:
    key = source["key"]
    if key not in frame:
        if allow_missing or not source.get("required", True):
            return None
        raise KeyError(f"Missing configured action-space column {key!r}")
    column = frame[key]
    values = column if isinstance(column, np.ndarray) else np.stack(column.to_numpy())
    indices = _as_int_list(source.get("indices"))
    if indices:
        values = values[..., indices]
    return np.asarray(values, dtype=np.float32)


def checkpoint_tcp_offsets(unified_args, source, dataset_name, statistics):
    """Recover a checkpoint's EEF-local offsets, never today's dataset defaults.

    Without an explicit switch, only saved per-source slots can establish that
    TCP was used. Old checkpoints keep the original EEF origin. Statistics
    record resolved per-source slots, including an intentionally absent/zero
    offset; these take precedence over deployment/case metadata.
    """
    saved = (statistics.get("source_slot_configs") or {}).get(str(dataset_name))
    if not unified_args.get("use_tcp_offset", saved is not None):
        return None
    if saved is not None:
        slots = {slot["name"]: slot for slot in saved.get("slots", [])}
        return {
            side: slots[f"{side}_arm_eef_xyz"]["tcp_offset_eef_m"]
            for side in ("left", "right")
            if "tcp_offset_eef_m" in slots.get(f"{side}_arm_eef_xyz", {})
        }
    return source.get("tcp_offset_eef_m")


def tcp_to_eef_xyz(xyz, rotations, xyz_slot):
    """Restore the native EEF origin from absolute TCP poses in the SAME frame.

    Apply after temporal interpolation, using the interpolated orientation.
    This affects EEF/controller or mesh poses only, never fingertip points.
    """
    offset = xyz_slot.get("tcp_offset_eef_m")
    if offset is None:
        return np.asarray(xyz)
    return np.asarray(xyz) - np.asarray(rotations) @ np.asarray(offset)


def eef_slot_to_camera(
    values, slot, camera_proprio, slots_by_name, *, action_eef_reference_frame="camera",
    wrist_camera_relative=False, wrist_extrinsics=None,
):
    """Restore one physical EEF/fingertip slot in the current camera reference.

    ``values`` is denormalized, shaped (..., horizon, slot_dim); proprio is
    unnormalized CAMERA proprio shaped (..., total_dim), regardless of the
    model's proprio mode. Each arm uses its own current orientation, frozen
    over the chunk. When ``wrist_camera_relative`` is True, wrist-mode slots
    are first rotated back from the frozen chunk-start wrist camera frame into
    TCP axes using ``wrist_extrinsics[side]`` (4x4 ``T_camera_tcp`` or 3x3 ``R``).
    Wrist hand XYZ actions are absolute local points, so their
    origin is the current EEF, not the current fingertip. XYZ outputs are
    absolute points; rotations remain row-6D.
    Non-EEF slots are returned unchanged. No inverse normalization or clipping
    is performed here.
    """
    mode = _eef_reference_mode(slot.get("_action_reference_frame", action_eef_reference_frame), "action_eef_reference_frame")
    side = UnifiedSlotCodec._eef_side(slot)
    values = np.asarray(values)
    if side is None:
        return values
    wrist_rot = None
    if mode == "wrist" and wrist_camera_relative:
        mount = (wrist_extrinsics or {}).get(side)
        if mount is None:
            raise ValueError(
                f"wrist_camera_relative=True requires wrist_extrinsics[{side!r}] "
                f"to reconstruct slot {slot.get('name')!r}"
            )
        mount_arr = np.asarray(mount, dtype=np.float64)
        if mount_arr.shape[-2:] == (4, 4):
            wrist_rot = mount_arr[..., :3, :3]
        elif mount_arr.shape[-2:] == (3, 3):
            wrist_rot = mount_arr
        else:
            raise ValueError(f"Expected 4x4 or 3x3 wrist extrinsic for {side!r}, got {mount_arr.shape}")
    proprio = np.asarray(camera_proprio)
    target = _as_int_list(slot.get("source_target", slot["target"]))
    relation = slot.get("relation", "delta")
    if relation == "rotation_delta":
        current = rot6d_to_matrix(proprio[..., target])[..., None, :, :]
        delta = rot6d_to_matrix(values)
        if wrist_rot is not None:
            r_cam = wrist_rot[..., None, :, :] if wrist_rot.ndim < delta.ndim else wrist_rot
            delta = np.swapaxes(r_cam, -1, -2) @ delta @ r_cam
        absolute = current @ delta if mode == "wrist" else delta @ current
        return matrix9_to_rot6d(absolute)
    if relation == "delta":
        if mode == "wrist":
            if wrist_rot is not None:
                values = values @ wrist_rot
            anchor = slots_by_name[f"{side}_arm_eef_rot6d"]
            rotation = rot6d_to_matrix(proprio[..., _as_int_list(anchor["target"])])
            values = values @ np.swapaxes(rotation, -1, -2)
            if UnifiedSlotCodec._is_hand_xyz(slot):
                target = _as_int_list(slots_by_name[f"{side}_arm_eef_xyz"]["target"])
        return values + proprio[..., None, target]
    return values


class UnifiedSlotCodec:
    """Build aligned proprio and unified actions from config-defined slots."""

    def __init__(
        self,
        *,
        total_dim: int,
        slots: list[dict[str, Any]],
        default_value: float = 0.0,
        statistics: dict[str, Any] | None = None,
        eps: float = 1e-6,
        action_eef_reference_frame: str | None = None,
        proprio_eef_reference_frame: str | None = None,
        proprio_dim: int | None = None,
        representations: dict | None = None,
        sampling_origin: str = ACTION_SAMPLING_ORIGIN,
        wrist_camera_relative: bool = False,
    ):
        # Fresh training uses current labels. Full resumes and offline loading
        # may explicitly retain the frozen checkpoint sampling contract.
        if sampling_origin not in (ACTION_SAMPLING_ORIGIN, LEGACY_ACTION_SAMPLING_ORIGIN):
            raise ValueError(f"Unknown action sampling origin: {sampling_origin!r}")
        if (sampling_origin == LEGACY_ACTION_SAMPLING_ORIGIN and statistics
                and checkpoint_action_sampling_origin(statistics) != sampling_origin):
            raise ValueError("Current checkpoint statistics cannot use the legacy sampler")
        if not isinstance(wrist_camera_relative, bool):
            raise ValueError("wrist_camera_relative must be a boolean")
        self.wrist_camera_relative = wrist_camera_relative
        self.action_sampling_origin = sampling_origin
        self.total_dim = int(total_dim)
        self.proprio_dim = self.total_dim if proprio_dim is None else int(proprio_dim)
        if self.total_dim <= 0 or self.proprio_dim <= 0:
            raise ValueError("Action/proprio dimensions must be positive")
        self.default_value = float(default_value)
        self.logical_slots = copy.deepcopy(slots)
        config = {"total_dim": self.total_dim, "slots": slots}
        if representations is not None:
            config["representations"] = representations
        self._new_representations = _has_representations(config)
        if self._new_representations and any(mode is not None for mode in (
            action_eef_reference_frame, proprio_eef_reference_frame
        )):
            raise ValueError("Do not mix representations with legacy EEF reference keys")
        defaults = representations or {}
        _validate_representations(defaults)
        if action_eef_reference_frame is None:
            action_eef_reference_frame = next(iter(defaults.get("action", {"camera": {}})))
        if proprio_eef_reference_frame is None:
            proprio_eef_reference_frame = next(iter(defaults.get("proprio", {"camera": {}})))
        if not self._new_representations:
            config.update(action_eef_reference_frame=action_eef_reference_frame,
                          proprio_eef_reference_frame=proprio_eef_reference_frame)
        self.slots = representation_slots(config, "action")
        self.proprio_slots = representation_slots(config, "proprio")
        self.statistics = statistics or {}
        self.eps = float(eps)
        self.action_eef_reference_frame = _eef_reference_mode(
            action_eef_reference_frame, "action_eef_reference_frame"
        )
        self.proprio_eef_reference_frame = _eef_reference_mode(
            proprio_eef_reference_frame, "proprio_eef_reference_frame"
        )
        self._wrist_enabled = any(
            slot.get(f"_{role}_reference_frame", getattr(self, f"{role}_eef_reference_frame")) == "wrist"
            for role, outputs in (("action", self.slots), ("proprio", self.proprio_slots))
            for slot in outputs if self._eef_side(slot) is not None
        )
        if self.statistics:
            saved_config = self.statistics.get("slot_config", {})
            if self._new_representations or _has_representations(saved_config):
                saved_source_config = self.statistics.get("_selected_source_slot_config", saved_config)
                for role, outputs in (("action", self.slots), ("proprio", self.proprio_slots)):
                    def contract(items, kind):
                        return [(v["name"], v["target"], v.get(f"_{kind}_reference_frame", "camera"),
                                 v.get("normalization", "none")) for v in items]
                    if contract(outputs, role) != contract(representation_slots(saved_source_config, role), role):
                        raise ValueError("Statistics representation layout does not match codec; recompute statistics")
                if (int(saved_config["total_dim"]) != self.total_dim or
                    int(saved_config.get("proprio_dim", saved_config["total_dim"])) != self.proprio_dim):
                    raise ValueError("Statistics action/proprio dimensions do not match codec")
            for key in (() if self._new_representations else EEF_REFERENCE_OPTIONS):
                saved_mode = saved_config.get(key, "camera")
                if saved_mode != getattr(self, key):
                    raise ValueError(
                        f"Statistics {key}={saved_mode!r} does not match "
                        f"codec {getattr(self, key)!r}; recompute action statistics"
                    )
            if _uses_wrist_actions(config) and (
                self.statistics.get("wrist_hand_xyz_representation") != WRIST_HAND_XYZ_REPRESENTATION
            ):
                raise ValueError(
                    "Wrist hand XYZ now uses absolute local targets; recompute action statistics "
                    "for new training. Older hand-delta checkpoints require their original codec."
                )
            if bool(saved_config.get("wrist_camera_relative", False)) != self.wrist_camera_relative:
                raise ValueError(
                    f"Statistics wrist_camera_relative={bool(saved_config.get('wrist_camera_relative', False))!r} "
                    f"does not match codec {self.wrist_camera_relative!r}; recompute action statistics"
                )
            saved_source = self.statistics.get("_selected_source_slot_config", saved_config)
            saved_offsets = {slot["name"]: slot["tcp_offset_eef_m"]
                             for slot in saved_source.get("slots", []) if "tcp_offset_eef_m" in slot}
            for slot in slots:
                if slot.get("tcp_offset_eef_m") != saved_offsets.get(slot["name"]):
                    raise ValueError("Statistics TCP offsets do not match the codec; recompute action statistics")
        self._validate()
        self._validate(self.proprio_slots, self.proprio_dim)
        self._slots_by_name = {slot["name"]: slot for slot in self.logical_slots}
        # A shared reference cancels from wrist coordinates. Only use this
        # shortcut when the slot and both EEF anchors share that reference;
        # mixed source frames must still meet in the camera frame first.
        for slot in slots:
            if "tcp_offset_eef_m" not in slot:
                continue
            offset = np.asarray(slot["tcp_offset_eef_m"], dtype=np.float32)
            side = slot["name"].split("_", 1)[0]
            if (side not in ARM_OFFSETS or slot["name"] != f"{side}_arm_eef_xyz"
                    or offset.shape != (3,) or not np.isfinite(offset).all()):
                raise ValueError("TCP offsets require an arm EEF XYZ slot and a finite XYZ vector")
            rotation = self._slots_by_name.get(f"{side}_arm_eef_rot6d")
            if not rotation or rotation.get("reference_transform_key") != slot.get("reference_transform_key"):
                raise ValueError(f"TCP offset for {side} requires XYZ/rotation in the same source frame")
        self._source_wrist_slots = set()
        if self._wrist_enabled:
            for slot in slots:
                side = self._eef_side(slot)
                if side is None or not slot.get("reference_transform_key"):
                    continue
                anchors = [self._slots_by_name.get(f"{side}_arm_eef_{suffix}")
                           for suffix in ("xyz", "rot6d")]
                if all(anchor is not None and anchor.get("reference_transform_key")
                       == slot["reference_transform_key"] for anchor in anchors):
                    self._source_wrist_slots.add(slot["name"])

    def _validate(self, slots=None, total_dim=None) -> None:
        occupied: dict[int, str] = {}
        names = set()
        total_dim = self.total_dim if total_dim is None else total_dim
        for slot in self.slots if slots is None else slots:
            name = slot.get("name")
            if not name:
                raise ValueError("Every unified slot needs a non-empty name")
            if name in names:
                raise ValueError(f"Duplicate unified slot name {name!r}")
            names.add(name)
            target = _as_int_list(slot.get("target"))
            if not target:
                raise ValueError(f"Slot {name!r} has no target dimensions")
            for dim in target:
                if not 0 <= dim < total_dim:
                    raise ValueError(f"Slot {name!r} target dim {dim} is out of range")
                if dim in occupied:
                    raise ValueError(
                        f"Slots {occupied[dim]!r} and {name!r} overlap at dim {dim}"
                    )
                occupied[dim] = name
            relation = slot.get("relation", "delta")
            if relation not in {"delta", "rotation_delta", "identity"}:
                raise ValueError(f"Unsupported relation {relation!r} in slot {name!r}")
            expected = 6 if relation == "rotation_delta" else len(target)
            if len(target) != expected:
                raise ValueError(
                    f"Slot {name!r} relation {relation!r} produces {expected} dims, "
                    f"but target has {len(target)}"
                )
            normalization = slot.get("normalization", "none")
            if isinstance(normalization, str):
                normalization = {"type": normalization}
            input_type = slot.get("input_type", "values")
            if input_type not in {"values", "camera_extrinsic"}:
                raise ValueError(f"Unsupported slot input_type {input_type!r}")
            if input_type == "camera_extrinsic":
                if not (
                    (relation == "delta" and len(target) == 3)
                    or relation == "rotation_delta"
                ):
                    raise ValueError("camera_extrinsic requires XYZ delta or rotation_delta")
                if slot.get("reference_transform_key"):
                    raise ValueError("camera_extrinsic already defines its current camera reference")
                if normalization.get("apply_to_proprio", False):
                    raise ValueError("camera_extrinsic proprio must remain the identity transform")
                if slot.get("action_interpolation", "auto") not in {"auto", "linear"}:
                    raise ValueError("camera_extrinsic requires linear XYZ / SLERP interpolation")
                offset = slot.get("action_frame_offset", 0)
                if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
                    raise ValueError("camera_extrinsic action_frame_offset must be a nonnegative integer")
                if slot.get("encoding", "identity") != "identity":
                    raise ValueError("camera_extrinsic requires identity slot encoding")
                for kind in ("proprio", "action"):
                    source = slot.get(kind) or {}
                    if source.get("indices") is not None or source.get("encoding", "identity") != "identity":
                        raise ValueError("camera_extrinsic sources must contain complete 4x4 matrices")
            elif slot.get("action_frame_offset", 0):
                raise ValueError("action_frame_offset is only supported for camera_extrinsic")
            reference_key = slot.get("reference_transform_key")
            if reference_key is not None:
                if not isinstance(reference_key, str) or not reference_key:
                    raise ValueError(f"Slot {name!r} needs a non-empty reference_transform_key")
                if not (relation == "rotation_delta" or (relation == "delta" and len(target) == 3)):
                    raise ValueError(f"Slot {name!r} reference transform requires XYZ delta or rotation_delta")
                if normalization.get("aggregation", "chunks") == "frames":
                    raise ValueError(f"Slot {name!r} reference transform requires chunk-based statistics")
            if normalization.get("type", "none") not in {"none", "q01_q99"}:
                raise ValueError(f"Unsupported normalization in slot {name!r}")
            if normalization.get("scope", "global") not in {"global", "dataset", "embodiment"}:
                raise ValueError(
                    f"Unsupported normalization scope in slot {name!r}"
                )
            if not isinstance(normalization.get("apply_to_proprio", False), bool):
                raise ValueError(
                    f"Slot {name!r} normalization.apply_to_proprio must be a boolean"
                )
            aggregation = normalization.get("aggregation", "chunks")
            if aggregation not in {"chunks", "frames"}:
                raise ValueError(
                    f"Unsupported normalization aggregation in slot {name!r}"
                )
            if aggregation == "frames" and relation != "identity":
                raise ValueError(
                    f"Slot {name!r} can aggregate normalization by frame only "
                    "with relation='identity'"
                )
            if normalization.get("type") == "q01_q99" and not normalization.get("group"):
                raise ValueError(f"Normalized slot {name!r} needs normalization.group")
            clip = slot.get("clip")
            if clip is not None:
                if not isinstance(clip, (list, tuple)) or len(clip) != 2:
                    raise ValueError(
                        f"Slot {name!r} clip must be [minimum, maximum]"
                    )
                clip_min, clip_max = (float(value) for value in clip)
                if (
                    not np.isfinite([clip_min, clip_max]).all()
                    or clip_min > clip_max
                ):
                    raise ValueError(
                        f"Slot {name!r} clip bounds must be finite and ordered"
                    )
            action_interpolation = slot.get("action_interpolation", "auto")
            if action_interpolation not in {"auto", "linear", "nearest", "previous"}:
                raise ValueError(
                    f"Unsupported action_interpolation {action_interpolation!r} "
                    f"in slot {name!r}"
                )
            if relation == "rotation_delta" and action_interpolation not in {
                "auto",
                "linear",
            }:
                raise ValueError(
                    f"Rotation slot {name!r} must use auto/linear SO(3) interpolation"
                )
            encoding = slot.get("encoding", "identity")
            if isinstance(encoding, str):
                encoding = {"type": encoding}
            encoding_type = encoding.get("type", "identity")
            if encoding_type not in {"identity", "pixel_uv_to_minus_one_one"}:
                raise ValueError(
                    f"Unsupported shared encoding {encoding_type!r} in slot {name!r}"
                )
            if encoding_type == "pixel_uv_to_minus_one_one":
                image_size = encoding.get("image_size")
                if not isinstance(image_size, (list, tuple)) or len(image_size) != 2:
                    raise ValueError(
                        f"Slot {name!r} pixel UV encoding needs image_size [width, height]"
                    )
                width, height = (float(value) for value in image_size)
                if not np.isfinite([width, height]).all() or width <= 0 or height <= 0:
                    raise ValueError(
                        f"Slot {name!r} pixel UV encoding image_size must be positive"
                    )
                components = _as_int_list(encoding.get("components", [0, 1]))
                if (
                    len(components) != 2
                    or len(set(components)) != 2
                    or any(component < 0 or component >= len(target) for component in components)
                ):
                    raise ValueError(
                        f"Slot {name!r} pixel UV encoding needs two distinct in-range components"
                    )
                if "clip" in encoding and not isinstance(encoding["clip"], bool):
                    raise ValueError(
                        f"Slot {name!r} pixel UV encoding clip must be a boolean"
                    )
            for kind in ("proprio", "action"):
                source = slot.get(kind)
                if source is None:
                    continue
                if (
                    source.get("required", True)
                    and not source.get("key")
                    and not slot.get("allow_missing", False)
                ):
                    raise ValueError(
                        f"Slot {name!r} requires a source-level {kind}.key override"
                    )

    def materialize_columns(self, frame) -> dict[str, np.ndarray]:
        """Stack configured object columns once per episode, not once per chunk."""
        columns = {}
        for slot in self.logical_slots:
            for kind in ("proprio", "action"):
                source = slot.get(kind)
                if not source or source["key"] in columns:
                    continue
                key = source["key"]
                if key not in frame:
                    if slot.get("allow_missing", False) or not source.get("required", True):
                        continue
                    raise KeyError(f"Missing configured action-space column {key!r}")
                column = frame[key]
                columns[key] = (
                    column if isinstance(column, np.ndarray) else np.stack(column.to_numpy())
                )
            key = slot.get("reference_transform_key")
            if key and key not in columns:
                if key not in frame:
                    raise KeyError(f"Missing reference transform column {key!r}")
                column = frame[key]
                columns[key] = (
                    column if isinstance(column, np.ndarray) else np.stack(column.to_numpy())
                )
        for side in ("right", "left"):
            wkey = f"__wrist_extrinsic__.{side}"
            if wkey in frame and wkey not in columns:
                column = frame[wkey]
                columns[wkey] = (
                    column if isinstance(column, np.ndarray) else np.stack(column.to_numpy())
                )
        return columns

    @staticmethod
    def _frame_length(frame) -> int:
        if isinstance(frame, dict):
            if not frame:
                return 0
            return len(next(iter(frame.values())))
        return len(frame)

    @staticmethod
    def _encode(values: np.ndarray, source: dict[str, Any]) -> np.ndarray:
        encoding = source.get("encoding", "identity")
        if encoding == "identity":
            return np.asarray(values, dtype=np.float32)
        if encoding == "matrix9_to_rot6d":
            rotations = (
                project_to_rotation(values)
                if source.get("project_to_so3", False)
                else np.asarray(values).reshape(*np.asarray(values).shape[:-1], 3, 3)
            )
            return matrix9_to_rot6d(rotations)
        raise ValueError(f"Unsupported slot source encoding {encoding!r}")

    @staticmethod
    def _encode_slot(values: np.ndarray, slot: dict[str, Any]) -> np.ndarray:
        """Apply one shared encoding to state and action values.

        Source encodings describe a dataset column (for example, converting a
        3x3 rotation to 6D). This slot-level encoding instead defines the model
        coordinate system and is deliberately applied to both proprio and
        action so their coordinates cannot drift apart.
        """

        encoding = slot.get("encoding", "identity")
        if isinstance(encoding, str):
            encoding = {"type": encoding}
        encoding_type = encoding.get("type", "identity")
        output = np.asarray(values, dtype=np.float32).copy()
        if encoding_type == "identity":
            return output
        if encoding_type == "pixel_uv_to_minus_one_one":
            width, height = (float(value) for value in encoding["image_size"])
            u_component, v_component = _as_int_list(
                encoding.get("components", [0, 1])
            )
            output[..., u_component] = 2.0 * output[..., u_component] / width - 1.0
            output[..., v_component] = 2.0 * output[..., v_component] / height - 1.0
            if encoding.get("clip", True):
                output[..., [u_component, v_component]] = np.clip(
                    output[..., [u_component, v_component]], -1.0, 1.0
                )
            return output
        raise ValueError(f"Unsupported shared slot encoding {encoding_type!r}")

    @staticmethod
    def _normalization(slot: dict[str, Any]) -> dict[str, Any]:
        value = slot.get("normalization", "none")
        return {"type": value} if isinstance(value, str) else value

    @staticmethod
    def _clip_slot(values: np.ndarray, slot: dict[str, Any]) -> np.ndarray:
        bounds = slot.get("clip")
        output = np.asarray(values, dtype=np.float32)
        if bounds is None:
            return output
        return np.clip(output, float(bounds[0]), float(bounds[1])).astype(
            np.float32, copy=False
        )

    def _components(self, slot: dict[str, Any]) -> list[int]:
        target = _as_int_list(slot["target"])
        normalization = self._normalization(slot)
        components = normalization.get("components", list(range(len(target))))
        components = _as_int_list(components)
        if len(components) != len(target):
            raise ValueError(
                f"Slot {slot['name']!r} normalization.components must match target length"
            )
        return components

    @staticmethod
    def _interpolation_indices(
        positions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lower = np.floor(positions).astype(np.int64)
        upper = np.ceil(positions).astype(np.int64)
        fraction = (positions - lower).astype(np.float32)
        return lower, upper, fraction

    @classmethod
    def _action_endpoints(cls, action_all, positions):
        """Return real action rows; flag the episode-start virtual endpoint."""
        initial = positions < 0
        lower, upper, fraction = cls._interpolation_indices(np.maximum(positions, 0))
        fraction[initial] = positions[initial] + 1.0
        return action_all[lower], action_all[upper], fraction, initial

    def _sample_nonrotation_action(
        self,
        action_all: np.ndarray,
        action_source: dict[str, Any],
        slot: dict[str, Any],
        positions: np.ndarray,
        action_sampling: dict[str, Any],
        *,
        initial_state: np.ndarray,
        proprio_source: dict[str, Any],
    ) -> np.ndarray:
        lower, upper, fraction, initial = self._action_endpoints(action_all, positions)
        lower_values = self._encode(lower, action_source)
        if np.any(initial):
            lower_values = lower_values.copy()
            lower_values[initial] = self._encode(initial_state[None], proprio_source)[0]
        if action_sampling["mode"] != "interpolate" or not np.any(fraction):
            return lower_values
        interpolation = slot.get("action_interpolation", "auto")
        if interpolation == "previous":
            return lower_values
        upper_values = self._encode(upper, action_source)
        if interpolation == "nearest":
            choose_upper = fraction >= 0.5
            return np.where(choose_upper[..., None], upper_values, lower_values)
        return (
            lower_values
            + fraction[..., None] * (upper_values - lower_values)
        ).astype(np.float32)

    def _sample_action_rotation(
        self, action_all, source, positions, action_sampling, *, initial_rotation,
    ):
        lower, upper, fraction, initial = self._action_endpoints(action_all, positions)
        rotation = np.asarray(lower).reshape(-1, 3, 3).copy()
        rotation[initial] = initial_rotation
        if action_sampling["mode"] == "interpolate" and np.any(fraction):
            return interpolate_rotation_matrices(
                rotation, np.asarray(upper).reshape(-1, 3, 3), fraction
            )
        return project_to_rotation(rotation) if source.get("project_to_so3", False) else rotation

    def _tcp_displacements(self, frame, slot, base_index, positions, action_sampling):
        side = slot["name"].split("_", 1)[0]
        rotation_slot = self._slots_by_name[f"{side}_arm_eef_rot6d"]
        rotations = {}
        for kind in ("proprio", "action"):
            source = rotation_slot.get(kind)
            if not source or not source.get("key"):
                raise ValueError(f"TCP offset requires {side} EEF {kind} rotation")
            raw = _read_source(frame, source, allow_missing=True)
            if raw is None:
                raise ValueError(f"TCP offset requires {side} EEF {kind} rotation")
            if kind == "proprio":
                rotation = np.asarray(raw[int(base_index)]).reshape(3, 3)
                if source.get("project_to_so3", False):
                    rotation = project_to_rotation(rotation)
            else:
                rotation = self._sample_action_rotation(
                    raw, source, positions, action_sampling,
                    initial_rotation=rotations["proprio"],
                )
            if not np.isfinite(rotation).all():
                raise ValueError(f"Non-finite {side} EEF {kind} rotation for TCP offset")
            rotations[kind] = rotation
        offset = np.asarray(slot["tcp_offset_eef_m"], dtype=np.float32)
        return rotations["proprio"] @ offset, rotations["action"] @ offset

    def _camera_relative_values(
        self, proprio_all, action_all, slot, base_index, positions,
    ):
        """Encode camera poses, not world-to-camera extrinsic translations.

        E_i maps world -> camera_i. The future camera pose in camera_base is
        E_base @ inv(E_future). Interpolate camera centers and orientations
        after inversion; interpolating extrinsic translations is incorrect.
        """
        future = np.minimum(
            np.maximum(positions, 0) + slot.get("action_frame_offset", 0),
            len(action_all) - 1
        )
        lower, upper, fraction = self._interpolation_indices(future)
        current = np.asarray(proprio_all[int(base_index)], dtype=np.float64)
        endpoints = np.asarray(action_all[np.concatenate([lower, upper])], dtype=np.float64).copy()
        if current.size != 16 or endpoints.shape[1:] not in {(16,), (4, 4)}:
            raise ValueError("camera_extrinsic requires 4x4 matrices")
        current = current.reshape(4, 4)
        endpoints = endpoints.reshape(-1, 4, 4)
        initial = positions < 0
        endpoints[:len(positions)][initial] = current
        fraction[initial] = positions[initial] + 1.0
        if (
            not np.isfinite(current).all() or not np.isfinite(endpoints).all()
            or not np.allclose(current[3], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(endpoints[:, 3, :], [0, 0, 0, 1], atol=1e-5)
        ):
            raise ValueError("Invalid homogeneous camera_extrinsic matrix")
        relative = current @ np.linalg.inv(endpoints)
        first, second = np.split(relative, 2)
        if slot.get("relation", "delta") == "rotation_delta":
            rotation = interpolate_rotation_matrices(
                first[:, :3, :3], second[:, :3, :3], fraction
            )
            proprio = matrix9_to_rot6d(np.eye(3, dtype=np.float32))
            action = matrix9_to_rot6d(rotation)
        else:
            proprio = np.zeros(3, dtype=np.float32)
            action = (
                first[:, :3, 3] * (1 - fraction[:, None])
                + second[:, :3, 3] * fraction[:, None]
            )
        return proprio, self._clip_slot(action, slot).astype(np.float32)

    @staticmethod
    def _eef_side(slot: dict[str, Any]) -> str | None:
        side, _, field = slot.get("source_slot_name", slot["name"]).partition("_")
        if side in ("right", "left") and field in (
            "arm_eef_xyz", "arm_eef_rot6d", "hand_thumb_xyz", "hand_index_xyz",
            "hand_middle_xyz", "hand_ring_xyz", "hand_pinky_xyz",
        ):
            return side
        return None

    @staticmethod
    def _is_hand_xyz(slot: dict[str, Any]) -> bool:
        return UnifiedSlotCodec._eef_side(slot) is not None and "_hand_" in slot["name"]

    @staticmethod
    def _reference_transform(frame, slot, base_index):
        reference_key = slot.get("reference_transform_key")
        if not reference_key:
            return None
        if reference_key not in frame:
            raise KeyError(f"Missing reference transform column {reference_key!r}")
        transform = np.asarray(frame[reference_key][int(base_index)], dtype=np.float32)
        if transform.size != 16 or not np.isfinite(transform).all():
            raise ValueError(f"Invalid 4x4 reference transform in {reference_key!r}")
        transform = transform.reshape(4, 4)
        if not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-5):
            raise ValueError(f"Invalid homogeneous reference transform in {reference_key!r}")
        return transform

    def _wrist_anchor(self, frame, side, base_index, cache, *, use_reference=True):
        cache_key = (side, use_reference)
        if cache_key in cache:
            return cache[cache_key]
        values = []
        for suffix in ("xyz", "rot6d"):
            name = f"{side}_arm_eef_{suffix}"
            slot = self._slots_by_name.get(name)
            source = (slot or {}).get("proprio")
            if not source or not source.get("key"):
                raise ValueError(f"Active wrist slots require current EEF anchor {name!r}")
            raw = _read_source(frame, source, allow_missing=True)
            if raw is None:
                raise ValueError(f"Missing current EEF anchor {name!r}: {source['key']!r}")
            raw = raw[int(base_index)]
            transform = self._reference_transform(frame, slot, base_index) if use_reference else None
            if suffix == "xyz":
                value = self._encode_slot(self._encode(raw[None], source), slot)[0]
                if value.shape != (3,):
                    raise ValueError(f"Wrist anchor {name!r} must contain XYZ")
                if transform is not None:
                    value = transform[:3, :3] @ value + transform[:3, 3]
            else:
                if raw.size != 9:
                    raise ValueError(f"Wrist anchor {name!r} must contain a 3x3 rotation")
                value = raw.reshape(3, 3)
                if source.get("project_to_so3", False):
                    value = project_to_rotation(value)
                if transform is not None:
                    value = transform[:3, :3] @ value
                if not (
                    np.allclose(value.T @ value, np.eye(3), atol=1e-3)
                    and np.isclose(np.linalg.det(value), 1.0, atol=1e-3)
                ):
                    raise ValueError(f"Invalid current EEF rotation in {name!r}")
            if not np.isfinite(value).all():
                raise ValueError(f"Non-finite current EEF anchor {name!r}")
            values.append(value)
        offset = self._slots_by_name[f"{side}_arm_eef_xyz"].get("tcp_offset_eef_m")
        if offset is not None:
            values[0] = values[0] + values[1] @ np.asarray(offset, dtype=np.float32)
        cache[cache_key] = tuple(values)
        return cache[cache_key]

    @staticmethod
    def _wrist_mount_rotation(frame, side, base_index, wrist_extrinsics=None):
        """Resolve validated 3x3 R_{C0, tcp(t0)} for wrist_camera_relative, or None."""
        raw = None
        if wrist_extrinsics is not None:
            raw = wrist_extrinsics.get(side)
        else:
            key = f"__wrist_extrinsic__.{side}"
            if key in frame:
                col = frame[key]
                raw = col[int(base_index)]
        if raw is None:
            return None
        arr = np.asarray(raw, dtype=np.float64)
        if arr.size == 16:
            mat = arr.reshape(4, 4)
            if not np.isfinite(mat).all() or not np.allclose(mat[3], (0.0, 0.0, 0.0, 1.0), atol=1e-5, rtol=0.0):
                return None
            rot = mat[:3, :3]
        elif arr.size == 9:
            rot = arr.reshape(3, 3)
            if not np.isfinite(rot).all():
                return None
        else:
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            if not (
                np.allclose(rot.T @ rot, np.eye(3), atol=1e-4, rtol=0.0)
                and np.isclose(np.linalg.det(rot), 1.0, atol=1e-4, rtol=0.0)
            ):
                return None
        return rot.astype(np.float32)

    def _slot_values(
        self,
        frame,
        slot: dict[str, Any],
        base_index: int,
        positions: np.ndarray,
        action_sampling: dict[str, Any],
        *,
        anchor_cache: dict | None = None,
        wrist_extrinsics: dict[str, Any] | None = None,
    ):
        action_mode = slot.get("_action_reference_frame", self.action_eef_reference_frame)
        proprio_mode = slot.get("_proprio_reference_frame", self.proprio_eef_reference_frame)
        source_name = slot.get("source_slot_name", slot["name"])
        proprio_source = slot.get("proprio")
        action_source = slot.get("action")
        allow_missing = bool(slot.get("allow_missing", False))
        if proprio_source is None or action_source is None:
            if allow_missing:
                return None, None
            raise ValueError(f"Slot {slot['name']!r} needs proprio and action sources")

        proprio_all = _read_source(frame, proprio_source, allow_missing=allow_missing)
        action_all = _read_source(frame, action_source, allow_missing=allow_missing)
        if proprio_all is None or action_all is None:
            return None, None
        if slot.get("input_type") == "camera_extrinsic":
            return self._camera_relative_values(
                proprio_all, action_all, slot, base_index, positions
            )
        proprio_raw = proprio_all[int(base_index)]
        relation = slot.get("relation", "delta")
        # Pose sources are in a fixed world/base frame. Freeze world-to-camera
        # at the chunk's current image, never at each future action timestamp.
        transform = self._reference_transform(frame, slot, base_index)
        side = self._eef_side(slot) if "wrist" in (action_mode, proprio_mode) else None
        source_wrist = source_name in self._source_wrist_slots
        source_wrist_action = source_wrist and action_mode == "wrist"
        wrist_cam_rot = None
        missing_wrist_cam_action = False
        if side is not None:
            expected_relation = "rotation_delta" if source_name.endswith("rot6d") else "delta"
            if relation != expected_relation:
                raise ValueError(f"Wrist slot {slot['name']!r} requires {expected_relation}")
            anchor_xyz, anchor_rotation = self._wrist_anchor(
                frame, side, base_index, {} if anchor_cache is None else anchor_cache,
                use_reference=not source_wrist,
            )
            if self.wrist_camera_relative and action_mode == "wrist":
                wrist_cam_rot = self._wrist_mount_rotation(
                    frame, side, base_index, wrist_extrinsics
                )
                if wrist_cam_rot is None:
                    missing_wrist_cam_action = True
        if relation == "rotation_delta":
            state_rotation = np.asarray(proprio_raw).reshape(3, 3)
            if proprio_source.get("project_to_so3", False):
                state_rotation = project_to_rotation(state_rotation)
            action_rotation = self._sample_action_rotation(
                action_all, action_source, positions, action_sampling,
                initial_rotation=state_rotation,
            )
            if transform is not None:
                state_rotation = transform[:3, :3] @ state_rotation
                if not source_wrist_action:
                    action_rotation = transform[:3, :3] @ action_rotation
            proprio_values = matrix9_to_rot6d(state_rotation[None])[0]
            if side is not None and proprio_mode == "wrist":
                proprio_values = matrix9_to_rot6d(np.eye(3, dtype=np.float32))
            if missing_wrist_cam_action:
                return self._clip_slot(proprio_values, slot).astype(np.float32), None
            if side is not None and action_mode == "wrist":
                relative = anchor_rotation.T @ action_rotation
                if wrist_cam_rot is not None:
                    relative = wrist_cam_rot @ relative @ wrist_cam_rot.T
            else:
                relative = action_rotation @ state_rotation.T
            action_values = matrix9_to_rot6d(relative)
        else:
            proprio_values = self._encode_slot(
                self._encode(proprio_raw[None], proprio_source), slot
            )[0]
            action_values = self._encode_slot(
                self._sample_nonrotation_action(
                    action_all,
                    action_source,
                    slot,
                    positions,
                    action_sampling,
                    initial_state=proprio_raw,
                    proprio_source=proprio_source,
                ),
                slot,
            )
            if "tcp_offset_eef_m" in slot:
                state_offset, action_offset = self._tcp_displacements(
                    frame, slot, base_index, positions, action_sampling
                )
                proprio_values = proprio_values + state_offset
                action_values = action_values + action_offset
            camera_proprio = proprio_values
            if transform is not None:
                camera_proprio = transform[:3, :3] @ proprio_values + transform[:3, 3]
                if not source_wrist_action:
                    action_values = action_values @ transform[:3, :3].T + transform[:3, 3]
            if relation == "delta":
                if side is not None and action_mode == "wrist" and self._is_hand_xyz(slot):
                    # Absolute fingertip target in this arm's current wrist
                    # frame; the anchor stays fixed for the entire chunk.
                    action_values = action_values - anchor_xyz[None]
                else:
                    origin = proprio_values if source_wrist_action else camera_proprio
                    action_values = action_values - origin[None]
            if side is not None:
                if proprio_mode == "wrist":
                    local_state = proprio_values if source_wrist else camera_proprio
                    proprio_values = (local_state - anchor_xyz) @ anchor_rotation
                else:
                    proprio_values = camera_proprio
                if missing_wrist_cam_action:
                    return self._clip_slot(proprio_values, slot).astype(np.float32), None
                if action_mode == "wrist":
                    action_values = action_values @ anchor_rotation
                    if wrist_cam_rot is not None:
                        action_values = action_values @ wrist_cam_rot.T
            else:
                proprio_values = camera_proprio
        proprio_values = self._clip_slot(proprio_values, slot)
        action_values = self._clip_slot(action_values, slot)
        return proprio_values.astype(np.float32), action_values.astype(np.float32)

    def encode(
        self,
        frame,
        *,
        base_index: int,
        action_horizon: int,
        mask_padding_loss: bool = True,
        normalize: bool = True,
        action_sampling: dict[str, Any] | None = None,
        action_length: int | None = None,
        wrist_extrinsics: dict[str, Any] | None = None,
    ) -> dict[str, np.ndarray]:
        length = self._frame_length(frame)
        # Extra camera poses may follow the last eligible action (e.g. the
        # next state after a subtask). They are context, not sampling targets.
        if action_length is not None:
            if not 1 <= action_length <= length:
                raise ValueError("action_length must be within the loaded frame window")
            length = int(action_length)
        frame = self.materialize_columns(frame)
        action_sampling = resolve_action_sampling(action_sampling)
        if (self.action_sampling_origin == ACTION_SAMPLING_ORIGIN
                and self.statistics and action_sampling["step"] != 1.0
                and not statistics_support_current_sampling(self.statistics)):
            raise ValueError(
                "Action sampling uses adjacent actions with state[0] at episode start; recompute action "
                "statistics before using a non-unit step. Old checkpoints need their original codec."
            )
        positions, valid = action_sample_positions(
            length,
            base_index=base_index,
            action_horizon=action_horizon,
            action_sampling=action_sampling,
            sampling_origin=self.action_sampling_origin,
        )
        action = np.full(
            (action_horizon, self.total_dim), self.default_value, dtype=np.float32
        )
        proprio = np.full((self.proprio_dim,), self.default_value, dtype=np.float32)
        loss_mask = np.zeros_like(action, dtype=np.float32)
        action_dim_mask = np.zeros((self.total_dim,), dtype=np.float32)

        anchor_cache = {}
        # Reuse the matching primary action/proprio calculation. New camera
        # action outputs never allocate or write a proprio slot.
        values_cache = {}
        def values_for(slot):
            key = (slot.get("source_slot_name", slot["name"]),
                   slot.get("_action_reference_frame", self.action_eef_reference_frame),
                   slot.get("_proprio_reference_frame", self.proprio_eef_reference_frame),
                   tuple(slot.get("clip") or ()))
            if key not in values_cache:
                values_cache[key] = self._slot_values(
                    frame, slot, base_index, positions, action_sampling,
                    anchor_cache=anchor_cache,
                    wrist_extrinsics=wrist_extrinsics,
                )
            return values_cache[key]

        for slot in self.slots:
            target = _as_int_list(slot["target"])
            _, action_values = values_for(slot)
            if action_values is None:
                continue
            if action_values.shape[-1] != len(target):
                raise ValueError(f"Slot {slot['name']!r} action width does not match target")
            action[:, target] = self.normalize_slot(action_values, slot) if normalize else action_values
            loss_mask[:, target] = 1.0
            action_dim_mask[target] = 1.0
        for slot in self.proprio_slots:
            target = _as_int_list(slot["target"])
            proprio_values, _ = values_for(slot)
            if proprio_values is None:
                continue
            if proprio_values.shape[-1] != len(target):
                raise ValueError(f"Slot {slot['name']!r} proprio width does not match target")
            if normalize and self._normalization(slot).get("apply_to_proprio", False):
                proprio_values = self.normalize_slot(proprio_values, slot)
            proprio[target] = proprio_values

        if mask_padding_loss:
            loss_mask[~valid] = 0.0
        return {
            "proprio": proprio,
            "action": action,
            "action_loss_mask": loss_mask,
            # Dataset/case slot presence only. Unlike action_loss_mask, this
            # deliberately does not include horizon padding validity.
            "action_dim_mask": action_dim_mask,
            "valid_action_steps": valid,
        }

    def camera_codec(self):
        """Unnormalized camera geometry at logical targets, for control/visualization."""
        slots = copy.deepcopy(self.logical_slots)
        for slot in slots:
            slot.pop("representations", None)
        width = max(self.proprio_dim, max((max(_as_int_list(s["target"])) + 1 for s in slots), default=0))
        return UnifiedSlotCodec(total_dim=width, slots=slots, default_value=self.default_value,
                                sampling_origin=self.action_sampling_origin)

    def normalize_slot(self, values: np.ndarray, slot: dict[str, Any]) -> np.ndarray:
        normalization = self._normalization(slot)
        if normalization.get("type", "none") == "none":
            return values
        group = normalization["group"]
        groups = self.statistics.get(
            "embodiment_groups" if normalization.get("scope") == "embodiment" else "groups", {}
        )
        if group not in groups:
            raise KeyError(
                f"Statistics do not contain normalization group {group!r} for slot {slot['name']!r}"
            )
        stats = groups[group]
        components = self._components(slot)
        q01 = np.asarray(stats["q01"], dtype=np.float32)[components]
        q99 = np.asarray(stats["q99"], dtype=np.float32)[components]
        width = q99 - q01
        nonconstant = width > self.eps
        scale = np.where(nonconstant, width, 1.0)
        output = 2.0 * (values - q01) / scale - 1.0
        return np.where(nonconstant, output, 0.0).astype(np.float32)

    def denormalize_slot(self, values: np.ndarray, slot: dict[str, Any]) -> np.ndarray:
        """Invert the configured slot normalization for inference outputs."""
        values = np.asarray(values, dtype=np.float32)
        normalization = self._normalization(slot)
        if normalization.get("type", "none") == "none":
            return self._clip_slot(values.copy(), slot)
        group = normalization["group"]
        groups = self.statistics.get(
            "embodiment_groups" if normalization.get("scope") == "embodiment" else "groups", {}
        )
        if group not in groups:
            raise KeyError(
                f"Statistics do not contain normalization group {group!r} for slot {slot['name']!r}"
            )
        stats = groups[group]
        components = self._components(slot)
        q01 = np.asarray(stats["q01"], dtype=np.float32)[components]
        q99 = np.asarray(stats["q99"], dtype=np.float32)[components]
        width = q99 - q01
        nonconstant = width > self.eps
        output = (values + 1.0) * 0.5 * np.where(nonconstant, width, 1.0) + q01
        output = np.where(nonconstant, output, q01).astype(np.float32)
        return self._clip_slot(output, slot)

    def denormalize_action(self, values: np.ndarray) -> np.ndarray:
        """Invert normalization in-place by configured slot, preserving unused dims."""
        output = np.asarray(values, dtype=np.float32).copy()
        if output.shape[-1] != self.total_dim:
            raise ValueError(
                f"Expected action dim {self.total_dim}, got shape {tuple(output.shape)}"
            )
        for slot in self.slots:
            target = _as_int_list(slot["target"])
            if slot.get("allow_missing", False) and not all(
                slot.get(kind, {}).get("key") for kind in ("proprio", "action")
            ):
                output[..., target] = self.default_value
                continue
            output[..., target] = self.denormalize_slot(output[..., target], slot)
        return output

    def split_action_slots(
        self, values: np.ndarray, *, denormalize: bool = False
    ) -> dict[str, np.ndarray]:
        """Return compact arrays keyed by stable configured slot names."""
        values = np.asarray(values, dtype=np.float32)
        output = {}
        for slot in self.slots:
            target = _as_int_list(slot["target"])
            slot_values = values[..., target]
            if denormalize:
                if slot.get("allow_missing", False) and not all(
                    slot.get(kind, {}).get("key")
                    for kind in ("proprio", "action")
                ):
                    slot_values = np.full_like(slot_values, self.default_value)
                else:
                    slot_values = self.denormalize_slot(slot_values, slot)
            output[str(slot["name"])] = np.asarray(slot_values, dtype=np.float32)
        return output

    def iter_stat_values(
        self,
        frame,
        *,
        base_index: int,
        action_horizon: int,
        action_sampling: dict[str, Any] | None = None,
    ) -> Iterable[tuple[str, int, np.ndarray]]:
        for _, slot, values in self.iter_slot_action_values(
            frame,
            base_index=base_index,
            action_horizon=action_horizon,
            action_sampling=action_sampling,
        ):
            normalization = self._normalization(slot)
            if normalization.get("type", "none") == "none":
                continue
            for source_dim, component in enumerate(self._components(slot)):
                yield normalization["group"], component, values[:, source_dim]

    def iter_frame_action_values(
        self, frame
    ) -> Iterable[tuple[int, dict[str, Any], np.ndarray]]:
        """Yield each present absolute action frame once for frame-flat stats."""

        for slot_index, slot in enumerate(self.slots):
            normalization = self._normalization(slot)
            if normalization.get("aggregation", "chunks") != "frames":
                continue
            action_source = slot.get("action")
            allow_missing = bool(slot.get("allow_missing", False))
            if action_source is None:
                if allow_missing:
                    continue
                raise ValueError(f"Slot {slot['name']!r} needs an action source")
            action_values = _read_source(
                frame, action_source, allow_missing=allow_missing
            )
            if action_values is None:
                continue
            values = self._encode_slot(
                self._encode(action_values, action_source), slot
            )
            yield slot_index, slot, self._clip_slot(values, slot)

    def iter_slot_action_values(
        self,
        frame,
        *,
        base_index: int,
        action_horizon: int,
        action_sampling: dict[str, Any] | None = None,
        normalization_only: bool = False,
        wrist_extrinsics: dict[str, Any] | None = None,
    ) -> Iterable[tuple[int, dict[str, Any], np.ndarray]]:
        """Yield valid, pre-q-normalization action values for every present slot."""

        length = self._frame_length(frame)
        action_sampling = resolve_action_sampling(action_sampling)
        if (self.action_sampling_origin == ACTION_SAMPLING_ORIGIN
                and self.statistics and action_sampling["step"] != 1.0
                and not statistics_support_current_sampling(self.statistics)):
            raise ValueError(
                "Action sampling uses adjacent actions with state[0] at episode start; recompute action "
                "statistics before using a non-unit step. Old checkpoints need their original codec."
            )
        positions, valid = action_sample_positions(
            length,
            base_index=base_index,
            action_horizon=action_horizon,
            action_sampling=action_sampling,
            sampling_origin=self.action_sampling_origin,
        )
        anchor_cache = {}
        for slot_index, slot in enumerate(self.slots):
            if normalization_only:
                normalization = self._normalization(slot)
                if (
                    normalization.get("type", "none") == "none"
                    or normalization.get("aggregation", "chunks") == "frames"
                ):
                    continue
            _, values = self._slot_values(
                frame,
                slot,
                base_index,
                positions,
                action_sampling,
                anchor_cache=anchor_cache,
                wrist_extrinsics=wrist_extrinsics,
            )
            if values is None:
                continue
            values = np.asarray(values[valid], dtype=np.float32)
            yield slot_index, slot, values


def load_statistics(path: str | Path) -> dict[str, Any]:
    expanded = Path(os.path.expandvars(os.path.expanduser(str(path))))
    if not expanded.is_file():
        raise FileNotFoundError(
            f"Missing unified action statistics: {expanded}. Run the configured "
            "unified action statistics preparation command before torchrun."
        )
    return json.loads(expanded.read_text(encoding="utf-8"))


def select_statistics_for_dataset(
    statistics: dict[str, Any], dataset_name: str
) -> dict[str, Any]:
    """Overlay one dataset's scoped groups onto the shared statistics."""

    shared_groups = statistics.get("groups", {})
    dataset_groups = statistics.get("dataset_groups", {})
    if not isinstance(shared_groups, dict) or not isinstance(dataset_groups, dict):
        raise TypeError("Unified action statistics groups must be mappings")
    scoped_groups = dataset_groups.get(str(dataset_name), {})
    if not isinstance(scoped_groups, dict):
        raise TypeError(
            f"Unified action statistics for dataset {dataset_name!r} must be a mapping"
        )
    selected = dict(statistics)
    selected["groups"] = {**shared_groups, **scoped_groups}
    source_configs = statistics.get("source_slot_configs", {})
    if str(dataset_name) in source_configs:
        selected["_selected_source_slot_config"] = source_configs[str(dataset_name)]
    return selected


def _append_statistics_spool(path: Path, values: np.ndarray) -> None:
    """Use raw writes so disk/quota errors retain errno (NumPy tofile loses it)."""
    remaining = memoryview(values).cast("B")
    with path.open("ab", buffering=0) as handle:
        while remaining:
            written = handle.write(remaining)
            if not written:
                raise OSError(errno.EIO, "Statistics spool write made no progress", str(path))
            remaining = remaining[written:]


def _write_statistics_shard(
    readers,
    episode_refs,
    *,
    slot_config: dict[str, Any],
    action_horizon: int,
    max_padding_fraction: float,
    reader_action_samplings: Sequence[dict[str, Any]],
    shard_path: Path,
    shard_index: int,
    shard_count: int,
    include_diagnostics: bool = True,
    separate_global_sources: bool = False,
    max_spool_bytes: int | None = None,
):
    """Scan one disjoint episode shard and spool normalization/diagnostic values."""

    codec = UnifiedSlotCodec(**slot_config, statistics={})
    # Verse readers retain source-specific input coordinate transforms while
    # sharing canonical output slots/normalization across datasets.
    reader_codecs = [
        UnifiedSlotCodec(**reader.statistics_slot_config, statistics={})
        if hasattr(reader, "statistics_slot_config") else codec
        for reader in readers
    ]
    shard_path.mkdir(parents=True, exist_ok=True)
    paths = {}
    buffers = defaultdict(list)
    buffered_counts = defaultdict(int)
    total_buffered_count = 0
    total_spool_bytes = 0
    counts = defaultdict(int)
    eligible_episode_counts = defaultdict(int)
    transition_counts = defaultdict(int)
    sampled_chunk_counts = defaultdict(int)
    slot_present_episode_counts = defaultdict(int)
    slot_missing_episode_counts = defaultdict(int)
    def flush_stream(key) -> None:
        nonlocal total_buffered_count
        if not buffers[key]:
            return
        try:
            _append_statistics_spool(paths[key], np.concatenate(buffers[key]))
        except OSError as error:
            try:
                free = f"{shutil.disk_usage(shard_path).free / 1024**3:.2f} GiB"
            except OSError:
                free = "unknown"
            raise RuntimeError(
                f"Statistics spool write failed: worker={shard_index + 1}, "
                f"stream={key!r}, path={paths[key]}, filesystem_free={free}, "
                f"errno={error.errno}, error={error}. Check scratch capacity, "
                "quota and filesystem health; use STATS_WORK_DIR to relocate scratch."
            ) from error
        total_buffered_count -= buffered_counts[key]
        buffers[key].clear()
        buffered_counts[key] = 0

    def append_stream(key, values) -> None:
        nonlocal total_buffered_count, total_spool_bytes
        array = np.asarray(values, dtype=np.float32)
        if array.size == 0:
            return
        total_spool_bytes += array.nbytes
        if max_spool_bytes is not None and total_spool_bytes > max_spool_bytes:
            raise RuntimeError(
                f"Statistics worker {shard_index} exceeded its spool budget "
                f"({max_spool_bytes / 1024**3:.2f} GiB); reduce sampling or raise "
                "--max-spool-gib only when scratch space permits"
            )
        if key not in paths:
            # Numeric filenames avoid collisions between arbitrary group/slot
            # names while tuple keys remain available in the returned metadata.
            paths[key] = shard_path / f"stream-{len(paths):05d}.f32"
        buffers[key].append(array)
        buffered_counts[key] += array.size
        total_buffered_count += array.size
        if buffered_counts[key] >= 65_536:
            flush_stream(key)
        elif total_buffered_count >= 1_000_000:
            flush_stream(max(buffered_counts, key=buffered_counts.__getitem__))
        counts[key] += array.size

    def append_normalization_stream(
        slot, values, *, reader_index: int, location: str
    ) -> None:
        normalization = codec._normalization(slot)
        values = np.asarray(values, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError(
                f"Normalized slot {slot['name']!r} produced non-finite "
                f"pre-normalization action values at {location}"
            )
        scope = normalization.get("scope", "global")
        for source_dim, component in enumerate(codec._components(slot)):
            append_stream(
                (
                    "normalization",
                    str(scope),
                    int(reader_index) if scope == "dataset" or separate_global_sources else -1,
                    str(normalization["group"]),
                    int(component),
                ),
                values[:, source_dim],
            )

    uses_frame_normalization = any(
        codec._normalization(slot).get("type", "none") != "none"
        and codec._normalization(slot).get("aggregation", "chunks") == "frames"
        for slot in codec.slots
    )

    for processed, (reader_index, episode_index, length) in enumerate(
        episode_refs, start=1
    ):
        codec = reader_codecs[int(reader_index)]
        if not include_diagnostics and not any(
            codec._normalization(slot).get("type", "none") != "none"
            for slot in codec.slots
        ):
            continue
        if processed % 1000 == 0:
            print(
                f"Unified action statistics [worker {shard_index + 1}/"
                f"{shard_count}]: {processed}/{len(episode_refs)} episodes",
                flush=True,
            )
        action_sampling = reader_action_samplings[int(reader_index)]
        base_count = valid_action_base_count(
            length,
            action_horizon=action_horizon,
            max_padding_fraction=max_padding_fraction,
            action_sampling=action_sampling,
        )
        if base_count < 1 and not uses_frame_normalization:
            continue
        frame = readers[reader_index].read_episode(episode_index)
        materialized = codec.materialize_columns(frame)
        for _, slot, values in codec.iter_frame_action_values(materialized):
            append_normalization_stream(
                slot,
                values,
                reader_index=int(reader_index),
                location=f"episode={episode_index}",
            )
        if base_count < 1:
            continue
        if not include_diagnostics and not any(
            codec._normalization(slot).get("type", "none") != "none"
            and codec._normalization(slot).get("aggregation", "chunks") != "frames"
            for slot in codec.slots
        ):
            continue
        max_base = base_count - 1
        eligible_episode_counts[int(reader_index)] += 1
        sampled_chunk_counts[int(reader_index)] += base_count
        episode_slots_seen = set()
        seen_transition_positions = set()
        for base_index in range(max_base + 1):
            if include_diagnostics:
                positions, valid = action_sample_positions(
                    length,
                    base_index=base_index,
                    action_horizon=action_horizon,
                    action_sampling=action_sampling,
                )
                valid_positions = positions[valid]
                owned_pair_indices = []
                # Round each timestamp once, rather than allocating and rounding
                # a two-element array for every overlapping temporal pair.
                rounded_positions = np.round(valid_positions, 12)
                for pair_index, pair in enumerate(
                    zip(rounded_positions[:-1], rounded_positions[1:])
                ):
                    # The same action-array interval is shared across bases.
                    if pair not in seen_transition_positions:
                        seen_transition_positions.add(pair)
                        owned_pair_indices.append(pair_index)
                transition_counts[int(reader_index)] += len(owned_pair_indices)
            for slot_index, slot, values in codec.iter_slot_action_values(
                materialized,
                base_index=base_index,
                action_horizon=action_horizon,
                action_sampling=action_sampling,
                normalization_only=not include_diagnostics,
            ):
                normalization = codec._normalization(slot)
                if (
                    normalization.get("type", "none") != "none"
                    and normalization.get("aggregation", "chunks")
                    != "frames"
                ):
                    append_normalization_stream(
                        slot,
                        values,
                        reader_index=int(reader_index),
                        location=(
                            f"episode={episode_index}, "
                            f"base_index={base_index}"
                        ),
                    )

                if not include_diagnostics:
                    continue
                episode_slots_seen.add(int(slot_index))
                finite_rows = np.isfinite(values).all(axis=-1)
                magnitude_record = np.full(
                    (1, action_horizon), np.nan, dtype=np.float32
                )
                finite_indices = np.flatnonzero(finite_rows)
                finite_values = values[finite_rows]
                if slot.get("relation", "delta") == "rotation_delta":
                    magnitude = _rotation_geodesic_degrees(finite_values)
                else:
                    magnitude = np.linalg.norm(
                        finite_values, axis=-1
                    ).astype(np.float32)
                magnitude_record[0, finite_indices] = magnitude
                append_stream(
                    ("magnitude", int(reader_index), int(slot_index)),
                    magnitude_record,
                )

                # A sampled temporal pair may occur in many overlapping
                # chunks. Keep its first occurrence so diagnostics measure
                # each distinct source-time pair exactly once.
                if owned_pair_indices:
                    pair_indices = np.asarray(
                        owned_pair_indices, dtype=np.int64
                    )
                    before = values[pair_indices]
                    after = values[pair_indices + 1]
                    finite_pairs = np.isfinite(before).all(axis=-1) & np.isfinite(
                        after
                    ).all(axis=-1)
                    before = before[finite_pairs]
                    after = after[finite_pairs]
                if owned_pair_indices and len(before):
                    component_abs = np.abs(after - before)
                    slot_l2 = np.linalg.norm(
                        after - before, axis=-1, keepdims=True
                    )
                    if slot.get("relation", "delta") == "rotation_delta":
                        columns = [
                            slot_l2,
                            _rotation_geodesic_degrees(
                                after, reference=before
                            )[:, None],
                        ]
                    else:
                        columns = [component_abs, slot_l2]
                    append_stream(
                        ("adjacent", int(reader_index), int(slot_index)),
                        np.concatenate(columns, axis=-1),
                    )
        if include_diagnostics:
            for slot_index in range(len(codec.slots)):
                key = (int(reader_index), int(slot_index))
                if slot_index in episode_slots_seen:
                    slot_present_episode_counts[key] += 1
                else:
                    slot_missing_episode_counts[key] += 1
    # Only flush after a successful scan; never retry a possibly partial write.
    for key in list(paths):
        flush_stream(key)

    return {
        "shard_index": shard_index,
        "counts": dict(counts),
        "paths": {key: str(path) for key, path in paths.items()},
        "eligible_episode_counts": dict(eligible_episode_counts),
        "transition_counts": dict(transition_counts),
        "sampled_chunk_counts": dict(sampled_chunk_counts),
        "slot_present_episode_counts": dict(slot_present_episode_counts),
        "slot_missing_episode_counts": dict(slot_missing_episode_counts),
    }


def _statistics_worker(payload):
    if _STATISTICS_READERS is None:
        raise RuntimeError("Statistics worker was started without inherited readers")
    return _write_statistics_shard(_STATISTICS_READERS, **payload)


def _close_statistics_worker_readers():
    """Release process-local readers before multiprocessing tears down natives."""

    global _STATISTICS_READERS
    readers = _STATISTICS_READERS
    _STATISTICS_READERS = None
    if readers is None:
        return
    for reader in readers:
        close = getattr(reader, "close", None)
        if close is not None:
            try:
                close()
            except Exception:
                # Finalizers must continue releasing the remaining readers even
                # when one optional backend has already partially shut down.
                pass


def _initialize_statistics_worker_readers(reader_factory, reader_factory_args):
    """Create native readers inside a spawned worker, never before ``spawn``."""

    global _STATISTICS_READERS, _STATISTICS_READER_FINALIZER
    _STATISTICS_READERS = reader_factory(*reader_factory_args)
    _STATISTICS_READER_FINALIZER = mp_util.Finalize(
        None,
        _close_statistics_worker_readers,
        exitpriority=10,
    )


def _partition_statistics_episodes(
    readers,
    num_workers,
    *,
    action_horizon,
    max_padding_fraction,
    reader_action_samplings,
):
    episode_refs = [
        (reader_index, int(episode_index), int(length))
        for reader_index, reader in enumerate(readers)
        for episode_index, length in reader.episode_lengths.items()
    ]
    worker_count = min(max(1, int(num_workers)), max(1, len(episode_refs)))
    shards = [[] for _ in range(worker_count)]
    shard_work = [0] * worker_count
    for episode_ref in episode_refs:
        target = min(range(worker_count), key=shard_work.__getitem__)
        shards[target].append(episode_ref)
        reader_index, _, length = episode_ref
        shard_work[target] += valid_action_base_count(
            length,
            action_horizon=action_horizon,
            max_padding_fraction=max_padding_fraction,
            action_sampling=reader_action_samplings[reader_index],
        )
    return shards


def _normalize_statistics_reader_metadata(
    readers, reader_metadata: Sequence[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    if reader_metadata is not None and len(reader_metadata) != len(readers):
        raise ValueError(
            "reader_metadata must contain exactly one entry per statistics reader"
        )

    normalized = []
    for reader_index, reader in enumerate(readers):
        supplied = (
            dict(reader_metadata[reader_index])
            if reader_metadata is not None
            else {}
        )
        info = getattr(reader, "info", {}) or {}
        name = str(
            supplied.get("name")
            or info.get("name")
            or info.get("dataset_name")
            or f"dataset_{reader_index}"
        ).strip()
        if not name:
            raise ValueError(f"Statistics reader {reader_index} has an empty name")
        raw_fps = supplied.get("fps", info.get("target_fps", info.get("fps")))
        fps = None if raw_fps is None else float(raw_fps)
        if fps is not None and (not np.isfinite(fps) or fps <= 0):
            raise ValueError(
                f"Statistics reader {name!r} has invalid fps={raw_fps!r}"
            )
        sampling_config = supplied.get("action_sampling")
        if sampling_config is None and "action_stride" in supplied:
            action_stride = float(supplied["action_stride"])
            sampling_config = (
                {"mode": "none"}
                if np.isclose(action_stride, 1.0)
                else {"mode": "stride", "step": action_stride}
            )
        action_sampling = resolve_action_sampling(
            sampling_config,
            source_fps=fps,
        )
        normalized.append(
            {"name": name, "fps": fps, "action_sampling": action_sampling}
        )

    names = [item["name"] for item in normalized]
    duplicates = sorted(name for name in set(names) if names.count(name) > 1)
    if duplicates:
        raise ValueError(f"Statistics reader names must be unique: {duplicates}")
    return normalized


def _diagnostic_summary(values: np.ndarray, *, nonzero_epsilon: float) -> dict[str, Any]:
    values = np.asarray(values).reshape(-1)
    if values.size == 0:
        return {
            "count": 0,
            "mean": None,
            "rms": None,
            "q50": None,
            "q90": None,
            "q95": None,
            "q99": None,
            "max": None,
            "nonzero_fraction": None,
        }
    if not np.isfinite(values).all():
        raise ValueError("Non-finite values reached action diagnostic summarization")
    q50, q90, q95, q99 = np.quantile(values, [0.50, 0.90, 0.95, 0.99])
    return {
        "count": int(values.size),
        "mean": float(np.mean(values, dtype=np.float64)),
        "rms": float(
            np.sqrt(np.mean(np.square(values), dtype=np.float64))
        ),
        "q50": float(q50),
        "q90": float(q90),
        "q95": float(q95),
        "q99": float(q99),
        "max": float(np.max(values)),
        "nonzero_fraction": float(np.mean(values > nonzero_epsilon)),
    }


def _scale_diagnostic_summary(
    summary: dict[str, Any], factor: float
) -> dict[str, Any]:
    scaled = dict(summary)
    for key in ("mean", "rms", "q50", "q90", "q95", "q99", "max"):
        if scaled[key] is not None:
            scaled[key] = float(scaled[key] * factor)
    return scaled


def _open_statistics_spool(
    part_paths: Sequence[str], *, width: int, key: tuple[Any, ...]
) -> list[np.memmap]:
    matrices = []
    for part_path in part_paths:
        byte_size = Path(part_path).stat().st_size
        item_count, remainder = divmod(byte_size, np.dtype(np.float32).itemsize)
        if remainder or item_count % width:
            raise RuntimeError(
                f"Statistics diagnostic stream {key!r} has invalid size at {part_path}"
            )
        matrix = np.memmap(part_path, dtype=np.float32, mode="r").reshape(-1, width)
        matrices.append(matrix)
    return matrices


def _spool_column(
    matrices: Sequence[np.ndarray], column: int, *, drop_nonfinite: bool = False
) -> np.ndarray:
    if not matrices:
        return np.empty(0, dtype=np.float32)
    values = np.concatenate(
        [np.asarray(matrix[:, column], dtype=np.float32) for matrix in matrices]
    )
    if drop_nonfinite:
        values = values[np.isfinite(values)]
    return values


def compute_statistics(
    readers,
    *,
    slot_config: dict[str, Any],
    action_horizon: int,
    max_padding_fraction: float,
    output_path: str | Path,
    num_workers: int = 1,
    reader_metadata: Sequence[dict[str, Any]] | None = None,
    worker_reader_factory: Callable[..., Sequence[Any]] | None = None,
    worker_reader_factory_args: Sequence[Any] = (),
    multiprocessing_start_method: str | None = None,
    include_diagnostics: bool = True,
    reader_sampling_weights: Sequence[float] | None = None,
    max_spool_bytes: int | None = None,
) -> dict[str, Any]:
    """Compute exact q01/q99 and optionally per-dataset action diagnostics.

    ``include_diagnostics=False`` skips audit-only values, spools and summaries
    while keeping the same frame/chunk normalization samples and quantiles.

    Values are streamed to temporary per-component files.  This keeps peak RAM
    bounded while retaining exact NumPy quantiles and, importantly, pools all
    horizon positions instead of normalizing each action offset separately.

    Embodiment groups pool sources and arms sharing the declared group name.
    With ``reader_sampling_weights``, global/embodiment groups use bounded-memory weighted
    inverse-CDF quantiles; dataset groups retain NumPy's linear quantiles.
    ``max_spool_bytes`` is split into strict per-worker caps (including buffered
    values); an uneven shard may reach its cap before the aggregate cap is full.

    Native readers that cannot cross a process boundary should provide a
    module-level ``worker_reader_factory`` plus lightweight picklable args.
    Each worker then constructs and finalizes its own readers under ``spawn``.
    """
    if reader_sampling_weights is not None:
        reader_sampling_weights = list(reader_sampling_weights)
        if len(reader_sampling_weights) != len(readers) or any(
            not np.isfinite(weight) or weight <= 0 for weight in reader_sampling_weights
        ):
            raise ValueError("Each reader needs a finite positive sampling weight")
    if max_spool_bytes is not None and max_spool_bytes < 1:
        raise ValueError("max_spool_bytes must be positive")
    if num_workers < 1:
        raise ValueError("num_workers must be at least 1")
    action_horizon = int(action_horizon)
    if action_horizon < 1:
        raise ValueError("action_horizon must be at least 1")
    max_padding_fraction = float(max_padding_fraction)
    normalized_reader_metadata = _normalize_statistics_reader_metadata(
        readers, reader_metadata
    )
    reader_action_samplings = [
        metadata["action_sampling"] for metadata in normalized_reader_metadata
    ]
    output_path = Path(os.path.expandvars(os.path.expanduser(str(output_path))))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="uam-action-stats-", dir=output_path.parent) as tmp:
        tmp_path = Path(tmp)
        shards = _partition_statistics_episodes(
            readers,
            num_workers,
            action_horizon=action_horizon,
            max_padding_fraction=max_padding_fraction,
            reader_action_samplings=reader_action_samplings,
        )
        worker_count = len(shards)
        print(
            f"Unified action statistics: scanning "
            f"{sum(len(shard) for shard in shards)} episodes with "
            f"{worker_count} CPU worker(s); "
            f"diagnostics={'on' if include_diagnostics else 'off'}",
            flush=True,
        )

        payloads = [
            {
                "episode_refs": shard,
                "slot_config": slot_config,
                "action_horizon": action_horizon,
                "max_padding_fraction": max_padding_fraction,
                "reader_action_samplings": reader_action_samplings,
                "shard_path": tmp_path / f"worker-{shard_index:04d}",
                "shard_index": shard_index,
                "shard_count": worker_count,
                "include_diagnostics": include_diagnostics,
                "separate_global_sources": reader_sampling_weights is not None,
                "max_spool_bytes": None if max_spool_bytes is None else max_spool_bytes // worker_count,
            }
            for shard_index, shard in enumerate(shards)
        ]
        if worker_count == 1:
            shard_results = [_write_statistics_shard(readers, **payloads[0])]
        else:
            global _STATISTICS_READERS
            if worker_reader_factory is None:
                _STATISTICS_READERS = readers
                start_method = multiprocessing_start_method or "fork"
                if start_method != "fork":
                    raise ValueError(
                        "A non-fork statistics start method requires "
                        "worker_reader_factory so every worker can construct "
                        "process-local readers"
                    )
                initializer = None
                initargs = ()
            else:
                # Native dataset libraries such as Lance are not fork-safe.
                # Spawn a clean interpreter and construct its readers there
                # from lightweight, picklable source specifications.
                start_method = multiprocessing_start_method or "spawn"
                initializer = _initialize_statistics_worker_readers
                initargs = (worker_reader_factory, tuple(worker_reader_factory_args))
            try:
                context = mp.get_context(start_method)
                with ProcessPoolExecutor(
                    max_workers=worker_count,
                    mp_context=context,
                    initializer=initializer,
                    initargs=initargs,
                ) as executor:
                    futures = [executor.submit(_statistics_worker, payload) for payload in payloads]
                    shard_results = []
                    for future in as_completed(futures):
                        result = future.result()
                        shard_results.append(result)
                        print(
                            f"Unified action statistics: worker "
                            f"{result['shard_index'] + 1}/{worker_count} finished",
                            flush=True,
                        )
            finally:
                _STATISTICS_READERS = None
            shard_results.sort(key=lambda result: result["shard_index"])
            print(
                "Unified action statistics: worker pool closed; merging shards",
                flush=True,
            )

        counts = defaultdict(int)
        parts = defaultdict(list)
        eligible_episode_counts = defaultdict(int)
        transition_counts = defaultdict(int)
        sampled_chunk_counts = defaultdict(int)
        slot_present_episode_counts = defaultdict(int)
        slot_missing_episode_counts = defaultdict(int)
        for shard_result in shard_results:
            for key, count in shard_result["counts"].items():
                counts[key] += int(count)
            for key, path in shard_result["paths"].items():
                parts[key].append(path)
            for key, count in shard_result["eligible_episode_counts"].items():
                eligible_episode_counts[int(key)] += int(count)
            for key, count in shard_result["transition_counts"].items():
                transition_counts[int(key)] += int(count)
            for key, count in shard_result["sampled_chunk_counts"].items():
                sampled_chunk_counts[int(key)] += int(count)
            for key, count in shard_result["slot_present_episode_counts"].items():
                slot_present_episode_counts[key] += int(count)
            for key, count in shard_result["slot_missing_episode_counts"].items():
                slot_missing_episode_counts[key] += int(count)

        grouped = defaultdict(dict)
        embodiment_grouped = defaultdict(dict)
        dataset_grouped = defaultdict(lambda: defaultdict(dict))
        normalization_keys = sorted(
            (key for key in counts if key[0] == "normalization"),
            key=lambda key: (key[1], key[2], key[3], key[4]),
        )
        weighted_parts = defaultdict(lambda: defaultdict(list))
        for key in normalization_keys:
            _, scope, reader_index, group, component = key
            count = counts[key]
            if scope in {"global", "embodiment"} and reader_sampling_weights is not None:
                weighted_parts[scope, group, component][int(reader_index)].extend(parts[key])
                continue
            values = np.empty(count, dtype=np.float32)
            offset = 0
            for part_path in parts[key]:
                part = np.fromfile(part_path, dtype=np.float32)
                values[offset:offset + part.size] = part
                offset += part.size
            if offset != count:
                raise RuntimeError(
                    f"Statistics component {key[1:]!r} wrote "
                    f"{offset} values, expected {count}"
                )
            # This private merge buffer is no longer needed after quantiles.
            # Partition it in-place instead of copying the entire component.
            q01, q99 = np.quantile(values, [0.01, 0.99], overwrite_input=True)
            destination = (
                grouped
                if scope == "global"
                else embodiment_grouped if scope == "embodiment"
                else dataset_grouped[int(reader_index)]
            )
            destination[group][component] = {
                "q01": float(q01),
                "q99": float(q99),
                "count": int(count),
            }

        for (scope, group, component), source_parts in sorted(weighted_parts.items()):
            (q01, q99), count, _ = weighted_spool_quantiles(source_parts, reader_sampling_weights)
            destination = grouped if scope == "global" else embodiment_grouped
            destination[group][component] = {"q01": float(q01), "q99": float(q99), "count": count}

        def finalize_groups(values_by_group, *, allow_sparse=False):
            groups = {}
            for group, component_values in values_by_group.items():
                size = max(component_values) + 1
                if allow_sparse:
                    component_values = {idx: component_values.get(idx, {"q01": 0.0, "q99": 0.0, "count": 0})
                                        for idx in range(size)}
                groups[group] = {
                    "q01": [component_values[idx]["q01"] for idx in range(size)],
                    "q99": [component_values[idx]["q99"] for idx in range(size)],
                    "count": [component_values[idx]["count"] for idx in range(size)],
                }
            return groups

        groups = finalize_groups(grouped)
        embodiment_groups = finalize_groups(embodiment_grouped, allow_sparse=True)
        dataset_groups = {
            normalized_reader_metadata[reader_index]["name"]: finalize_groups(
                values_by_group
            )
            for reader_index, values_by_group in dataset_grouped.items()
        }

        nonzero_epsilon = 1e-8
        adjacent_datasets = {}
        magnitude_datasets = {}
        diagnostic_readers = (
            enumerate(normalized_reader_metadata) if include_diagnostics else ()
        )
        for reader_index, metadata in diagnostic_readers:
            fps = metadata["fps"]
            action_sampling = metadata["action_sampling"]
            step = float(action_sampling["step"])
            sampling = {
                "fps": fps,
                "mode": action_sampling["mode"],
                "step": step,
                "effective_fps": None if fps is None else float(fps / step),
                "dt_seconds": None if fps is None else float(step / fps),
            }
            gap_slots = {}
            magnitude_slots = {}
            reader_slot_config = getattr(
                readers[reader_index], "statistics_slot_config", slot_config
            )
            for slot_index, slot in enumerate(representation_slots(reader_slot_config)):
                target = _as_int_list(slot["target"])
                relation = slot.get("relation", "delta")
                is_rotation = relation == "rotation_delta"

                adjacent_key = ("adjacent", reader_index, slot_index)
                adjacent_width = 2 if is_rotation else len(target) + 1
                adjacent_matrices = _open_statistics_spool(
                    parts.get(adjacent_key, []),
                    width=adjacent_width,
                    key=adjacent_key,
                )
                component_summaries = []
                component_per_second = []
                if not is_rotation:
                    for local_dim, target_dim in enumerate(target):
                        summary = _diagnostic_summary(
                            _spool_column(adjacent_matrices, local_dim),
                            nonzero_epsilon=nonzero_epsilon,
                        )
                        component_summaries.append(
                            {
                                "local_dim": local_dim,
                                "target_dim": target_dim,
                                **summary,
                            }
                        )
                        if fps is not None:
                            component_per_second.append(
                                {
                                    "local_dim": local_dim,
                                    "target_dim": target_dim,
                                    **_scale_diagnostic_summary(
                                        summary, fps / step
                                    ),
                                }
                            )
                l2_column = 0 if is_rotation else len(target)
                slot_l2 = _diagnostic_summary(
                    _spool_column(adjacent_matrices, l2_column),
                    nonzero_epsilon=nonzero_epsilon,
                )
                gap_slot = {
                    "target": target,
                    "relation": relation,
                    "present_episode_count": int(
                        slot_present_episode_counts[(reader_index, slot_index)]
                    ),
                    "missing_episode_count": int(
                        slot_missing_episode_counts[(reader_index, slot_index)]
                    ),
                    "l2": slot_l2,
                }
                if not is_rotation:
                    gap_slot["component_abs"] = component_summaries
                rotation_geodesic = None
                if is_rotation:
                    rotation_geodesic = _diagnostic_summary(
                        _spool_column(adjacent_matrices, 1),
                        nonzero_epsilon=nonzero_epsilon,
                    )
                    gap_slot["rotation_geodesic_degrees"] = rotation_geodesic
                if fps is not None:
                    per_second = {
                        "l2": _scale_diagnostic_summary(
                            slot_l2, fps / step
                        ),
                    }
                    if not is_rotation:
                        per_second["component_abs"] = component_per_second
                    if rotation_geodesic is not None:
                        per_second["rotation_geodesic_degrees"] = (
                            _scale_diagnostic_summary(
                                rotation_geodesic, fps / step
                            )
                        )
                    gap_slot["per_second"] = per_second
                gap_slots[str(slot["name"])] = gap_slot
                del adjacent_matrices

                magnitude_key = ("magnitude", reader_index, slot_index)
                magnitude_matrices = _open_statistics_spool(
                    parts.get(magnitude_key, []),
                    width=action_horizon,
                    key=magnitude_key,
                )
                by_horizon = []
                for horizon_index in range(action_horizon):
                    horizon_values = _spool_column(
                        magnitude_matrices,
                        horizon_index,
                        drop_nonfinite=True,
                    )
                    by_horizon.append(
                        {
                            "horizon": horizon_index,
                            **_diagnostic_summary(
                                horizon_values,
                                nonzero_epsilon=nonzero_epsilon,
                            ),
                        }
                    )
                magnitude_slots[str(slot["name"])] = {
                    "target": target,
                    "relation": relation,
                    "metric": (
                        "rotation_geodesic_degrees"
                        if is_rotation
                        else "l2"
                    ),
                    "by_horizon": by_horizon,
                }
                del magnitude_matrices

            dataset_name = metadata["name"]
            adjacent_datasets[dataset_name] = {
                "sampling": sampling,
                "eligible_episode_count": int(
                    eligible_episode_counts[reader_index]
                ),
                "unique_transition_count": int(transition_counts[reader_index]),
                "slots": gap_slots,
            }
            magnitude_datasets[dataset_name] = {
                "sampling": sampling,
                "eligible_episode_count": int(
                    eligible_episode_counts[reader_index]
                ),
                "sampled_chunk_count": int(sampled_chunk_counts[reader_index]),
                "slots": magnitude_slots,
            }

        diagnostics = {
            "adjacent_step_gap": {
                "version": ACTION_DIAGNOSTICS_VERSION,
                "used_for_training": False,
                "used_for_normalization": False,
                "coordinate_space": (
                    "post_source_encoding_post_slot_encoding_post_relation_"
                    "post_clip_pre_q01_q99"
                ),
                "aggregation": "unique_sampled_source_time_pairs",
                "transition_ownership": (
                    "each distinct real sampled time pair is assigned once "
                    "across overlapping legal training chunks"
                ),
                "padding": "excluded",
                "nonzero_epsilon": nonzero_epsilon,
                "datasets": adjacent_datasets,
            },
            "magnitude_by_horizon": {
                "version": ACTION_DIAGNOSTICS_VERSION,
                "used_for_training": False,
                "used_for_normalization": False,
                "coordinate_space": (
                    "post_source_encoding_post_slot_encoding_post_relation_"
                    "post_clip_pre_q01_q99"
                ),
                "aggregation": "all_training_chunks_all_valid_positions",
                "padding": "excluded",
                "nonzero_epsilon": nonzero_epsilon,
                "datasets": magnitude_datasets,
            },
        }

    normalization_aggregation = {
        str(slot["name"]): UnifiedSlotCodec._normalization(slot).get(
            "aggregation", "chunks"
        )
        for slot in representation_slots(slot_config)
        if UnifiedSlotCodec._normalization(slot).get("type", "none") != "none"
    }
    aggregation_modes = set(normalization_aggregation.values())
    if aggregation_modes == {"chunks"}:
        aggregation = "all_chunks_all_valid_horizon_positions"
    elif aggregation_modes == {"frames"}:
        aggregation = "all_frames_once_per_episode"
    else:
        aggregation = "configured_per_slot"
    result = {
        "version": 1,
        "normalization": "q01_q99_to_minus_one_one_unclipped",
        "aggregation": aggregation,
        "normalization_aggregation": normalization_aggregation,
        "action_horizon": int(action_horizon),
        "max_padding_fraction": float(max_padding_fraction),
        "action_sampling_origin": ACTION_SAMPLING_ORIGIN,
        "source_action_samplings": {
            metadata["name"]: metadata["action_sampling"]
            for metadata in normalized_reader_metadata
        },
        "slot_config": slot_config,
        "groups": groups,
        "dataset_groups": dataset_groups,
    }
    if embodiment_groups:
        result["embodiment_groups"] = embodiment_groups
    if include_diagnostics:
        result["diagnostics"] = diagnostics
    if _uses_wrist_actions(slot_config):
        result["wrist_hand_xyz_representation"] = WRIST_HAND_XYZ_REPRESENTATION
    temp_output = output_path.with_suffix(output_path.suffix + ".tmp")
    temp_output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    os.replace(temp_output, output_path)
    for dataset_name, dataset in diagnostics["adjacent_step_gap"]["datasets"].items():
        print(
            f"Unified action diagnostics [{dataset_name}]: "
            f"{dataset['eligible_episode_count']} eligible episodes, "
            f"{dataset['unique_transition_count']} unique adjacent transitions",
            flush=True,
        )
    return result
