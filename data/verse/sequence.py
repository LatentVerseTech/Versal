from __future__ import annotations

from collections.abc import Mapping, Sequence

from .text import default_text_config, validate_text_config


DEFAULT_SEQUENCE = {
    "vit_1": {
        "type": "vit_image",
        "key": "exterior_1",
        "random_mask": False,
        "optional": False,
    },
    "vit_2": {
        "type": "vit_image",
        "key": "wrist",
        "random_mask": True,
        "optional": True,
    },
    "vit_3": {
        "type": "vit_image",
        "key": None,
        "random_mask": True,
        "optional": True,
    },
    "text": {
        "type": "text",
        "concise_key": "subtask.subtask.1",
        "detail_key": "subtask.subtask.0",
        "instruction_key": "episode.task",
        "random_mask": True,
        **default_text_config(),
    },
    "vae_1": {
        "type": "vae_image",
        "key": "exterior_1",
        "random_mask": False,
        "optional": False,
        "position_advance": 1,
    },
    "wm_target": {
        "type": "vae_image",
        "key": "exterior_1",
        "frame": "subtask_end",
        "loss": True,
        "condition": False,
        "noise_type": "noised_image",
        "attention_mode": "noise",
        "position_advance": 0,
    },
}

SEQUENCE_ORDER = (
    "vit_0",
    "vit_1",
    "vit_2",
    "vit_3",
    "text",
    "vae_1",
    "wm_target",
    "intrinsic",
    "wrist_extrinsic_right",
    "wrist_extrinsic_left",
    "wrist_intrinsic_right",
    "wrist_intrinsic_left",
    "proprio",
    "action",
)


def merge_config(base: Mapping | None, override: Mapping | None) -> dict:
    merged = dict(base or {})
    merged.update(dict(override or {}))
    return merged


def _merge_sequence_config(base, override):
    if override is None:
        return base
    if (
        isinstance(base, Sequence)
        and not isinstance(base, (str, bytes))
        and isinstance(override, Mapping)
    ):
        # An explicitly ordered group sequence can still receive the existing
        # name-based per-source overrides without forcing every source to copy
        # the complete list.
        merged = [dict(entry) for entry in base]
        positions = {
            entry.get("name"): index
            for index, entry in enumerate(merged)
            if entry.get("name") is not None
        }
        for name, value in override.items():
            if isinstance(value, str) or (
                isinstance(value, Sequence) and not isinstance(value, Mapping)
            ):
                value = {"key": value}
            if not isinstance(value, Mapping):
                raise TypeError(f"Sequence override {name!r} must be a key or mapping")
            if name in positions:
                merged[positions[name]] = merge_config(merged[positions[name]], value)
            else:
                raise KeyError(
                    f"Sequence override {name!r} does not match any group item; "
                    "use a complete ordered source sequence to change topology"
                )
        return merged
    if not isinstance(base, Mapping) or not isinstance(override, Mapping):
        return override
    merged = {
        name: dict(value) if isinstance(value, Mapping) else value
        for name, value in base.items()
    }
    for name, value in override.items():
        if isinstance(merged.get(name), Mapping) and isinstance(value, Mapping):
            merged[name] = merge_config(merged[name], value)
        elif name not in merged:
            raise KeyError(
                f"Sequence override {name!r} does not match any group item; "
                "use a complete ordered source sequence to change topology"
            )
        else:
            merged[name] = value
    return merged


def normalize_sequence_config(sequence_config: Mapping | Sequence | None) -> list[dict]:
    """Normalize a named sequence mapping or an explicitly ordered list."""

    if sequence_config is None:
        sequence_config = DEFAULT_SEQUENCE
    if isinstance(sequence_config, Mapping):
        names = [name for name in SEQUENCE_ORDER if name in sequence_config]
        names.extend(name for name in sequence_config if name not in names)
        entries = []
        for name in names:
            value = sequence_config[name]
            if isinstance(value, str) or (
                isinstance(value, Sequence) and not isinstance(value, Mapping)
            ):
                value = {"key": value}
            if not isinstance(value, Mapping):
                raise TypeError(f"Sequence item {name!r} must be a key or mapping")
            entry = dict(value)
            entry.setdefault("name", name)
            entries.append(entry)
    elif isinstance(sequence_config, Sequence) and not isinstance(sequence_config, str):
        entries = [dict(entry) for entry in sequence_config]
    else:
        raise TypeError("sequence must be a mapping or a list")
    if not entries:
        raise ValueError("sequence must contain at least one item")

    normalized = []
    for index, entry in enumerate(entries):
        name = entry.setdefault("name", f"item_{index}")
        item_type = entry.get("type")
        if item_type is None:
            if name.startswith("vit"):
                item_type = "vit_image"
            elif name.startswith("vae"):
                item_type = "vae_image"
            elif name.startswith("wrist_extrinsic"):
                item_type = "wrist_extrinsic"
            elif name.startswith("wrist_intrinsic"):
                item_type = "wrist_intrinsic"
            elif name in {"text", "action", "proprio", "intrinsic"}:
                item_type = name
        item_type = {"vit": "vit_image", "vae": "vae_image"}.get(item_type, item_type)
        if item_type not in {
            "vit_image",
            "vae_image",
            "text",
            "action",
            "proprio",
            "intrinsic",
            "wrist_extrinsic",
            "wrist_intrinsic",
        }:
            raise ValueError(f"Unsupported sequence type for {name!r}: {item_type!r}")
        entry["type"] = item_type
        entry.setdefault("loss", item_type == "action")
        attention_mode = entry.get("attention_mode")
        if attention_mode is not None and attention_mode not in {
            "causal",
            "full",
            "noise",
        }:
            raise ValueError(
                f"Unsupported attention_mode for {name!r}: {attention_mode!r}"
            )
        if "position_advance" in entry and int(entry["position_advance"]) < 0:
            raise ValueError(f"position_advance for {name!r} must be non-negative")
        entry.setdefault("split_start", True)
        entry.setdefault("split_end", True)
        if not isinstance(entry["split_start"], bool) or not isinstance(
            entry["split_end"], bool
        ):
            raise TypeError(
                f"split_start/split_end for {name!r} must be booleans"
            )
        entry.setdefault("random_mask", name in {"vit_2", "vit_3", "text"})
        entry.setdefault(
            "optional",
            name in {"vit_2", "vit_3"} or item_type in {"wrist_extrinsic", "wrist_intrinsic"},
        )
        if item_type in {"vit_image", "intrinsic", "wrist_extrinsic", "wrist_intrinsic", "proprio"} and entry["loss"]:
            raise ValueError(f"Sequence item {name!r} of type {item_type!r} cannot carry loss")
        if item_type in {"wrist_extrinsic", "wrist_intrinsic"}:
            side = entry.get("side")
            if side is None:
                if name.endswith("_right"):
                    side = "right"
                elif name.endswith("_left"):
                    side = "left"
            if side not in {"right", "left"}:
                raise ValueError(
                    f"Sequence item {name!r} of type {item_type!r} requires side in ('right', 'left')"
                )
            entry["side"] = side
            if item_type == "wrist_extrinsic":
                entry.setdefault("convention", "T_camera_tcp")
                if entry["convention"] != "T_camera_tcp":
                    raise ValueError(
                        f"Unsupported wrist_extrinsic convention for {name!r}: {entry['convention']!r}"
                    )
                entry.setdefault("encoding", "t_camera_tcp_3_6d")
                if entry["encoding"] != "t_camera_tcp_3_6d":
                    raise ValueError(
                        f"Unsupported wrist_extrinsic encoding for {name!r}: {entry['encoding']!r}"
                    )
                from .wrist_calibration import validate_wrist_tcp_offset
                entry["tcp_offset"] = validate_wrist_tcp_offset(entry.get("tcp_offset"))
            else:
                entry.setdefault("encoding", "normalized_pinhole_4d")
                if entry["encoding"] != "normalized_pinhole_4d":
                    raise ValueError(
                        f"Unsupported wrist_intrinsic encoding for {name!r}: {entry['encoding']!r}"
                    )
                size = entry.get("image_size")
                if size is not None and (
                    not isinstance(size, Sequence)
                    or isinstance(size, (str, bytes))
                    or len(size) != 2
                    or any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in size)
                ):
                    raise ValueError(
                        f"Sequence item {name!r} image_size must be [width, height] positive ints or null"
                    )
        if item_type == "vae_image":
            # VAE conditioning dropout is implemented, so an explicit
            # random_mask value must survive normalization. Optional VAE views
            # are not implemented by the reader; reject them instead of
            # silently changing the saved configuration.
            entry.setdefault("random_mask", False)
            if entry.get("optional", False):
                raise ValueError(
                    f"Optional VAE sequence item {name!r} is not supported"
                )
            entry.setdefault("optional", False)
            entry.setdefault("condition", not bool(entry["loss"]))
            if not entry["loss"] and not entry["condition"]:
                raise ValueError(
                    f"VAE sequence item {name!r} needs loss=true or condition=true"
                )
        if item_type == "text":
            # Old saved sequences remain readable by autoinference. Training
            # validates every text item against the current schema separately.
            if "render" in entry or "sampling" in entry:
                validate_text_config(entry)
            elif entry.get("missing_text_policy", "instruction") not in {"instruction", "resample", "error"}:
                raise ValueError(
                    f"Unsupported missing_text_policy for {name!r}"
                )
        normalized.append(entry)

    for entry in normalized:
        boundary = entry.get("end_boundary")
        if boundary is None:
            continue
        if entry["type"] != "action" or "clamp_to_subtask" in entry:
            raise ValueError("end_boundary belongs to action and replaces clamp_to_subtask")
        windows = {f"{item['name']}.window" for item in normalized
                   if item["type"] == "text" and "sampling" in item}
        if (boundary.get("window_ref") not in windows
                or boundary.get("subtask") != "last"
                or boundary.get("anchor") != "end"
                or boundary.get("inclusive", True) is not True):
            raise ValueError("Invalid action end_boundary or unresolved text window")

    # One attention mode applies to an entire packed split. PackedDataset only
    # consumes the opener's mode, so validating/propagating it here prevents a
    # continuation field from looking configurable while being ignored.
    default_modes = {
        "vit_image": "full",
        "text": "causal",
        "vae_image": None,
        "intrinsic": "full",
        "wrist_extrinsic": "full",
        "wrist_intrinsic": "full",
        "proprio": "full",
        "action": "full",
    }
    open_name = None
    open_mode = None
    contains_action = any(item["type"] == "action" for item in normalized)
    for entry in normalized:
        name = entry["name"]
        split_start = entry["split_start"]
        split_end = entry["split_end"]

        if split_start:
            if open_name is not None:
                raise ValueError(
                    f"Sequence item {name!r} starts a new split before "
                    f"split {open_name!r} is closed"
                )
            mode = entry.get("attention_mode")
            if mode is None:
                mode = default_modes[entry["type"]]
                if entry["type"] == "vae_image":
                    mode = "noise" if entry["loss"] else "full"
                entry["attention_mode"] = mode
            open_name = name
            open_mode = mode
        else:
            if open_name is None:
                raise ValueError(
                    f"Sequence item {name!r} continues a split, but no split is open"
                )
            mode = entry.get("attention_mode")
            if mode is None:
                mode = open_mode
                entry["attention_mode"] = mode
            elif mode != open_mode:
                raise ValueError(
                    f"Sequence item {name!r} configures attention_mode={mode!r}, "
                    f"but split {open_name!r} uses {open_mode!r}"
                )

        allowed_modes = {
            "vit_image": {"causal", "full"},
            "text": {"causal"},
            "intrinsic": {"full"},
            "wrist_extrinsic": {"full"},
            "wrist_intrinsic": {"full"},
            "proprio": {"full"},
            "action": {"full"},
        }
        if entry["type"] == "vae_image":
            allowed = {"noise", "full"} if entry["loss"] else {"full"}
            if contains_action and entry["loss"]:
                allowed = {"noise"}
        else:
            allowed = allowed_modes[entry["type"]]
        if entry["attention_mode"] not in allowed:
            expected = ", ".join(sorted(allowed))
            raise ValueError(
                f"Sequence item {name!r} of type {entry['type']!r} requires "
                f"attention_mode in {{{expected}}}, got "
                f"{entry['attention_mode']!r}"
            )

        is_middle_optional_wrist = (
            not split_start
            and not split_end
            and entry["type"] in {"wrist_extrinsic", "wrist_intrinsic"}
        )
        if (
            not (split_start and split_end)
            and not is_middle_optional_wrist
            and (entry.get("random_mask", False) or entry.get("optional", False))
        ):
            raise ValueError(
                f"Droppable sequence item {name!r} cannot participate in a "
                "multi-item split"
            )

        if split_end:
            open_name = None
            open_mode = None

    if open_name is not None:
        raise ValueError(f"Sequence split {open_name!r} is not closed")
    return normalized


def resolve_sequence_config(group_sequence=None, source_sequence=None) -> list[dict]:
    """Resolve source overrides; unspecified vit_0/VAE keys inherit vit_1.key."""

    sequence = normalize_sequence_config(
        _merge_sequence_config(
            DEFAULT_SEQUENCE if group_sequence is None else group_sequence,
            source_sequence,
        )
    )
    vit_key = next(
        (
            item.get("key")
            for item in sequence
            if item["name"] == "vit_1" and item["type"] == "vit_image"
        ),
        None,
    )
    for item in sequence:
        inherits_primary_key = item["type"] == "vae_image" or (
            item["type"] == "vit_image" and item["name"] == "vit_0"
        )
        if inherits_primary_key and item.get("key") is None:
            item["key"] = list(vit_key) if isinstance(vit_key, (list, tuple)) else vit_key
    return sequence


def wm_inference_sequence(sequence_config) -> list[dict]:
    """Return the configured WM condition prefix plus its first image target.

    Training-only positions after the VAE loss target (for example VPP-style
    pure noise, intrinsic, proprio and action) are not prefilled during image
    generation. The inferencer consumes the retained loss item as the output
    position rather than treating it as another input image.
    """

    inference_sequence = []
    for item in normalize_sequence_config(sequence_config):
        if item["type"] == "vae_image" and item["loss"]:
            inference_sequence.append(item)
            break
        if item["loss"]:
            continue
        if item["type"] in {"intrinsic", "wrist_extrinsic", "wrist_intrinsic", "proprio", "action"}:
            continue
        if item["type"] == "vae_image" and not item.get("condition", True):
            continue
        inference_sequence.append(item)
    return inference_sequence
