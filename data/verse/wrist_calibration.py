"""Shared wrist calibration parsing, TCP offset adjustment, and encoding helpers.

Convention:
- ``T_camera_tcp`` is a 4x4 homogeneous transform mapping points from TCP to wrist camera.
- ``tcp_offset`` is a 3D translation in metres along stored TCP local XYZ:
  ``T_used = T_stored @ Translation(tcp_offset)``.
- Encoded extrinsic is 9D: ``[tx, ty, tz, r00, r01, r02, r10, r11, r12]``
  (translation in metres + row-major first two rows of rotation).
- Encoded intrinsic is normalized pinhole 4D:
  ``[fx / W, fy / H, 2 * cx / W - 1, 2 * cy / H - 1]``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..action_space import matrix9_to_rot6d

WRIST_SIDES: tuple[str, str] = ("right", "left")
WRIST_SIDE_TO_ID: dict[str, int] = {"right": 0, "left": 1}
WRIST_EXTRINSIC_DIM = 9
WRIST_INTRINSIC_DIM = 4


def validate_wrist_tcp_offset(value: Any) -> list[float]:
    """Validate a 3D TCP-local translation offset in metres within [-1, 1]."""
    if value is None:
        return [0.0, 0.0, 0.0]
    if (
        not isinstance(value, (list, tuple, np.ndarray))
        or len(value) != 3
        or any(
            isinstance(x, (bool, np.bool_))
            or not isinstance(x, (int, float, np.integer, np.floating))
            or not math.isfinite(float(x))
            or abs(float(x)) > 1.0
            for x in value
        )
    ):
        raise ValueError(
            "wrist tcp_offset must be 3 finite numbers in [-1, 1] metres along stored TCP local XYZ"
        )
    return [float(x) for x in value]


def apply_wrist_tcp_offset(matrix: Any, tcp_offset: Any = None) -> np.ndarray:
    """Return ``T_stored @ Translation(tcp_offset)`` as float64 without mutating input."""
    delta = np.asarray(validate_wrist_tcp_offset(tcp_offset), dtype=np.float64)
    result = np.asarray(matrix, dtype=np.float64).copy()
    if result.shape != (4, 4) or not np.isfinite(result).all():
        raise ValueError("T_camera_tcp must be a finite 4x4 matrix")
    if np.any(delta):
        result[:3, 3] = result[:3, 3] + result[:3, :3] @ delta
    return result


def _parse_numeric_vector(raw: Any, width: int) -> np.ndarray | None:
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if arr.size != width or not np.isfinite(arr).all():
        return None
    return arr


def parse_wrist_extrinsic_matrix(
    raw: Any,
    *,
    convention: str = "T_camera_tcp",
    tcp_offset: Any = None,
) -> np.ndarray | None:
    """Validate a raw 4x4 wrist extrinsic and apply ``tcp_offset``.

    Returns a float64 (4, 4) ``T_camera_tcp`` matrix, or ``None`` if the raw
    value is missing, non-finite, non-homogeneous, or not a valid SO(3) pose.
    """
    if convention != "T_camera_tcp":
        raise ValueError(f"Unsupported wrist extrinsic convention: {convention!r}")
    vec = _parse_numeric_vector(raw, 16)
    if vec is None:
        return None
    mat = vec.reshape(4, 4)
    rot = mat[:3, :3]
    with np.errstate(over="ignore", invalid="ignore"):
        hom_ok = np.allclose(mat[3], (0.0, 0.0, 0.0, 1.0), atol=1e-5, rtol=0.0)
        orth_ok = np.allclose(rot.T @ rot, np.eye(3), atol=1e-4, rtol=0.0)
        det_ok = np.isclose(np.linalg.det(rot), 1.0, atol=1e-4, rtol=0.0)
    if not (hom_ok and orth_ok and det_ok):
        return None
    return apply_wrist_tcp_offset(mat, tcp_offset)


def parse_wrist_extrinsic_batch(
    raw_values: Sequence[Any],
    *,
    convention: str = "T_camera_tcp",
    tcp_offset: Any = None,
) -> np.ndarray:
    """Vectorized validation + ``tcp_offset`` application for an episode of 4x4 extrinsics.

    Returns a float32 ``(N, 4, 4)`` array with ``np.nan`` rows wherever an entry
    is missing, non-finite, non-homogeneous, or not a valid SO(3) pose. Matches
    :func:`parse_wrist_extrinsic_matrix` row-for-row.
    """
    if convention != "T_camera_tcp":
        raise ValueError(f"Unsupported wrist extrinsic convention: {convention!r}")
    n = len(raw_values)
    out = np.full((n, 4, 4), np.nan, dtype=np.float32)
    if n == 0:
        return out
    delta = np.asarray(validate_wrist_tcp_offset(tcp_offset), dtype=np.float64)
    has_delta = bool(np.any(delta))
    try:
        arr = np.asarray(raw_values, dtype=np.float64)
        if arr.ndim < 2 or arr.shape[0] != n or arr.size != n * 16:
            raise ValueError("ragged")
        mats = arr.reshape(n, 4, 4).copy()
    except (TypeError, ValueError):
        for row_idx, raw_val in enumerate(raw_values):
            parsed = parse_wrist_extrinsic_matrix(
                raw_val, convention=convention, tcp_offset=tcp_offset
            )
            if parsed is not None:
                out[row_idx] = parsed.astype(np.float32)
        return out
    finite = np.isfinite(mats).all(axis=(1, 2))
    if not finite.any():
        return out
    valid_idx = np.flatnonzero(finite)
    sub = mats[valid_idx]
    rot = sub[:, :3, :3]
    with np.errstate(over="ignore", invalid="ignore"):
        hom_ok = np.max(np.abs(sub[:, 3, :] - np.array([0.0, 0.0, 0.0, 1.0])), axis=1) <= 1e-5
        gram = np.einsum("nji,njk->nik", rot, rot)
        orth_ok = np.max(np.abs(gram - np.eye(3)), axis=(1, 2)) <= 1e-4
        det_ok = np.abs(np.linalg.det(rot) - 1.0) <= 1e-4
    keep = hom_ok & orth_ok & det_ok
    if not keep.any():
        return out
    kept_idx = valid_idx[keep]
    kept_mats = sub[keep]
    if has_delta:
        kept_mats[:, :3, 3] = kept_mats[:, :3, 3] + np.einsum("nij,j->ni", kept_mats[:, :3, :3], delta)
    out[kept_idx] = kept_mats.astype(np.float32)
    return out


def encode_wrist_extrinsic_3_6d(matrix: Any) -> np.ndarray:
    """Encode a validated 4x4 ``T_camera_tcp`` as 9D ``[xyz_m, rot6d_rows01]`` float32."""
    mat = np.asarray(matrix, dtype=np.float32)
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise ValueError("Expected finite 4x4 matrix for wrist extrinsic encoding")
    out = np.empty((WRIST_EXTRINSIC_DIM,), dtype=np.float32)
    out[:3] = mat[:3, 3]
    out[3:9] = matrix9_to_rot6d(mat[:3, :3])
    return out


def parse_wrist_intrinsic_4d(
    raw_k: Any,
    *,
    image_size: Sequence[int] | None = None,
    raw_image_size: Any = None,
    actual_image_size: Sequence[int] | None = None,
) -> np.ndarray | None:
    """Validate a 3x3 pinhole matrix + image size and encode as normalized 4D float32.

    Returns ``None`` if missing, invalid, or inconsistent with ``actual_image_size``.
    """
    vec_k = _parse_numeric_vector(raw_k, 9)
    if vec_k is None:
        return None
    k_mat = vec_k.reshape(3, 3)
    if not (
        k_mat[0, 0] > 0.0
        and k_mat[1, 1] > 0.0
        and np.allclose(k_mat[2], (0.0, 0.0, 1.0), atol=1e-6, rtol=0.0)
    ):
        return None
    size_source = raw_image_size if raw_image_size is not None else image_size
    size_vec = _parse_numeric_vector(size_source, 2)
    if size_vec is None or not (np.all(size_vec > 0.0) and np.all(size_vec == np.floor(size_vec))):
        return None
    width, height = int(size_vec[0]), int(size_vec[1])
    if actual_image_size is not None and tuple(map(int, actual_image_size)) != (width, height):
        return None
    w, h = float(width), float(height)
    out = np.asarray(
        [
            k_mat[0, 0] / w,
            k_mat[1, 1] / h,
            2.0 * k_mat[0, 2] / w - 1.0,
            2.0 * k_mat[1, 2] / h - 1.0,
        ],
        dtype=np.float32,
    )
    if not np.isfinite(out).all() or not (out[:2] > 0.0).all():
        return None
    return out


def wrist_sequence_overrides_from_legacy(wrist_camera: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Convert legacy ``wrist_camera: {left, right}`` config to clean ``sequence`` overrides.

    Produces entries for ``wrist_extrinsic_{right,left}`` and ``wrist_intrinsic_{right,left}``
    only for configured sides (omitting zero ``tcp_offset`` when it equals ``[0, 0, 0]``).
    """
    if not isinstance(wrist_camera, Mapping):
        return {}
    extr_overrides: dict[str, dict[str, Any]] = {}
    intr_overrides: dict[str, dict[str, Any]] = {}
    for side in WRIST_SIDES:
        entry = wrist_camera.get(side)
        if not isinstance(entry, Mapping):
            continue
        extr = entry.get("extrinsic")
        if isinstance(extr, Mapping) and extr.get("key"):
            extr_item: dict[str, Any] = {"key": extr["key"]}
            conv = extr.get("convention")
            if conv and conv != "T_camera_tcp":
                extr_item["convention"] = conv
            off = validate_wrist_tcp_offset(extr.get("wrist_camera_tcp_offset"))
            if any(off):
                extr_item["tcp_offset"] = off
            extr_overrides[f"wrist_extrinsic_{side}"] = extr_item
        intr = entry.get("intrinsic")
        if isinstance(intr, Mapping) and intr.get("key"):
            intr_item: dict[str, Any] = {"key": intr["key"]}
            if intr.get("image_size_key"):
                intr_item["image_size_key"] = intr["image_size_key"]
            elif intr.get("image_size") is not None:
                intr_item["image_size"] = list(intr["image_size"])
            intr_overrides[f"wrist_intrinsic_{side}"] = intr_item
    return {**extr_overrides, **intr_overrides}


def legacy_wrist_camera_from_sequence(
    sequence: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
) -> dict[str, dict[str, Any] | None] | None:
    """Reconstruct ``{left, right}`` wrist metadata from ``sequence`` items for tools/viewers."""
    if sequence is None:
        return None
    if isinstance(sequence, Mapping):
        by_name = {k: v for k, v in sequence.items() if isinstance(v, Mapping)}
    else:
        by_name = {
            item["name"]: item
            for item in sequence
            if isinstance(item, Mapping) and item.get("name")
        }
    views = {"right": "vit_2", "left": "vit_3"}
    result: dict[str, dict[str, Any] | None] = {"left": None, "right": None}
    has_any = False
    for side in ("left", "right"):
        extr = by_name.get(f"wrist_extrinsic_{side}")
        intr = by_name.get(f"wrist_intrinsic_{side}")
        extr_key = extr.get("key") if isinstance(extr, Mapping) else None
        intr_key = intr.get("key") if isinstance(intr, Mapping) else None
        if not extr_key and not intr_key:
            continue
        view_name = (
            (extr.get("view") if isinstance(extr, Mapping) else None)
            or (intr.get("view") if isinstance(intr, Mapping) else None)
            or views[side]
        )
        cam_item = by_name.get(view_name)
        cam_key = cam_item.get("key") if isinstance(cam_item, Mapping) else None
        if isinstance(cam_key, list):
            cam_key = cam_key[0] if cam_key else None
        intr_obj: dict[str, Any] = {"key": intr_key}
        if isinstance(intr, Mapping):
            if intr.get("image_size_key"):
                intr_obj["image_size_key"] = intr["image_size_key"]
            if intr.get("image_size") is not None:
                intr_obj["image_size"] = list(intr["image_size"])
        extr_obj: dict[str, Any] = {
            "key": extr_key,
            "convention": (extr.get("convention") if isinstance(extr, Mapping) else None) or "T_camera_tcp",
            "wrist_camera_tcp_offset": validate_wrist_tcp_offset(
                extr.get("tcp_offset") if isinstance(extr, Mapping) else None
            ),
        }
        result[side] = {
            "camera_key": cam_key,
            "intrinsic": intr_obj,
            "extrinsic": extr_obj,
        }
        has_any = True
    return result if has_any else None


def extract_wrist_extrinsic_specs(
    sequence_items: Sequence[Mapping[str, Any]],
    *,
    legacy_wrist_camera: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract active per-side wrist extrinsic specs from normalized sequence items.

    Falls back to ``legacy_wrist_camera`` only when the sequence has no
    ``wrist_extrinsic`` items with configured keys.
    """
    specs: dict[str, dict[str, Any]] = {}
    for item in sequence_items:
        if item.get("type") != "wrist_extrinsic":
            continue
        side = item.get("side")
        if side not in WRIST_SIDE_TO_ID:
            raise ValueError(f"wrist_extrinsic item {item.get('name')!r} needs side in ('right', 'left')")
        key = item.get("key")
        if not key:
            continue
        if side in specs:
            raise ValueError(f"Duplicate wrist_extrinsic item for side {side!r}")
        specs[side] = {
            "key": key,
            "convention": item.get("convention", "T_camera_tcp"),
            "tcp_offset": validate_wrist_tcp_offset(item.get("tcp_offset")),
            "view": item.get("view"),
            "name": item.get("name"),
        }
    if not specs and isinstance(legacy_wrist_camera, Mapping):
        for side in WRIST_SIDES:
            entry = legacy_wrist_camera.get(side)
            if not isinstance(entry, Mapping):
                continue
            extr = entry.get("extrinsic")
            if isinstance(extr, Mapping) and extr.get("key"):
                specs[side] = {
                    "key": extr["key"],
                    "convention": extr.get("convention", "T_camera_tcp"),
                    "tcp_offset": validate_wrist_tcp_offset(extr.get("wrist_camera_tcp_offset")),
                    "view": "vit_2" if side == "right" else "vit_3",
                    "name": f"wrist_extrinsic_{side}",
                }
    return specs
