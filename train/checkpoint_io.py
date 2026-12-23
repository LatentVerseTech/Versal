"""Bounded-memory checkpoint IO and transactional full-training snapshots.

Validation checks serialization structure and expected files, without reading all
weight/optimizer payloads into RAM. It is not a bit-rot checksum of every tensor.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import uuid
import zipfile

MANIFEST = "checkpoint_manifest.json"
STAGING = re.compile(r"^\.(\d+)\.incomplete$")
DISCARDED = re.compile(r"^\.discarded-(?:\d+|\.\d+\.incomplete)-[0-9a-f]{32}$")
OPTIMIZER = re.compile(r"^optimizer\.(\d{5})-of-(\d{5})\.pt$")


@contextmanager
def checkpoint_lock(root):
    """One writer/scanner per experiment; never remove a live writer's staging."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".checkpoint.lock").open("a+b") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Checkpoint save/scan already active in {root}") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def stream_safetensors(tensors, filename, chunk_bytes=8 * 1024 * 1024):
    """Write a standard single-file safetensors checkpoint without bytes copies.

    CPU contiguous tensors stay alive during writing. The NumPy uint8 view and
    memoryview share their storage, including BF16 and scalar tensors.
    """
    import torch

    if sys.byteorder != "little":
        raise RuntimeError("Streaming checkpoint writer requires little-endian CPU")
    if chunk_bytes < 1:
        raise ValueError("chunk_bytes must be positive")
    dtype_names = {"float64": "F64", "float32": "F32", "float16": "F16",
                   "bfloat16": "BF16", "int64": "I64", "int32": "I32",
                   "int16": "I16", "int8": "I8", "uint8": "U8", "bool": "BOOL",
                   "float8_e4m3fn": "F8_E4M3", "float8_e5m2": "F8_E5M2"}
    header = {}
    offset = 0
    for name in sorted(tensors, key=lambda key: (-tensors[key].element_size(), key)):
        tensor = tensors[name]
        if not isinstance(name, str) or name == "__metadata__":
            raise ValueError(f"Invalid tensor name {name!r}")
        if (tensor.device.type != "cpu" or tensor.layout != torch.strided
                or not tensor.is_contiguous()):
            raise ValueError(f"{name}: expected a contiguous CPU tensor")
        dtype = dtype_names.get(str(tensor.dtype).removeprefix("torch."))
        if dtype is None:
            raise ValueError(f"Unsupported checkpoint dtype: {tensor.dtype}")
        size = tensor.numel() * tensor.element_size()
        header[name] = dict(dtype=dtype, shape=list(tensor.shape),
                            data_offsets=[offset, offset + size])
        offset += size
    encoded = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode()
    encoded += b" " * (-len(encoded) % 8)
    filename = Path(filename)
    temporary = filename.with_name(filename.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with temporary.open("xb", buffering=0) as stream:
            def write_all(data):
                view = memoryview(data)
                while view:
                    size = stream.write(view)
                    if not size:
                        raise OSError("Short checkpoint write")
                    view = view[size:]
            write_all(struct.pack("<Q", len(encoded)))
            write_all(encoded)
            for name in header:
                raw = memoryview(tensors[name].detach().reshape(-1).view(torch.uint8).numpy())
                for start in range(0, len(raw), chunk_bytes):
                    write_all(raw[start:start + chunk_bytes])
                del raw
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, filename)
        _sync_directory(filename.parent)
    finally:
        temporary.unlink(missing_ok=True)


def save_torch_state(value, filename):
    import torch
    # Directory remains unpublished until every rank has flushed its shard.
    with open(filename, "wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())


@dataclass(frozen=True)
class CheckpointStatus:
    complete: bool
    reason: str = ""
    shards: int = 0


class InvalidCheckpoint(ValueError):
    pass


def _safetensors_header(path):
    from safetensors import safe_open, SafetensorError
    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            if not handle.keys():
                raise InvalidCheckpoint(f"{path.name}: empty weight dictionary")
            # Rust validates offsets/shapes and the complete file length. No get_tensor.
        with path.open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            header = stream.read(size)
        return hashlib.sha256(header).hexdigest()
    except (SafetensorError, ValueError, struct.error) as exc:
        if any(token in str(exc).lower() for token in (
                "ioerror", "i/o error", "permission denied", "cannot allocate", "out of memory",
                "unknown variant", "unsupported")):
            raise RuntimeError(f"Cannot safely validate {path}: {exc}") from exc
        raise InvalidCheckpoint(f"{path.name}: {exc}") from exc


def _torch_metadata(path):
    import pickle
    import torch
    try:
        with path.open("rb") as stream:
            if stream.read(1) == b"\x80":
                raise RuntimeError(f"Cannot safely validate legacy non-ZIP checkpoint {path}; not deleting")
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if not any(x.filename.endswith("/data.pkl") for x in entries):
                raise InvalidCheckpoint(f"{path.name}: missing data.pkl")
            with path.open("rb") as stream:
                for entry in entries:
                    if entry.compress_type != zipfile.ZIP_STORED:
                        raise RuntimeError(f"{path.name}: unsupported compressed storage; not deleting")
                    stream.seek(entry.header_offset)
                    local = stream.read(30)
                    if len(local) != 30 or local[:4] != b"PK\x03\x04":
                        raise InvalidCheckpoint(f"{path.name}: invalid local ZIP header")
                    name_len, extra_len = struct.unpack_from("<HH", local, 26)
                    if entry.header_offset + 30 + name_len + extra_len + entry.compress_size > archive.start_dir:
                        raise InvalidCheckpoint(f"{path.name}: truncated ZIP record")
        # mmap avoids copying storage payloads before converting tensors to meta.
        return torch.load(path, map_location="meta", mmap=True, weights_only=True)
    except (zipfile.BadZipFile, EOFError, pickle.UnpicklingError, RuntimeError) as exc:
        # An unavailable deserializer is not proof of corruption: never delete it.
        if "Unsupported global" in str(exc) or "not a ZIP archive" in str(exc):
            raise RuntimeError(f"Cannot safely validate legacy checkpoint {path}: {exc}") from exc
        if isinstance(exc, RuntimeError) and not any(token in str(exc).lower() for token in (
                "pytorchstreamreader", "unexpected eof", "invalid header", "invalid magic",
                "out of bounds", "archive is corrupted")):
            raise  # Resource exhaustion / unsupported runtime is not file corruption.
        raise InvalidCheckpoint(f"{path.name}: {exc}") from exc


def _checkpoint_entries(path):
    """Supplement cached object-store directory listings with exact lookups.

    Rank-local writes can be readable by name before readdir exposes them.
    Missing/corrupt files still go through the same strict validation below.
    """
    entries = {p.name: p for p in path.iterdir()}
    expected = {"model.safetensors", "ema.safetensors", "scheduler.pt", "data_status.pt",
                "training_state.json", "fsdp_layout.json", "qwen35_inference_config.json", MANIFEST}
    totals = {int(m[2]) for name in entries if (m := OPTIMIZER.fullmatch(name))}
    if len(totals) == 1:
        count = totals.pop()
        expected.update(f"optimizer.{rank:05d}-of-{count:05d}.pt" for rank in range(count))
    for name in expected - entries.keys():
        candidate = path / name
        try:
            candidate.lstat()
        except FileNotFoundError:
            continue
        entries[name] = candidate
    return [entries[name] for name in sorted(entries)]


def inspect_checkpoint(path, *, allow_staging=False):
    """Validate legacy snapshots too; transient IO/permission errors propagate."""
    path = Path(path)
    if path.is_symlink() or not path.is_dir():
        return CheckpointStatus(False, "not a real checkpoint directory")
    step = STAGING.fullmatch(path.name) if allow_staging else None
    step = int(step[1]) if step else int(path.name) if path.name.isdigit() else None
    if step is None:
        return CheckpointStatus(False, "not a numeric checkpoint")
    try:
        entries = _checkpoint_entries(path)
        names = {p.name for p in entries}
        has_ema = True
        if "training_state.json" in names:
            state = json.loads((path / "training_state.json").read_text())
            if not isinstance(state, dict) or type(state.get("completed_steps")) is not int or state["completed_steps"] not in (step, step + 1):
                raise InvalidCheckpoint("training step disagrees with directory")
            has_ema = bool(state.get("has_ema", True))
        weight_files = ("model.safetensors", "ema.safetensors") if has_ema else ("model.safetensors",)
        for name in (*weight_files, "scheduler.pt", "data_status.pt"):
            if name not in names:
                raise InvalidCheckpoint(f"missing {name}")
        for p in entries:
            if p.is_symlink():
                raise RuntimeError(f"Refusing validation/cleanup of symlink in {path}: {p.name}")
        headers = {name: _safetensors_header(path / name) for name in weight_files}
        shards = [OPTIMIZER.fullmatch(name) for name in names if name.startswith("optimizer.")]
        if not shards or any(m is None for m in shards):
            raise InvalidCheckpoint("missing or malformed optimizer shards")
        totals = {int(m[2]) for m in shards}
        if len(totals) != 1:
            raise InvalidCheckpoint("mixed optimizer shard counts")
        count = totals.pop()
        if count < 1 or len(shards) != count or {int(m[1]) for m in shards} != set(range(count)):
            raise InvalidCheckpoint(f"optimizer shard set incomplete (expected {count})")
        for m in shards:
            state = _torch_metadata(path / m[0])
            if (not isinstance(state, dict) or not isinstance(state.get("state"), dict)
                    or not isinstance(state.get("param_groups"), list) or not state["param_groups"]
                    or any(not isinstance(g, dict) or "params" not in g for g in state["param_groups"])):
                raise InvalidCheckpoint(f"{m[0]}: invalid optimizer structure")
            del state
        scheduler = _torch_metadata(path / "scheduler.pt")
        if not isinstance(scheduler, dict) or "last_epoch" not in scheduler:
            raise InvalidCheckpoint("invalid scheduler state")
        data = _torch_metadata(path / "data_status.pt")
        if not isinstance(data, list) or len(data) < count:
            raise InvalidCheckpoint("invalid/incomplete per-rank data state")
        if "fsdp_layout.json" in names:
            layout = json.loads((path / "fsdp_layout.json").read_text())
            if not isinstance(layout, dict) or layout.get("wrap") not in ("layer", "root"):
                raise InvalidCheckpoint("invalid FSDP layout")
        if "qwen35_inference_config.json" in names:
            config = json.loads((path / "qwen35_inference_config.json").read_text())
            if not isinstance(config, dict) or config.get("model_family") != "uam_qwen35":
                raise InvalidCheckpoint("invalid Qwen inference metadata")
        if MANIFEST in names:
            manifest = json.loads((path / MANIFEST).read_text())
            if not isinstance(manifest, dict):
                raise InvalidCheckpoint("invalid completion manifest")
            if manifest.get("version") != 1:
                raise RuntimeError(f"Unsupported manifest version in {path}; not deleting")
            if manifest.get("step") != step or manifest.get("optimizer_shards") != count:
                raise InvalidCheckpoint("completion manifest step/shards mismatch")
            files = manifest.get("files", {})
            required = {*weight_files, "scheduler.pt", "data_status.pt",
                        "training_state.json", "fsdp_layout.json", *(m[0] for m in shards)}
            if not isinstance(files, dict) or not required <= files.keys():
                raise InvalidCheckpoint("completion manifest omits required files")
            for name, spec in files.items():
                if Path(name).name != name or not isinstance(spec, dict):
                    raise InvalidCheckpoint("invalid manifest entry")
                p = path / name
                if not p.is_file() or p.stat().st_size != spec.get("size"):
                    raise InvalidCheckpoint(f"manifest file missing/size changed: {name}")
                if name in headers and spec.get("header_sha256") != headers[name]:
                    raise InvalidCheckpoint(f"weight header changed: {name}")
        return CheckpointStatus(True, shards=count)
    except (InvalidCheckpoint, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return CheckpointStatus(False, str(exc))


def begin_checkpoint(parent, step):
    """Caller holds the experiment lock until publication; same-filesystem rename."""
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    final = parent / f"{step:07d}"
    if final.exists() or final.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint {final}")
    stage = parent / f".{step:07d}.incomplete"
    if stage.exists() or stage.is_symlink():
        raise FileExistsError(f"Unpublished checkpoint needs startup cleanup: {stage}")
    stage.mkdir()
    return stage


def publish_checkpoint(stage, step):
    stage = Path(stage)
    if stage.name != f".{step:07d}.incomplete":
        raise ValueError("Unexpected checkpoint staging directory")
    status = inspect_checkpoint(stage, allow_staging=True)
    if not status.complete:
        raise InvalidCheckpoint(f"Cannot publish {stage}: {status.reason}")
    for required in ("training_state.json", "fsdp_layout.json"):
        if not (stage / required).is_file():
            raise InvalidCheckpoint(f"Cannot publish without {required}")
    files = {}
    for p in _checkpoint_entries(stage):
        if p.is_file() and p.name != MANIFEST:
            with p.open("rb") as stream:
                os.fsync(stream.fileno())
            entry = {"size": p.stat().st_size}
            if p.suffix == ".safetensors":
                entry["header_sha256"] = _safetensors_header(p)
            files[p.name] = entry
    write_json(stage / MANIFEST, dict(version=1, step=int(step), optimizer_shards=status.shards, files=files))
    _sync_directory(stage)
    final = stage.parent / f"{step:07d}"
    if final.exists() or final.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {final}")
    os.rename(stage, final)
    _sync_directory(final.parent)
    return final


def _fingerprint(path):
    return [(p.name, p.lstat().st_ino, p.lstat().st_size, p.lstat().st_mtime_ns)
            for p in _checkpoint_entries(path)]


def latest_complete_checkpoint(roots, *, logger=None, cleanup=False):
    """Caller holds the run lock. Only direct numeric/staging dirs are considered.

    Legacy numeric snapshots need no manifest. A staging directory is recoverable
    only after its completion manifest was flushed. IO/compatibility failures
    propagate, rather than treating unreadable files as safe to delete.
    """
    candidates = []

    def remove(path, reason):
        if logger:
            logger.warning("Removing incomplete checkpoint %s: %s", path, reason)
        removed = path.with_name(".discarded-" + path.name + "-" + uuid.uuid4().hex)
        os.rename(path, removed)
        _sync_directory(path.parent)
        shutil.rmtree(removed)

    for root in dict.fromkeys(str(Path(r).resolve()) for r in roots):
        root = Path(root)
        if not root.exists():
            continue
        # Numeric dirs first: an invalid target must not hide a completed stage.
        paths = sorted(root.iterdir(), key=lambda p: (not p.name.isdigit(), p.name))
        for path in paths:
            if path.is_symlink() or not path.is_dir():
                continue
            if DISCARDED.fullmatch(path.name):
                if cleanup:
                    if logger:
                        logger.warning("Finishing interrupted checkpoint removal: %s", path)
                    shutil.rmtree(path)
                    _sync_directory(root)
                continue
            staging = STAGING.fullmatch(path.name)
            if not path.name.isdigit() and not staging:
                continue
            if logger:
                logger.info("Validating training checkpoint: %s", path)
            before = _fingerprint(path)
            status = (inspect_checkpoint(path, allow_staging=True)
                      if staging and (path / MANIFEST).is_file()
                      else CheckpointStatus(False, "unpublished interrupted save") if staging
                      else inspect_checkpoint(path))
            if _fingerprint(path) != before:
                raise RuntimeError(f"Checkpoint changed during validation: {path}; not deleting")
            if status.complete and staging:
                final = path.parent / f"{int(staging[1]):07d}"
                if final.exists() or final.is_symlink():
                    # Never remove a complete stage because of a conflicting target.
                    if logger:
                        logger.warning("Preserving completed staging checkpoint %s; target exists", path)
                    continue
                if not cleanup:
                    continue
                os.rename(path, final)
                _sync_directory(root)
                if logger:
                    logger.info("Recovered completed checkpoint %s", final)
                path = final
            if status.complete:
                candidates.append(path)
            elif cleanup:
                remove(path, status.reason)
            elif logger:
                logger.warning("Skipping incomplete checkpoint %s: %s", path, status.reason)
    selected = str(max(candidates, key=lambda p: (int(p.name), str(p)))) if candidates else None
    if logger:
        logger.info("Latest complete training checkpoint: %s", selected)
    return selected


def rank_zero_call(function):
    """Broadcast a small rank-0 result or IO error, so peers do not wait forever."""
    import torch.distributed as dist
    message = [None]
    if dist.get_rank() == 0:
        try:
            message[0] = (True, function())
        except Exception as exc:
            message[0] = (False, f"{type(exc).__name__}: {exc}")
    dist.broadcast_object_list(message, src=0)
    ok, value = message[0]
    if not ok:
        raise RuntimeError(f"Checkpoint operation failed on rank 0: {value}")
    return value


def all_rank_call(function):
    """Synchronize ordinary local IO errors before the next FSDP collective."""
    import torch.distributed as dist
    error = None
    try:
        function()
    except Exception as exc:
        error = f"rank {dist.get_rank()}: {type(exc).__name__}: {exc}"
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    errors = [error for error in errors if error is not None]
    if errors:
        raise RuntimeError("Checkpoint operation failed: " + "; ".join(errors))
