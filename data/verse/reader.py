from __future__ import annotations

import io
import json
import os
import weakref
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


_LANCE_SESSION_KEY = None
_LANCE_SESSION = None
_LIVE_READERS = weakref.WeakSet()
_ACTIVE_READERS = OrderedDict()
_ACTIVE_READERS_PID = None


def _positive_env_int(name: str):
    value = os.environ.get(name)
    if value is None or value == "":
        return None
    parsed = int(value)
    if parsed == 0:
        return None
    if parsed < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return parsed


def _process_lance_session(lance):
    """Share one bounded index/metadata cache across this process's sources."""
    global _LANCE_SESSION_KEY, _LANCE_SESSION
    budget = _positive_env_int("UAM_VERSE_LANCE_CACHE_MIB")
    if budget is None:
        return None
    key = (os.getpid(), budget)
    if key != _LANCE_SESSION_KEY:
        total = budget * 1024 * 1024
        index_bytes = total // 4
        _LANCE_SESSION = lance.Session(
            index_cache_size_bytes=index_bytes,
            metadata_cache_size_bytes=total - index_bytes,
        )
        _LANCE_SESSION_KEY = key
    return _LANCE_SESSION


def _touch_process_reader(reader):
    """Bound hot source caches across the process."""
    global _ACTIVE_READERS_PID
    _LIVE_READERS.add(reader)
    pid = os.getpid()
    if _ACTIVE_READERS_PID != pid:
        _ACTIVE_READERS.clear()
        _ACTIVE_READERS_PID = pid
    limit = _positive_env_int("UAM_VERSE_ACTIVE_READERS_MAX")
    if limit is None:
        return
    key = id(reader)
    _ACTIVE_READERS[key] = weakref.ref(reader)
    _ACTIVE_READERS.move_to_end(key)
    while len(_ACTIVE_READERS) > limit:
        _, ref = _ACTIVE_READERS.popitem(last=False)
        old = ref()
        if old is not None:
            if os.environ.get("UAM_VERSE_KEEP_LANCE_TABLES") == "1":
                old._close_decoders()
                old._episode_cache.clear()
            else:
                old.close()


def recycle_process_reader_resources():
    """Release reopenable resources; retain episode metadata and sample cursors."""
    global _LANCE_SESSION, _LANCE_SESSION_KEY
    readers = [r for r in _LIVE_READERS if r._owner_pid == os.getpid()]
    if os.environ.get("UAM_VERSE_KEEP_LANCE_SESSION") == "1":
        for reader in readers:
            reader._close_decoders()
            reader._episode_cache.clear()
        return len(readers)
    for reader in readers:
        reader.close()
    _ACTIVE_READERS.clear()
    _LANCE_SESSION = None
    _LANCE_SESSION_KEY = None
    return len(readers)


def _import_lance():
    try:
        import lance
    except ImportError as exc:
        raise ImportError(
            "Verse datasets require the 'pylance' package (import name: lance)."
        ) from exc
    return lance


def _projected_value(row: dict[str, Any], key: str):
    """Read both Lance's dotted projection and a nested struct result."""

    if key in row:
        return row[key]
    current: Any = row
    for part in key.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


class VideoDecodeError(ValueError):
    """A requested video frame could not be decoded; reject this sample."""


class VerseFlowLanceReader:
    """Version-pinned reader for the custom VerseFlow Lance release format.

    The metadata tables are loaded once. Lance handles and PyAV decoders are
    process-local, so every DataLoader worker gets its own bounded decoder LRU.
    Frame rows use the published episode/frame indices and are checked against
    the release invariant ``global_index == from_global_index + frame_index``.
    """

    TABLE_NAMES = ("frames", "episodes", "videos")

    def __init__(
        self,
        data_dir: str | os.PathLike[str],
        *,
        manifest_file: str | None = None,
        lance_versions: dict[str, int] | None = None,
        decoder_cache_size: int = 8,
        video_backend: str = "pyav",
        validate_release: bool = True,
    ):
        self.data_dir = Path(data_dir).expanduser().resolve()
        if not self.data_dir.is_dir():
            raise FileNotFoundError(
                f"Verse dataset directory does not exist: {self.data_dir}"
            )
        if video_backend not in {"pyav", "av"}:
            raise ValueError("VerseFlow video_backend currently supports only 'pyav'")
        if decoder_cache_size < 1:
            raise ValueError("decoder_cache_size must be at least 1")

        self.video_backend = video_backend
        self.decoder_cache_size = int(decoder_cache_size)
        self.manifest_path = self._find_manifest(manifest_file)
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("format") not in {None, "verseflow-lance"}:
            raise ValueError(
                f"Unsupported Verse format {manifest.get('format')!r} in {self.manifest_path}"
            )

        versions_block = manifest.get("versions")
        manifest_versions = manifest.get("lance_versions")
        if manifest_versions is None and isinstance(versions_block, dict):
            manifest_versions = versions_block.get("lance", versions_block)
        self.lance_versions = {
            name: int(version)
            for name, version in dict(lance_versions or manifest_versions or {}).items()
            if name in self.TABLE_NAMES
        }
        if validate_release and set(self.lance_versions) != set(self.TABLE_NAMES):
            raise ValueError(
                f"{self.manifest_path} must pin frames/episodes/videos Lance versions"
            )

        # Avoid retaining large provenance arrays from the release manifest in
        # every distributed rank and DataLoader worker.
        self.info = {
            key: manifest[key]
            for key in (
                "format",
                "format_version",
                "name",
                "version",
                "target_fps",
                "features",
                "cameras",
                "profiles",
                "counts",
                "stats",
            )
            if key in manifest
        }
        self.frame_feature_keys = set(self.info.get("features", {}))
        self.camera_keys = set(self.info.get("cameras", {}))

        self._owner_pid: int | None = None
        self._frames = None
        self._episodes = None
        self._videos = None
        self._decoder_cache: OrderedDict[int, tuple[Any, Any, Any]] = OrderedDict()
        self._episode_cache: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._ensure_process_state()
        self._load_metadata()

    def _find_manifest(self, manifest_file: str | None) -> Path:
        candidates = [manifest_file] if manifest_file else ["dataset.json", "info.json"]
        for name in candidates:
            if not name:
                continue
            path = Path(name)
            if not path.is_absolute():
                path = self.data_dir / path
            if path.is_file():
                return path.resolve()
        raise FileNotFoundError(
            f"No release manifest found under {self.data_dir}; expected dataset.json or info.json"
        )

    def _open_table(self, name: str):
        lance = _import_lance()
        path = self.data_dir / f"{name}.lance"
        if not path.exists():
            raise FileNotFoundError(f"Missing Verse table: {path}")
        version = self.lance_versions.get(name)
        session = _process_lance_session(lance)
        kwargs = {} if session is None else {"session": session}
        return lance.dataset(str(path), version=version, **kwargs)

    def _ensure_process_state(self):
        pid = os.getpid()
        if self._owner_pid == pid and self._frames is not None:
            _touch_process_reader(self)
            return
        self._close_decoders()
        self._episode_cache = OrderedDict()
        self._frames = self._open_table("frames")
        self._episodes = self._open_table("episodes")
        self._videos = self._open_table("videos")
        self._owner_pid = pid
        _touch_process_reader(self)

    def _load_metadata(self):
        episode_columns = [
            name
            for name in (
                "episode_uid",
                "episode_index",
                "task",
                "tasks",
                "caption",
                "length",
                "from_global_index",
                "global_index",
                "last_global_index",
                "videos",
                "segments",
            )
            if name in self._episodes.schema.names
        ]
        # The lookup below is keyed explicitly by episode_index, so sorting the
        # nested episode metadata only adds startup work in every worker.
        self._episode_table = self._episodes.scanner(
            columns=episode_columns
        ).to_table()
        episode_ids = np.asarray(
            self._episode_table["episode_index"].to_numpy(), dtype=np.int64
        )
        episode_lengths = np.asarray(
            self._episode_table["length"].to_numpy(), dtype=np.int64
        )
        self._episode_row_by_index = {
            int(episode_index): row_index
            for row_index, episode_index in enumerate(episode_ids)
        }
        self.episode_lengths = {
            int(episode_index): int(length)
            for episode_index, length in zip(episode_ids, episode_lengths, strict=True)
        }

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_frames"] = None
        state["_episodes"] = None
        state["_videos"] = None
        state["_decoder_cache"] = OrderedDict()
        state["_episode_cache"] = OrderedDict()
        state["_owner_pid"] = None
        return state

    def _close_decoders(self):
        cache = getattr(self, "_decoder_cache", {})
        for blob, container, _ in cache.values():
            try:
                container.close()
            finally:
                try:
                    blob.close()
                except Exception:
                    pass
        self._decoder_cache = OrderedDict()

    def close(self):
        self._close_decoders()
        # Lance datasets do not expose an explicit close method.  Dropping the
        # process-local references before multiprocessing teardown lets their
        # native resources be released while the spawned interpreter is still
        # fully alive.  A later read can reopen them via _ensure_process_state.
        self._frames = None
        self._episodes = None
        self._videos = None
        self._owner_pid = None
        _ACTIVE_READERS.pop(id(self), None)

    def __del__(self):
        try:
            self._close_decoders()
        except Exception:
            pass

    @property
    def episode_ids(self) -> list[int]:
        return sorted(self._episode_row_by_index)

    def episode_record(self, episode_index: int) -> dict[str, Any]:
        episode_index = int(episode_index)
        cached = self._episode_cache.pop(episode_index, None)
        if cached is not None:
            self._episode_cache[episode_index] = cached
            return cached
        row_index = self._episode_row_by_index[episode_index]
        record = self._episode_table.slice(row_index, 1).to_pylist()[0]
        self._episode_cache[episode_index] = record
        while len(self._episode_cache) > 256:
            self._episode_cache.popitem(last=False)
        return record

    def has_frame_key(self, key: str) -> bool:
        if key in self.frame_feature_keys:
            return True
        self._ensure_process_state()
        field = self._frames.schema
        for part in key.split("."):
            try:
                field = field.field(part).type
            except (KeyError, TypeError, ValueError):
                return False
        return True

    def _global_index(self, episode_index: int, frame_index: int) -> int:
        record = self.episode_record(episode_index)
        frame_index = int(frame_index)
        length = int(record["length"])
        if not 0 <= frame_index < length:
            raise IndexError(
                f"frame_index {frame_index} is outside episode {episode_index} length {length}"
            )
        first_global_index = record.get("from_global_index", record.get("global_index"))
        if first_global_index is None:
            raise KeyError(
                "episodes.lance needs from_global_index (or global_index) for validation"
            )
        return int(first_global_index) + frame_index

    def read_frame_values(
        self,
        episode_index: int,
        frame_indices: Iterable[int],
        key: str,
    ) -> list[Any]:
        return self.read_frame_columns(episode_index, frame_indices, [key])[key]

    def read_frame_columns(
        self,
        episode_index: int,
        frame_indices: Iterable[int],
        keys: Iterable[str],
    ) -> dict[str, list[Any]]:
        """Project a shared frame window once; retain order and row validation."""
        self._ensure_process_state()
        keys = list(dict.fromkeys(keys))
        for key in keys:
            if not self.has_frame_key(key):
                raise KeyError(f"Missing Verse frame key: {key}")
        local_indices = [int(index) for index in frame_indices]
        if not local_indices or not keys:
            return {key: [] for key in keys}
        global_indices = [
            self._global_index(episode_index, index) for index in local_indices
        ]
        unique_global_indices = sorted(set(global_indices))
        if len(unique_global_indices) == 1:
            predicate = f"global_index = {unique_global_indices[0]}"
        elif (
            unique_global_indices[-1] - unique_global_indices[0] + 1
            == len(unique_global_indices)
        ):
            predicate = (
                f"global_index >= {unique_global_indices[0]} AND "
                f"global_index <= {unique_global_indices[-1]}"
            )
        else:
            predicate = "global_index IN (" + ",".join(
                str(index) for index in unique_global_indices
            ) + ")"
        table = self._frames.scanner(
            filter=predicate,
            columns=list(
                dict.fromkeys(
                    ["global_index", "episode_index", "frame_index", *keys]
                )
            ),
            late_materialization=True,
        ).to_table()
        rows_by_global = {
            int(row["global_index"]): row for row in table.to_pylist()
        }
        values = {key: [] for key in keys}
        for expected_local, expected_global in zip(
            local_indices, global_indices, strict=True
        ):
            if expected_global not in rows_by_global:
                raise KeyError(
                    f"Missing frame {expected_local} in episode {episode_index}"
                )
            row = rows_by_global[expected_global]
            if (
                int(row["global_index"]) != expected_global
                or int(row["episode_index"]) != int(episode_index)
                or int(row["frame_index"]) != expected_local
            ):
                raise RuntimeError(
                    "Verse release invariant failed: physical frame row no longer "
                    "matches global_index/episode_index/frame_index"
                )
            for key in keys:
                values[key].append(_projected_value(row, key))
        return values

    def read_frame_window(
        self,
        episode_index: int,
        base_index: int,
        key: str,
        offsets: Iterable[int],
        *,
        max_frame_index: int | None = None,
    ) -> np.ndarray:
        length = self.episode_lengths[int(episode_index)]
        upper = length - 1
        if max_frame_index is not None:
            upper = min(upper, int(max_frame_index))
        indices = [
            min(max(int(base_index) + int(offset), 0), upper) for offset in offsets
        ]
        values = self.read_frame_values(episode_index, indices, key)
        return np.asarray(values)

    def read_value(self, episode_index: int, frame_index: int, key: str):
        return self.read_frame_values(episode_index, [frame_index], key)[0]

    def resolve_video_key(self, key: str) -> str | None:
        if key.startswith("camera."):
            key = key[len("camera.") :]
        if not self.camera_keys or key in self.camera_keys:
            return key
        return None

    @staticmethod
    def _video_index(ref: dict[str, Any]) -> int:
        try:
            value = int(ref["video_index"])
        except KeyError as exc:
            raise KeyError(
                "VerseFlow 1.1 video references must contain video_index"
            ) from exc
        if value < 0:
            raise ValueError(f"video_index must be non-negative, got {value}")
        return value

    def _video_location(
        self, episode_index: int, frame_index: int, camera_key: str
    ) -> tuple[int, int]:
        all_refs = self.episode_record(episode_index).get("videos", [])
        refs = [
            ref for ref in all_refs if ref.get("camera_key") == camera_key
        ]
        if not refs:
            raise KeyError(
                f"Episode {episode_index} has no video for camera {camera_key!r}"
            )

        # Releases may use either representation here:
        #   * integer frame ranges: [from_timestamp, to_timestamp] inclusive;
        #   * seconds ranges: [from_timestamp, to_timestamp) at target_fps.
        # Infer the unit from the episode length before walking multiple chunks.
        remaining = int(frame_index)
        ranged_refs = [
            ref
            for ref in refs
            if "from_timestamp" in ref and "to_timestamp" in ref
        ]
        if len(ranged_refs) == len(refs):
            fps = float(getattr(self, "info", {}).get("target_fps", 0) or 0)
            episode_lengths = getattr(self, "episode_lengths", {})
            episode_length = int(episode_lengths[int(episode_index)]) if episode_lengths else -1
            integer_spans = [
                int(ref["to_timestamp"]) - int(ref["from_timestamp"]) + 1
                for ref in ranged_refs
            ]
            second_spans = [
                max(1, int(round(
                    (float(ref["to_timestamp"]) - float(ref["from_timestamp"])) * fps
                )))
                for ref in ranged_refs
            ] if fps > 0 else []
            # Some releases round timestamp endpoints independently, so their
            # FPS-derived span can differ from the episode length by a frame.
            # Choose the representation that agrees more closely with the
            # published episode length instead of demanding an exact match.
            uses_seconds = (
                bool(second_spans)
                and episode_length >= 0
                and abs(sum(second_spans) - episode_length)
                < abs(sum(integer_spans) - episode_length)
            )
            if uses_seconds:
                for ref, span in zip(ranged_refs, second_spans):
                    if remaining < span:
                        start = int(round(float(ref["from_timestamp"]) * fps))
                        return self._video_index(ref), start + remaining
                    remaining -= span
                raise IndexError(
                    f"Episode frame {frame_index} is outside camera {camera_key!r} spans"
                )
            for ref in ranged_refs:
                start = int(ref["from_timestamp"])
                span = int(ref["to_timestamp"]) - start + 1
                if remaining < span:
                    return (
                        self._video_index(ref),
                        start + remaining,
                    )
                remaining -= span
            raise IndexError(
                f"Episode frame {frame_index} is outside camera {camera_key!r} spans"
            )

        # A single-span reference stores the source video's starting frame.
        ref = refs[0]
        start = int(ref.get("from_frame_index", ref.get("from_timestamp", 0)))
        return (
            self._video_index(ref),
            start + int(frame_index),
        )

    def _decoder(self, video_index: int):
        self._ensure_process_state()
        video_index = int(video_index)
        if video_index < 0:
            raise ValueError(f"video_index must be non-negative, got {video_index}")
        decoder_threads = int(os.environ.get("UAM_VIDEO_DECODER_THREADS", "0"))
        if decoder_threads < 0:
            raise ValueError("UAM_VIDEO_DECODER_THREADS must be non-negative")
        preload_limit = int(os.environ.get("UAM_VIDEO_PRELOAD_MAX_MB", "0")) * 1024 * 1024
        if preload_limit < 0:
            raise ValueError("UAM_VIDEO_PRELOAD_MAX_MB must be non-negative")
        cached = self._decoder_cache.pop(video_index, None)
        if cached is not None:
            self._decoder_cache[video_index] = cached
            return cached
        try:
            import av
        except ImportError as exc:
            raise ImportError("Verse video decoding requires the 'av' package") from exc

        blob = self._videos.take_blobs(
            "video_bytes", indices=[video_index]
        )[0]
        if blob is None:
            raise ValueError(f"Empty video blob at video_index={video_index}")
        # Bound memory by the existing per-reader decoder LRU. Large/unknown
        # blobs keep lazy IO; small compressed videos avoid many remote seeks.
        size_fn = getattr(blob, "size", None)
        if preload_limit and callable(size_fn) and size_fn() <= preload_limit:
            try:
                payload = blob.read()
            finally:
                blob.close()
            blob = io.BytesIO(payload)
        container = av.open(blob)
        stream = container.streams.video[0]
        # 0 preserves FFmpeg's default. In many-worker jobs, AV1's automatic
        # pool can otherwise create hundreds of threads per cached video.
        if decoder_threads:
            stream.codec_context.thread_count = decoder_threads
        entry = (blob, container, stream)
        self._decoder_cache[video_index] = entry
        cap = _positive_env_int("UAM_VERSE_DECODER_CACHE_MAX")
        max_decoders = (
            min(self.decoder_cache_size, cap) if cap is not None else self.decoder_cache_size
        )
        while len(self._decoder_cache) > max_decoders:
            _, (old_blob, old_container, _) = self._decoder_cache.popitem(
                last=False
            )
            try:
                old_container.close()
            finally:
                old_blob.close()
        return entry

    @staticmethod
    def _decode_timestamp(entry, video_timestamp: int) -> np.ndarray:
        _, container, stream = entry
        fps = float(stream.average_rate)
        target_seconds = float(video_timestamp) / fps
        time_base = float(stream.time_base)
        container.seek(
            int(target_seconds / time_base),
            stream=stream,
            backward=True,
            any_frame=False,
        )
        closest = None
        closest_difference = float("inf")
        for frame in container.decode(video=0):
            frame_seconds = float(frame.pts * time_base)
            difference = abs(frame_seconds - target_seconds)
            if difference < closest_difference:
                closest = frame
                closest_difference = difference
            elif closest is not None:
                break
        if closest is None:
            raise VideoDecodeError(
                f"Unable to decode video timestamp {video_timestamp} at {fps} FPS"
            )
        return closest.to_ndarray(format="rgb24")

    @classmethod
    def _decode_timestamps(cls, entry, video_timestamps) -> list[np.ndarray]:
        """Share decoding only when FFmpeg seeks to the same key packet.

        Seeking/demuxing a packet is cheap compared with decoding a long GOP.
        Probe each distinct target so distant targets never force a sequential
        scan of the intervening video. Equal seek landing points also preserve
        the legacy nearest-frame search domain, including VFR/keyframe edges.
        """
        timestamps = list(video_timestamps)
        unique = list(dict.fromkeys(timestamps))
        if len(unique) <= 1:
            decoded = {t: cls._decode_timestamp(entry, t) for t in unique}
            return [decoded[t] for t in timestamps]
        _, container, stream = entry
        fps = float(stream.average_rate)
        time_base = float(stream.time_base)
        groups = {}
        for timestamp in unique:
            container.seek(
                int((float(timestamp) / fps) / time_base),
                stream=stream, backward=True, any_frame=False,
            )
            packet = next(container.demux(stream), None)
            # Some demuxers do not expose reliable key-packet metadata. Keep
            # their original per-target behavior instead of guessing a GOP.
            if (packet is None or not packet.is_keyframe
                    or (packet.pts is None and packet.dts is None)):
                return [cls._decode_timestamp(entry, t) for t in timestamps]
            key = (packet.pos, packet.pts, packet.dts)
            groups.setdefault(key, []).append(timestamp)

        decoded = {}
        for group in groups.values():
            if len(group) == 1:
                decoded[group[0]] = cls._decode_timestamp(entry, group[0])
                continue
            container.seek(
                int((float(group[0]) / fps) / time_base),
                stream=stream, backward=True, any_frame=False,
            )
            targets = {t: float(t) / fps for t in group}
            closest = {}
            differences = dict.fromkeys(group, float("inf"))
            pending = set(group)
            # Match the independent legacy searches, including strict '<'
            # (ties choose the earlier decoded frame) and EOF behavior.
            for frame in container.decode(video=0):
                seconds = float(frame.pts * time_base)
                for timestamp in tuple(pending):
                    difference = abs(seconds - targets[timestamp])
                    if difference < differences[timestamp]:
                        closest[timestamp] = frame
                        differences[timestamp] = difference
                    elif timestamp in closest:
                        decoded[timestamp] = closest.pop(timestamp).to_ndarray(
                            format="rgb24"
                        )
                        pending.remove(timestamp)
                if not pending:
                    break
            for timestamp in pending:
                if timestamp not in closest:
                    raise VideoDecodeError(
                        f"Unable to decode video timestamp {timestamp} at {fps} FPS"
                    )
                decoded[timestamp] = closest[timestamp].to_ndarray(format="rgb24")
        return [decoded[t] for t in timestamps]

    def _read_video_requests(self, video, timestamps, episode_index, camera_key, *, batch):
        try:
            entry = self._decoder(video)
            if batch:
                return self._decode_timestamps(entry, timestamps)
            return [self._decode_timestamp(entry, t) for t in timestamps]
        except VideoDecodeError as exc:
            # Discard a failed decoder so a subsequent sample opens it afresh.
            # Do not turn unrelated schema/configuration ValueErrors into skips.
            entry = self._decoder_cache.pop(video, None)
            if entry is not None:
                for resource in (entry[1], entry[0]):
                    try:
                        resource.close()
                    except Exception:
                        pass  # Preserve the original decode error and its context.
            raise VideoDecodeError(
                f"data_dir={self.data_dir} episode={episode_index} "
                f"camera={camera_key!r} video_index={video} "
                f"timestamps={timestamps}: {exc}"
            ) from exc

    def read_video_frames(
        self,
        episode_index: int,
        base_index: int,
        camera_key: str,
        offsets: Iterable[int],
    ) -> list[np.ndarray]:
        """Return ordered RGB frames without stacking different video shapes.

        A camera can span multiple blobs with different resolutions. Sample
        prefetch must keep those frames separate until their image transforms.
        """
        length = self.episode_lengths[int(episode_index)]
        locations = []
        for offset in offsets:
            frame_index = min(max(int(base_index) + int(offset), 0), length - 1)
            video_index, video_timestamp = self._video_location(
                episode_index, frame_index, camera_key
            )
            locations.append((video_index, video_timestamp))
        if os.environ.get("UAM_VIDEO_BATCH_DECODE", "1") == "0":
            return [
                self._read_video_requests(
                    video, [timestamp], episode_index, camera_key, batch=False
                )[0]
                for video, timestamp in locations
            ]
        by_video = {}
        for position, (video, timestamp) in enumerate(locations):
            by_video.setdefault(video, []).append((position, timestamp))
        frames = [None] * len(locations)
        for video, requests in by_video.items():
            images = self._read_video_requests(
                video, [timestamp for _, timestamp in requests],
                episode_index, camera_key, batch=True,
            )
            for (position, _), image in zip(requests, images):
                frames[position] = image
        return frames

    def read_video_window(
        self,
        episode_index: int,
        base_index: int,
        camera_key: str,
        offsets: Iterable[int],
    ) -> np.ndarray:
        # Preserve the existing stacked-window API for its original callers.
        return np.asarray(self.read_video_frames(
            episode_index, base_index, camera_key, offsets
        ))
