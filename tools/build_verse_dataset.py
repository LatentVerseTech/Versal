#!/usr/bin/env python3
"""Reference VerseFlow Lance dataset builder for Versal post-training.

Creates a valid VerseFlow Lance directory (`info.json`, `episodes.lance`,
`frames.lance`, `videos.lance`) that plugs directly into Versal's
`VerseIterableDataset` and post-training scripts.

Usage:
    # Build a small synthetic dataset for end-to-end verification / benchmarking:
    python tools/build_verse_dataset.py --output /tmp/versal_demo_dataset --synthetic
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
from pathlib import Path
from typing import Any

import av
import lance
import numpy as np
import pyarrow as pa


def encode_rgb_frames_to_mp4(frames: list[np.ndarray], fps: int = 30) -> bytes:
    """Encode a list of RGB uint8 [H, W, 3] frames to an in-memory MP4 blob."""
    if not frames:
        raise ValueError("frames must be non-empty")
    height, width = frames[0].shape[:2]
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for idx, rgb in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = idx
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buf.getvalue()


def _nest_dotted_row(row: dict[str, Any]) -> dict[str, Any]:
    """Convert dotted keys into nested dicts so Lance stores valid struct columns."""
    nested: dict[str, Any] = {}
    for key, value in row.items():
        if "." not in key:
            nested[key] = value
            continue
        parts = key.split(".")
        cursor = nested
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = value
    return nested


def write_verse_dataset(
    output_dir: str | Path,
    *,
    episodes: list[dict[str, Any]],
    frames_rows: list[dict[str, Any]],
    video_blobs: list[bytes],
    target_fps: float = 30.0,
    cameras: list[str] | None = None,
    dataset_name: str = "custom_dataset",
    overwrite: bool = False,
) -> Path:
    """Write a version-pinned VerseFlow Lance release directory."""
    out = Path(output_dir).expanduser().resolve()
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"{out} already exists (pass --overwrite to replace)")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Write videos.lance with Lance blob encoding on `video_bytes`.
    video_schema = pa.schema(
        [
            pa.field("video_index", pa.int64()),
            pa.field(
                "video_bytes",
                pa.large_binary(),
                metadata={"lance-encoding:blob": "true"},
            ),
        ]
    )
    video_table = pa.table(
        {
            "video_index": pa.array(list(range(len(video_blobs))), type=pa.int64()),
            "video_bytes": pa.array(video_blobs, type=pa.large_binary()),
        },
        schema=video_schema,
    )
    videos_ds = lance.write_dataset(video_table, str(out / "videos.lance"))

    # 2. Write episodes.lance.
    episodes_table = pa.Table.from_pylist(episodes)
    episodes_ds = lance.write_dataset(episodes_table, str(out / "episodes.lance"))

    # 3. Write frames.lance with nested struct fields for dotted feature keys.
    flat_feature_keys = sorted(
        {
            k
            for row in frames_rows[:1]
            for k in row.keys()
            if k not in {"global_index", "episode_index", "frame_index", "timestamp"}
        }
    )
    frames_table = pa.Table.from_pylist([_nest_dotted_row(r) for r in frames_rows])
    frames_ds = lance.write_dataset(frames_table, str(out / "frames.lance"))

    # 4. Write pinned release manifest `info.json`.
    manifest = {
        "format": "verseflow-lance",
        "format_version": 1,
        "name": dataset_name,
        "target_fps": float(target_fps),
        "cameras": list(cameras or []),
        "features": {name: {"dtype": "float32"} for name in flat_feature_keys},
        "counts": {
            "episodes": len(episodes),
            "frames": len(frames_rows),
            "videos": len(video_blobs),
        },
        "lance_versions": {
            "frames": int(frames_ds.version),
            "episodes": int(episodes_ds.version),
            "videos": int(videos_ds.version),
        },
    }
    (out / "info.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


def build_synthetic_dataset(
    output_dir: str | Path,
    *,
    num_episodes: int = 8,
    frames_per_episode: int = 64,
    fps: int = 30,
    width: int = 256,
    height: int = 256,
    overwrite: bool = False,
) -> Path:
    """Create a synthetic bimanual 38/20 Verse/Lance dataset for quick testing."""
    rng = np.random.default_rng(42)
    camera_keys = [
        "observation.images.top",
        "observation.images.right_wrist",
        "observation.images.left_wrist",
    ]
    intrinsic_k = np.array(
        [[256.0, 0.0, width / 2.0], [0.0, 256.0, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    ).reshape(-1).tolist()
    wrist_extrinsic = np.eye(4, dtype=np.float32).reshape(-1).tolist()

    episodes: list[dict[str, Any]] = []
    frames_rows: list[dict[str, Any]] = []
    video_blobs: list[bytes] = []
    global_idx = 0

    tasks = [
        "pick up the red block and place it on the mat",
        "open the drawer and grasp the bottle",
        "move the cup to the center of the table",
        "fold the cloth neatly on the desk",
    ]

    for ep in range(num_episodes):
        task_text = tasks[ep % len(tasks)]
        ep_videos: list[dict[str, Any]] = []
        for cam_idx, cam_key in enumerate(camera_keys):
            base_color = rng.integers(30, 220, size=(3,), dtype=np.uint8)
            rgb_frames = []
            for t in range(frames_per_episode):
                img = np.broadcast_to(base_color, (height, width, 3)).copy()
                cx = int((t / max(frames_per_episode - 1, 1)) * (width - 48)) + 24
                cy = int(height // 2 + 20 * np.sin(t * 0.2 + cam_idx))
                img[max(0, cy - 16):min(height, cy + 16), max(0, cx - 16):min(width, cx + 16)] = [240, 80, 60]
                rgb_frames.append(img)
            vid_idx = len(video_blobs)
            video_blobs.append(encode_rgb_frames_to_mp4(rgb_frames, fps=fps))
            ep_videos.append(
                {
                    "camera_key": cam_key,
                    "video_index": vid_idx,
                    "from_timestamp": 0,
                    "to_timestamp": frames_per_episode - 1,
                }
            )

        from_global = global_idx
        for t in range(frames_per_episode):
            phase = t / float(fps)
            r_xyz = np.array([0.2 + 0.05 * np.sin(phase), -0.15, 0.45 + 0.03 * np.cos(phase)], dtype=np.float32)
            l_xyz = np.array([-0.2 + 0.05 * np.cos(phase), -0.15, 0.45 + 0.03 * np.sin(phase)], dtype=np.float32)
            rot_eye = np.eye(3, dtype=np.float32).reshape(-1)
            r_grip = np.array([float(0.5 + 0.4 * np.sin(phase))], dtype=np.float32)
            l_grip = np.array([float(0.5 + 0.4 * np.cos(phase))], dtype=np.float32)

            r_state = np.concatenate([r_xyz, rot_eye, r_grip]).tolist()
            l_state = np.concatenate([l_xyz, rot_eye, l_grip]).tolist()
            r_act = np.concatenate([r_xyz + 0.005, rot_eye, r_grip]).tolist()
            l_act = np.concatenate([l_xyz + 0.005, rot_eye, l_grip]).tolist()

            frames_rows.append(
                {
                    "global_index": global_idx,
                    "episode_index": ep,
                    "frame_index": t,
                    "timestamp": float(t) / float(fps),
                    "observation.state.right.xyz_mat_g": r_state,
                    "observation.state.left.xyz_mat_g": l_state,
                    "action.right.xyz_mat_g": r_act,
                    "action.left.xyz_mat_g": l_act,
                    "calibration.camera_top.intrinsic": intrinsic_k,
                    "calibration.camera_right_wrist.intrinsic": intrinsic_k,
                    "calibration.camera_left_wrist.intrinsic": intrinsic_k,
                    "calibration.camera_right_wrist.extrinsic_tcp": wrist_extrinsic,
                    "calibration.camera_left_wrist.extrinsic_tcp": wrist_extrinsic,
                }
            )
            global_idx += 1

        episodes.append(
            {
                "episode_uid": f"ep_{ep:06d}",
                "episode_index": ep,
                "task": task_text,
                "length": frames_per_episode,
                "from_global_index": from_global,
                "last_global_index": global_idx - 1,
                "videos": ep_videos,
                "segments": [
                    {
                        "segment_index": 0,
                        "start_frame_index": 0,
                        "end_frame_index": frames_per_episode - 1,
                        "concise_caption": task_text,
                        "detail_caption": f"Robot executes: {task_text}",
                    }
                ],
            }
        )

    return write_verse_dataset(
        output_dir,
        episodes=episodes,
        frames_rows=frames_rows,
        video_blobs=video_blobs,
        target_fps=float(fps),
        cameras=camera_keys,
        dataset_name="synthetic_demo",
        overwrite=overwrite,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output VerseFlow Lance directory.")
    parser.add_argument("--synthetic", action="store_true", help="Generate a synthetic bimanual demo dataset.")
    parser.add_argument("--num-episodes", type=int, default=8)
    parser.add_argument("--frames-per-episode", type=int, default=64)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.synthetic:
        raise SystemExit(
            "Pass --synthetic to generate a demo dataset, or import write_verse_dataset() "
            "from tools.build_verse_dataset in your own conversion script."
        )
    out = build_synthetic_dataset(
        args.output,
        num_episodes=args.num_episodes,
        frames_per_episode=args.frames_per_episode,
        fps=args.fps,
        width=args.width,
        height=args.height,
        overwrite=args.overwrite,
    )
    print(f"Created VerseFlow Lance dataset at {out}")


if __name__ == "__main__":
    main()
