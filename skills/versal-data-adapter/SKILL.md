---
name: versal-data-adapter
description: Guide and validation contract for preparing custom robotics datasets in VerseFlow Lance format and wiring them into Versal (versal4b, versal9b, versal16b) post-training and inference.
---

# Versal Data Adapter & Post-Training Preparation Skill

Use this skill whenever preparing, converting, configuring, or validating a user dataset for post-training **Versal** (`versal4b`, `versal9b`, `versal16b`).

## 1. Unified 38/20 Compact Action & Proprioception Contract

All three open-source Versal checkpoints (`versal4b`, `versal9b`, `versal16b`) use the compact **EEF + gripper** action/proprioception layout (`action_dim=38`, `proprio_dim=20`, `horizon=50`):

| Dimension Range | Role | Representation | Normalization Group |
|---|---|---|---|
| `0–2` | Action: Right EEF ΔXYZ | Frozen chunk-start wrist-camera frame (meters) | `eef_xyz` (q01–q99) |
| `3–8` | Action: Right EEF ΔRot6D | Frozen chunk-start wrist-camera frame (first 2 rows of ΔR) | `eef_rot6d` (q01–q99) |
| `9` | Action: Right Gripper | Identity, clipped to `[0.0, 1.0]` | `none` |
| `10–12` | Action: Left EEF ΔXYZ | Frozen chunk-start wrist-camera frame (meters) | `eef_xyz` (q01–q99) |
| `13–18` | Action: Left EEF ΔRot6D | Frozen chunk-start wrist-camera frame (first 2 rows of ΔR) | `eef_rot6d` (q01–q99) |
| `19` | Action: Left Gripper | Identity, clipped to `[0.0, 1.0]` | `none` |
| `20–22` | Action: Right EEF ΔXYZ | Primary-camera frame (meters) | `eef_xyz_camera` (q01–q99) |
| `23–28` | Action: Right EEF ΔRot6D | Primary-camera frame | `eef_rot6d_camera` (q01–q99) |
| `29–31` | Action: Left EEF ΔXYZ | Primary-camera frame (meters) | `eef_xyz_camera` (q01–q99) |
| `32–37` | Action: Left EEF ΔRot6D | Primary-camera frame | `eef_rot6d_camera` (q01–q99) |

Proprioception (`proprio_dim=20`) occupies dimensions `0–19` in the **primary camera frame**:
- `0–2`: Right EEF XYZ (meters, primary camera frame)
- `3–8`: Right EEF Rot6D (primary camera frame)
- `9`: Right Gripper (`[0.0, 1.0]`)
- `10–12`: Left EEF XYZ (optional for single-arm robots; leave `key: null`)
- `13–18`: Left EEF Rot6D (optional for single-arm robots)
- `19`: Left Gripper (optional for single-arm robots)

For both arms encode every rotation using the first two rows in row-major order, including both camera-frame deltas. With a nonzero TCP offset, use the TCP position for the model inputs and targets.

Single-arm robots simply bind `right_*` slots and leave `left_*` keys as `null` — the loss mask automatically masks inactive dimensions.

## 2. Coordinate, Pose & Calibration Conventions

1. **Primary-camera pose vector (`xyz_mat_g`, length 13)**:
   - `[x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22, gripper]`
   - `(x, y, z)` in **meters**, expressed in the primary camera optical frame (`+X` right, `+Y` down, `+Z` forward), or in world/base frame paired with a per-frame `reference_transform_key` containing the 4×4 `T_camera_world` (`p_cam = E_t @ p_world`).
   - `r00..r22`: row-major 3×3 proper rotation matrix (`det(R) = +1`, `R^T R = I`).
   - `gripper`: normalized scalar in `[0.0, 1.0]`.
2. **TCP offset (`tcp_offset_eef_m`, optional)**:
   - Defined in the recorded EEF local frame in meters: `p_tcp = p_eef + R_eef @ offset_eef_m`.
   - Set `[0.0, 0.0, 0.0]` if recorded poses are already at the gripper TCP center.
3. **Camera intrinsics (`intrinsic`, length 9 or 3×3)**:
   - Row-major pinhole matrix `K = [fx, 0, cx, 0, fy, cy, 0, 0, 1]` paired with `image_size: [width, height]`.
   - Automatically encoded as normalized 4D pinhole tokens `[fx/W, fy/H, 2*cx/W - 1, 2*cy/H - 1]` (a centered principal point maps to `0.0, 0.0`).
4. **Optional wrist camera calibration**:
   - `wrist_extrinsic_right` / `wrist_extrinsic_left`: 4×4 `T_camera_tcp` (transform from TCP to wrist camera optical frame), encoded as 9D `[tx, ty, tz, rot6d]`. Set `key: null` if unavailable (the loader omits the token and preserves RoPE alignment).
   - `wrist_intrinsic_right` / `wrist_intrinsic_left`: 3×3 pinhole matrix `K` + `image_size`. Set `key: null` if unavailable.

## 3. Required VerseFlow Lance Directory Layout

Each dataset has one manifest and three Lance tables (see `tools/build_verse_dataset.py` for a complete working reference):

```text
my_dataset/
├── info.json         # Pinned Lance table versions, target_fps, cameras, features
├── episodes.lance    # One row per episode (episode_index, length, from_global_index, task, videos, segments)
├── frames.lance      # One row per frame (global_index, episode_index, frame_index, state/action/calibration columns)
└── videos.lance      # Compressed video blobs (`video_index`, `video_bytes` with lance-encoding:blob=true)
```

### Mandatory Table Invariants
- `global_index == from_global_index + frame_index` for every frame in every episode.
- `episodes.lance` columns: `episode_index` (int64), `length` (int64), `from_global_index` (int64), `task` (string), `videos` (list of `{camera_key, video_index, from_timestamp, to_timestamp}`), and `segments` for subtask supervision (list of `{segment_index, start_frame_index, end_frame_index, concise_caption, detail_caption}`).
- `videos.lance` stores `video_bytes` with PyArrow field metadata `{"lance-encoding:blob": "true"}` containing standard MP4/H.264/MPEG4/AV1 streams decodable by PyAV.
- `info.json` must pin `lance_versions: {"frames": <int>, "episodes": <int>, "videos": <int>}` and `target_fps`.

## 4. Configuring Your Dataset Inventory YAML

Create a dataset list YAML based on `configs/datasets/example_dataset.yaml`:
- Set `data_dir` to your VerseFlow Lance directory. Relative data paths resolve from the inventory. Relative inventory paths resolve from the base configuration directory.
- Map `vit_1` (required primary camera), optional `vit_2` (right wrist), optional `vit_3` (left wrist).
- Map `instruction` (`concise_key`, `detail_key`, and/or `instruction_key`).
- Map `intrinsic` (`key` and `image_size`), plus optional `wrist_extrinsic_*` / `wrist_intrinsic_*`.
- Map only the slots your robot provides under `unified_action_args.slot_config.slots` (inherit `indices`, `encoding`, `target`, `relation`, `normalization` from the base post-training YAML).
- Configure `unified_action_args.action_sampling` using `{mode: none}` for native FPS, `{mode: stride, step: 2}` for every second frame or `{mode: interpolate, target_fps: 15.0}` to sample at 15 Hz. Use one of `step` or `target_fps` for resampling. Record the resulting rate for deployment.

## 5. Normalization Statistics for Post-Training

For post-training, reuse the quantiles from the release that supplies the weights. Run from the repository root with a prepared inventory and a fresh output path. This example uses 4B. For 9B change the checkpoint path. For 16B also change `CONFIG` to `configs/datasets/posttrain_versal16b.yaml`.

```bash
export DATASET_LIST_FILE="$PWD/configs/datasets/my_datasets.yaml"
CONFIG=configs/datasets/posttrain_versal_vla.yaml
STATS=outputs/my_posttrain_run/action_stats.json
python -m data.verse.transfer_stats \
  --pretrained-stats ./checkpoints/versal4b/action_stats.json \
  --dataset-config "$CONFIG" \
  --dataset-group verse_posttrain \
  --output "$STATS"
```

If you need to compute fresh quantiles directly on your dataset (e.g., training a custom action scale from scratch):

```bash
python -m data.verse.prepare_unified_stats \
  --dataset-config "$CONFIG" \
  --dataset-group verse_posttrain \
  --output outputs/from_scratch/action_stats.json
```

## 6. Pre-Training Validation Checklist

With the variables from §5, check the same inventory, base configuration and statistics used for training. For a from-scratch run, set `STATS` to the newly computed file first.
1. **Dimension check**:
   `python -m data.verse.action_dimensions --dataset-config "$CONFIG" --dataset-group verse_posttrain` -> must print `38 20`.
2. **Stats & schema verification**:
   `python -m data.verse.prepare_unified_stats --dataset-config "$CONFIG" --dataset-group verse_posttrain --output "$STATS" --check-only`
3. **Sample decode smoke test**:
   Import `VerseFlowLanceReader` from `data.verse.reader`. Instantiate `VerseFlowLanceReader(data_dir)` and verify `reader.episode_ids`, frame column shapes, finite values (no NaN/Inf), proper rotation matrices (`det ≈ +1`), gripper bounds in `[0, 1]`, and video frame decoding across cameras.
4. **Never silently patch broken coordinates in model code** — fix frame conventions, units (meters vs mm), rotation orthogonality, or gripper range during dataset conversion.

## 7. Related Versal Skills

- **Post-training launch, stats transfer, tuning & export**: `skills/versal-posttrain/SKILL.md`
- **Robot deployment, subtask start-frame conditioning, action decoding & Web Studio**: `skills/versal-inference-deploy/SKILL.md`
