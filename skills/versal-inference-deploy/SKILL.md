---
name: versal-inference-deploy
description: Agent-ready deployment and inference alignment contract for Versal (versal4b, versal9b, versal16b). Covers subtask start-frame conditioning, RGB/camera ordering, 38/20 compact action & proprioception space, q01/q99 denormalization, Rot6D/pose reconstruction, camera & wrist calibration, CFG=4.0, Versal-16B world-model image generation, HTML Web Studio deployment, and CUDA-graph speed reproducibility.
---

# Versal Inference & Robot Deployment Skill

Use this skill whenever an agent is asked to deploy, benchmark, serve, or integrate **Versal** (`versal4b`, `versal9b`, `versal16b`) into a real robot controller, simulator, batch evaluation pipeline, or interactive web service.

Before deployment, check the subtask start frame, camera order, intrinsics, physical units, row-wise rotations and checkpoint statistics on recorded observations.

---

## 1. Model Selection & Hardware Profiles

All three released models share the exact same **compact 38/20 EEF + gripper** action/proprioception contract (`action_dim=38`, `proprio_dim=20`, `horizon=50`, dense AdaLN Action Expert, default `cfg_text_scale=4.0`):

| Model | Backbone | Capabilities | Default action mode |
|---|---|---|---|
| `versal4b` | Qwen3.5-4B + Action Expert | Action prediction, VQA | Flash |
| `versal9b` | Qwen3.5-9B + Action Expert | Action prediction, VQA | Flash |
| `versal16b` | Unified VLM + FLUX VAE + Action Expert | Future image generation, action prediction, VQA | Standard |

For faster 4B and 9B inference, use Flash (`--speed flash`, `speed_mode="flash"`). Use Standard (`--speed standard`, `speed_mode="standard"`) if accuracy changes on a different GPU or CUDA version. Compare the same checkpoint, frames, calibration, measured proprioception, prompt, CFG, steps and seed. Verify `out["speed_mode"]` for each prediction.

Flash uses CUDA 13, `nvcc`, a C++17 compiler and `fla-core==0.5.2`. The four RGB views need matching dimensions after resizing. Supply both wrist calibrations in full when available. Omit missing values. Incomplete calibration, missing wrist views, unsupported settings or missing build prerequisites can select Standard with a warning.

Verify the environment first (exact PyTorch/Triton/FlashAttention versions determine speed reproducibility — see `ENVIRONMENT.md`):

```bash
python tools/check_env.py
```

---

## 2. Non-Negotiable Alignment Invariants

### Invariant A — Subtask Initial Frame (`vit_0` / `current_image_vae`)

Capture the primary frame once per subtask and keep it fixed until the next subtask. Pass it with `--subtask-start` on the CLI or `subtask_start_image` in the web API. Both default to the current head frame when omitted. That default is useful for the first frame and single-image tests.

| Input | Versal-4B and Versal-9B | Versal-16B |
|---|---|---|
| Fixed primary frame at subtask start | `vit_0` | `current_image_vae` for clean VAE conditioning |
| Current primary frame | `vit_1` | `vit_1` |
| Current right and left wrist frames, if available | `vit_2`, `vit_3` | `vit_2`, `vit_3` |

For 16B, the current primary frame also determines the future noise grid. Pass a dictionary to keep the start frame separate from the current view. The 16B action engine uses Standard, including packed prefix projections, image prefetch and request-local reuse of VAE parameters and prefix keys and values.

---

### Invariant B — Image Format, Camera Slot Binding & Missing Views

1. **Color space**: Always pass `PIL.Image` in **RGB** (`Image.fromarray(frame_rgb)`). If reading from OpenCV (`cv2`), convert `BGR -> RGB` explicitly.
2. **Do NOT distort aspect ratio**: Pass native RGB frames directly. `VersalEngine` applies the exact training `ImageTransform` (`max_image_area=65536`; stride `32` for `versal4b`/`9b`; stride `14` ViT / `16` VAE for `versal16b`).
3. **Absent wrist cameras MUST be `None` / omitted**: Never feed black zero-filled placeholder images for missing `vit_2` or `vit_3` — omitting them preserves the exact optional-token layout seen in training.
4. **Right vs Left camera mapping**: `vit_2` is strictly **right wrist** and `vit_3` is strictly **left wrist**. Swapping them breaks hand-eye coordination.

---

### Invariant C — Coordinate Frame, Unnormalized Proprioception (`20-dim`) & TCP Offset

1. **Primary camera optical frame (OpenCV convention)**:
   - `+X` right, `+Y` down, `+Z` forward (into the scene).
   - All positions are in **meters** (never millimeters!).
   - If your robot controller reports poses in base/world frame, transform to primary camera frame using `T_cam_base = (R_cb, t_cb)`:
     - `p_cam = R_cb @ p_base + t_cb`
     - `R_cam = R_cb @ R_base`
2. **TCP offset (`tcp_offset_eef_m`)**:
   - If your robot/post-training dataset uses a non-zero offset from recorded flange/EEF origin to gripper TCP center (meters in local EEF frame):
     - Before encoding `proprio`: `p_tcp = p_eef + R_eef @ offset_eef_m`
     - After decoding predicted `p_tcp_pred, R_pred`: `p_eef_pred = p_tcp_pred - R_pred @ offset_eef_m`
   - If recorded poses are already at the TCP center, `offset_eef_m = [0, 0, 0]`.
3. **Proprioception (`proprio_dim=20`) is UNNORMALIZED physical values** (`apply_to_proprio=False` in all Versal checkpoints — **NEVER apply `q01/q99` normalization to `proprio`!**):

| Indices | Field | Frame & Units | Notes |
| :---: | :--- | :--- | :--- |
| `0..2` | Right TCP `xyz` | Primary camera frame, **meters** | Unnormalized |
| `3..8` | Right TCP `rot6d` | **First 2 ROWS** of 3×3 `R_{cam, tcp}` | `[r00, r01, r02, r10, r11, r12]` (row-major) |
| `9` | Right Gripper | Scalar in `[0.0, 1.0]` | Clipped `[0.0, 1.0]`; match open/close sign of your robot |
| `10..12` | Left TCP `xyz` | Primary camera frame, **meters** | Set to `0.0` for single-arm robots |
| `13..18` | Left TCP `rot6d` | **First 2 ROWS** of 3×3 `R_{cam, tcp}` | Set to `0.0` for single-arm robots |
| `19` | Left Gripper | Scalar in `[0.0, 1.0]` | Set to `0.0` for single-arm robots |

Use `data.action_space.matrix9_to_rot6d(R_cam_tcp)` to construct `rot6d` — never write a column-major 6D helper!

---

### Invariant D — Camera Intrinsics & Optional Wrist Calibration

1. **Primary camera intrinsic (`intrinsic_dim=4`, `normalized_pinhole_4d`)**:
   Given 3×3 pinhole matrix `K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]` and image size `(W, H)` (matching the image passed as `vit_1`):
   ```text
   intrinsic_4d = [fx / W, fy / H, 2 * cx / W - 1, 2 * cy / H - 1]
   ```
   > **CRITICAL**: A centered principal point (`cx = W/2, cy = H/2`) maps to **`[fx/W, fy/H, 0.0, 0.0]`**, **NOT** `[..., 0.5, 0.5]`! You can pass the raw 3×3 `K` matrix directly to `VersalEngine.predict_action(intrinsic=K, ...)` and it will encode it automatically using `vit_1.size`.
2. **Optional wrist camera extrinsics (`wrist_extrinsic_dim=9`)**:
   - Pass `wrist_extrinsic={"right": T_wcam_tcp_right, "left": T_wcam_tcp_left}` where each matrix is a valid 4×4 rigid transform **`T_camera_tcp`** mapping points from the arm's TCP frame into that wrist camera's optical frame (`p_wcam = R @ p_tcp + t`, `t` in meters, `det(R) = +1`).
   - Encoded internally as 9D `[tx, ty, tz, r00, r01, r02, r10, r11, r12]`.
   - If you modified TCP via `tcp_offset`, apply `T_used = T_stored @ Translation(tcp_offset)`.
   - If unavailable, pass `wrist_extrinsic=None` (or omit that side). **Never pass zeros or uncalibrated identity matrices.**
3. **Optional wrist camera intrinsics (`wrist_intrinsic_dim=4`)**:
   - Pass `wrist_intrinsic={"right": {"K": K_right, "image_size": (W_r, H_r)}, ...}` (uses the exact same `normalized_pinhole_4d` formula). Omit / `None` if unavailable.

---

### Invariant E — 38-Dim Action Space, `q01/q99` Denormalization & Pose Reconstruction

`VersalEngine.predict_action(...)` returns `actions_normalized` of shape **`[50, 38]`** in the model's normalized flow-matching space:

| Action Dims | Branch | Meaning | Normalization Group in `action_stats.json` |
| :---: | :--- | :--- | :--- |
| `0..2` | Wrist branch | Right TCP `Δxyz` (frozen chunk-start wrist-camera frame, m) | `eef_xyz` (`q01/q99`) |
| `3..8` | Wrist branch | Right TCP `Δrot6d` (frozen chunk-start wrist-camera frame) | `eef_rot6d` (`q01/q99`) |
| `9` | Shared | Right Gripper (absolute `[0.0, 1.0]`) | `none` (clip `[0, 1]`) |
| `10..12` | Wrist branch | Left TCP `Δxyz` (frozen chunk-start wrist-camera frame, m) | `eef_xyz` (`q01/q99`) |
| `13..18` | Wrist branch | Left TCP `Δrot6d` (frozen chunk-start wrist-camera frame) | `eef_rot6d` (`q01/q99`) |
| `19` | Shared | Left Gripper (absolute `[0.0, 1.0]`) | `none` (clip `[0, 1]`) |
| `20..22` | **Camera branch** | Right TCP `Δxyz` (primary camera frame, m) | `eef_xyz_camera` (`q01/q99`) |
| `23..28` | **Camera branch** | Right TCP `Δrot6d` (primary camera frame) | `eef_rot6d_camera` (`q01/q99`) |
| `29..31` | **Camera branch** | Left TCP `Δxyz` (primary camera frame, m) | `eef_xyz_camera` (`q01/q99`) |
| `32..37` | **Camera branch** | Left TCP `Δrot6d` (primary camera frame) | `eef_rot6d_camera` (`q01/q99`) |

#### 1. Exact `q01/q99` Denormalization Formula
Always load `q01` and `q99` from the **exact `action_stats.json` bundled with the checkpoint you are running** (never mix stats across checkpoints!):

```text
x_phys = (x_norm + 1.0) * 0.5 * (q99 - q01) + q01      # for nonconstant EEF components
# For q99 - q01 <= codec.eps, the codec returns q01.
gripper = clip(x_norm, 0.0, 1.0)                       # for dims 9 and 19 (no q01/q99 scaling)
```

> **CRITICAL API Note**: Do **NOT** call raw `codec.denormalize_action(actions_norm)` on a sanitized release `action_stats.json` — that method masks `allow_missing` slots whose dataset `key` is `null` (such as `left_arm_*`). Always use **`engine.denormalize_action(actions_norm)`** or **`engine.decode_action_chunk(...)`**!

#### 2. Exact Pose Reconstruction (Camera Branch vs Wrist Branch)
- **Camera branch (`branch="camera"`, dims `20..37` + grippers `9, 19`)** — **recommended default** (works with or without calibrated wrist extrinsics):
  - `R_delta(k) = rot6d_to_matrix(Δrot6d_cam(k))` (row-wise Gram-Schmidt: normalize row 0, orthogonalize & normalize row 1, `row2 = cross(row0, row1)`)
  - `p_cam(k) = p_proprio_cam + Δxyz_cam(k)`
  - `R_cam(k) = R_delta(k) @ R_proprio_cam` (**LEFT-multiply**!)
- **Wrist branch (`branch="wrist"`, dims `0..19`)** — use when your wrist camera extrinsics `T_wcam_tcp` are accurately calibrated:
  - Let `R_w = T_wcam_tcp[:3, :3]` (from the arm's wrist camera extrinsic):
  - `Δxyz_tcp(k) = R_w^T @ Δxyz_wcam(k)`
  - `R_delta_tcp(k) = R_w^T @ rot6d_to_matrix(Δrot6d_wcam(k)) @ R_w`
  - `p_cam(k) = p_proprio_cam + R_proprio_cam @ Δxyz_tcp(k)`
  - `R_cam(k) = R_proprio_cam @ R_delta_tcp(k)` (**RIGHT-multiply**!)
- Finally, if your robot controller operates in base frame, convert back via `T_base_cam = inv(T_cam_base)`:
  - `p_base(k) = R_bc @ p_cam(k) + t_bc`, `R_base(k) = R_bc @ R_cam(k)` (and remove `tcp_offset_eef_m` if commanding flange pose).

#### 3. Python replay of one recorded observation

This example takes RGB images and measured camera-frame TCP states from a recording. Each active arm supplies `(xyz_m, rotation_3x3, gripper_01)`. Use `None` for an absent arm. Supply the matching wrist calibration dictionaries from §D if available. The returned poses are predictions for offline inspection.

```python
import numpy as np
from data.action_space import matrix9_to_rot6d
from inference import VersalEngine

engine = VersalEngine("./checkpoints/versal9b", device="cuda:0")

def replay(engine, start, current, right_view, left_view, prompt, K,
           right_state, left_state, wrist_extrinsic=None, wrist_intrinsic=None):
    proprio = np.zeros(20, dtype=np.float32)
    for offset, state in ((0, right_state), (10, left_state)):
        if state is None:
            continue
        xyz, rotation, opening = state
        proprio[offset:offset + 3] = xyz
        proprio[offset + 3:offset + 9] = matrix9_to_rot6d(rotation)
        proprio[offset + 9] = opening
    start_key = "vit_0" if engine.family == "uam_qwen35" else "current_image_vae"
    out = engine.predict_action(
        images={start_key: start, "vit_1": current, "vit_2": right_view, "vit_3": left_view},
        prompt=prompt, intrinsic=K, proprio=proprio,
        wrist_extrinsic=wrist_extrinsic, wrist_intrinsic=wrist_intrinsic,
        cfg_text_scale=4.0, num_timesteps=10, seed=42,
    )
    decoded = engine.decode_action_chunk(
        out["actions_normalized"], proprio_camera=proprio, branch="camera"
    )
    active = {side: decoded[side] for side, state in
              (("right", right_state), ("left", left_state)) if state is not None}
    return out["speed_mode"], active
```

For each active arm inspect `xyz_camera` (50 × 3), `rotmat_camera` (50 × 3 × 3) and `gripper` (50,). Check the decoded gripper convention against the recording. A wrist-branch decode requires the corresponding 4 × 4 transforms, even if you supplied encoded 9D vectors for inference.

---

### Invariant F — CFG, Diffusion Hyperparameters, `versal16b` Image Gen & Speed

1. **Classifier-Free Guidance (`cfg_text_scale=4.0`)**:
   - Start with `cfg_text_scale=4.0`, `cfg_interval=(0.0, 1.0)`, `cfg_renorm_type="text_channel"`, `timestep_shift=1.0`.
   - `cfg_text_scale=1.0` runs only the instruction-conditioned branch.
2. **Action denoising steps**: Default `num_timesteps=10` (matches training flow schedule and CUDA graph capture).
3. **`versal16b` Future Image Generation (World Model)**:
   - Defaults: `cfg_text_scale=4.0`, `cfg_img_scale=1.0`, `num_timesteps=30`, `timestep_shift=1.0`, `cfg_renorm_type="text_channel"`.
   - Pass `images={"vit_1": current_rgb, "vit_2": rw_rgb, "vit_3": lw_rgb, "current_image_vae": subtask_start_rgb}` (or `[primary, rw, lw]`, which sets `current_image_vae = primary`).
4. **Action inference mode**:
   - Use `speed_mode="flash"` for Versal-4B and Versal-9B or `speed_mode="standard"` for Versal-16B. Check the actual mode reported by `predict_action`. If accuracy changes on a different GPU or CUDA stack, compare with Standard on the same recorded input and seed.
   - **Warmup before timing**: Warm up each input layout and guidance setting until compilation and graph capture finish. Exclude warm-up calls from measurements.
   - Changing the set of present cameras (e.g. toggling `vit_2` between `None` and an image mid-episode) changes token count and triggers graph re-capture; keep camera configuration constant during an episode.
5. **Control frequency matching**:
   - Use the effective training rate for the steps you execute. For native sampling use the dataset FPS. For resampling use `target_fps` or the dataset FPS divided by `step`. Replan from fresh observations. Never replay an old chunk.

---

## 3. Deploying the Interactive HTML Web Service (Versal Studio)

To give users an immediate browser UI for model loading, CFG tuning (`4.0` default), `versal16b` image generation, and action inference:

```bash
python -m web.server \
  --host 127.0.0.1 \
  --port 7860 \
  --models-root ./checkpoints \
  --autoload ./checkpoints/versal16b \
  --device cuda:0 \
  --speed standard
```

REST API endpoints exposed by `web/server.py` (zero external web dependencies):
- `GET /api/status` — loaded model, VRAM usage, speed backend, default CFG
- `POST /api/load` — provide `model_dir` and optionally `speed_mode` (`flash` or `standard`). Omit the mode for the model default.
- `POST /api/unload` — free GPU memory
- `POST /api/generate_image` — `versal16b` future-frame generation (`cfg_text_scale=4.0` default)
- `POST /api/predict_action` — supply `primary_image` and `prompt`, with the same calibration and state as the CLI. The response includes the actual `speed_mode` and `[50, 38]` normalized actions.

---

## 4. Pre-Deployment Verification Checklist (Mandatory Before Moving Hardware)

Before sending predicted actions to a physical robot, an agent MUST verify all 6 checks:

1. **Environment check**: `python tools/check_env.py` exits `0` with CUDA + FlashAttention-2 + Triton active.
2. **Strict checkpoint load**: `VersalEngine(...)` loads with zero missing/unexpected keys and `engine.codec is not None` (`action_stats.json` present).
3. **Intrinsic & proprio sanity**: Verify `intrinsic_4d[2:4]` against the calibrated principal point (zero for centered optics), `proprio[0:3]` is in meters (typically `0.2–1.5 m` in front of camera, `z > 0`), and `det(rot6d_to_matrix(proprio[3:9])) ≈ +1.0`.
4. **Offline replay / open-loop check**: Feed a known validation episode frame (`subtask_start` + `current` + ground-truth `proprio`) and compare `decode_action_chunk(..., branch="camera")` against recorded targets on active arms. Investigate frame, unit or channel mismatches before deployment.
5. **CFG sensitivity check**: Run the same observation with `cfg_text_scale=4.0` on two contrasting instructions; verify finite outputs (`np.isfinite(...).all()`) and meaningful instruction-conditioned divergence.
6. **Warm latency & safety bounds**: Confirm the steady-state latency fits the control loop. Preserve official emergency stop and drive protections. Check ownership, fresh measured feedback, finite commands and controller limits before dispatch. Hold and replan on an unreached target. Only official cabinet or drive faults are controller faults.
