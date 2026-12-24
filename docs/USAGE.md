# Versal Usage, Post-Training & Deployment Guide

> Back to the project overview: [`README.md`](../README.md)

This guide covers end-to-end environment installation, checkpoint downloads, the interactive HTML Web Studio, CLI and Python action/world-model inference, custom dataset preparation, FSDP post-training, and self-contained BF16 release export for **`versal4b`**, **`versal9b`**, and **`versal16b`**.

If you are working with an AI coding agent, point it directly to the corresponding **Agent-Ready Skill** first — each skill specifies the exact alignment contracts (subtask start frame, 38/20 action & proprioception layout, `q01/q99` normalization/denormalization, `Rot6D` row convention, `normalized_pinhole_4d` intrinsics, `CFG=4.0`, and speed settings):

| Skill | Purpose |
| :--- | :--- |
| [`skills/versal-data-adapter/SKILL.md`](../skills/versal-data-adapter/SKILL.md) | Convert & validate custom robot trajectories into VerseFlow Lance format |
| [`skills/versal-posttrain/SKILL.md`](../skills/versal-posttrain/SKILL.md) | Post-train `versal4b` / `versal9b` / `versal16b` with frozen `q01/q99` stats transfer & full throughput |
| [`skills/versal-inference-deploy/SKILL.md`](../skills/versal-inference-deploy/SKILL.md) | Deploy action inference, `versal16b` future-image generation, pose decoding & HTML Web Studio |

---

## Contents

1. [Environment Setup & Model Downloads](#1-environment-setup--model-downloads)
2. [Compact 38/20 Action & Proprioception Contract](#2-compact-3820-action--proprioception-contract)
3. [Interactive HTML Web Studio](#3-interactive-html-web-studio)
4. [Command-Line & Python Inference (`CFG = 4.0`)](#4-command-line--python-inference-cfg--40)
5. [Custom Dataset Preparation & Post-Training](#5-custom-dataset-preparation--post-training)
6. [Exporting Self-Contained BF16 Release Checkpoints](#6-exporting-self-contained-bf16-release-checkpoints)

---

## 1. Environment Setup & Model Downloads

See [`ENVIRONMENT.md`](../ENVIRONMENT.md) for the pinned CUDA, PyTorch, Triton, FlashAttention-2, and PyLance versions used for latency reproducibility. Run all commands from the repository root and supply your own RGB image files at the example paths.

```bash
git clone https://github.com/LatentVerseTech/Versal.git
cd Versal

conda create -n versal python=3.10 -y
conda activate versal
pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0
pip install -r requirements.txt
pip install flash-attn==2.8.3 --no-build-isolation
pip install fla-core==0.5.2  # Flash action inference on Versal-4B and Versal-9B
python tools/check_env.py
```

### Download Pretrained Checkpoints

All three HuggingFace repositories are self-contained (BF16 safetensors, `versal_config.json`, frozen `action_stats.json`, tokenizer/vision config, and FLUX-VAE weights for `versal16b`):

```bash
huggingface-cli download LatentVerseTech/versal4b  --local-dir ./checkpoints/versal4b
huggingface-cli download LatentVerseTech/versal9b  --local-dir ./checkpoints/versal9b
huggingface-cli download LatentVerseTech/versal16b --local-dir ./checkpoints/versal16b
```

---

## 2. Compact 38/20 Action & Proprioception Contract

All three checkpoints share a unified, embodiment-agnostic **dual-camera fixed-frame TCP** interface (`action_dim = 38`, `proprio_dim = 20`, `horizon = 50` steps) with zero robot-specific joint channels:

| Role | Indices | Frame & Convention | Normalization |
| :--- | :---: | :--- | :--- |
| **Proprio (`20-dim`)** | `0..9` (Right), `10..19` (Left) | Primary camera optical frame (`+X` right, `+Y` down, `+Z` forward): `xyz` (m), `rot6d` (**first 2 rows** of 3×3 `R`), `gripper` (`[0, 1]`). Set `left` to `0.0` for single-arm robots. | **Unnormalized** (`apply_to_proprio=False`) |
| **Action — Wrist Branch** | `0..8` (Right), `10..18` (Left) | Delta `xyz` (m) & `rot6d` in frozen chunk-start wrist-camera frame | `q01/q99` (`eef_xyz`, `eef_rot6d`) |
| **Action — Grippers** | `9` (Right), `19` (Left) | Absolute gripper command in `[0.0, 1.0]` | `none` (clipped `[0, 1]`) |
| **Action — Camera Branch** | `20..28` (Right), `29..37` (Left) | Delta `xyz` (m) & `rot6d` in primary camera frame (works even without wrist extrinsics) | `q01/q99` (`eef_xyz_camera`, `eef_rot6d_camera`) |

> **Critical alignment invariants** (full checklist in [`skills/versal-inference-deploy/SKILL.md`](../skills/versal-inference-deploy/SKILL.md)):
> - **Subtask start frame**: Capture the primary head-camera frame once at subtask start and keep it fixed in `vit_0` (for `versal4b` / `versal9b`) or `current_image_vae` (for `versal16b`) until the subtask changes.
> - **Camera intrinsics (`normalized_pinhole_4d`)**: `[fx/W, fy/H, 2*cx/W - 1, 2*cy/H - 1]` (a centered principal point maps to `0.0, 0.0`), or pass the raw 3×3 `K` matrix directly to `VersalEngine`.
> - **Denormalization**: Always decode actions via `engine.decode_action_chunk(out["actions_normalized"], proprio, branch="camera")` using the checkpoint's `action_stats.json`.
> - **Classifier-Free Guidance (`CFG`)**: Keep `cfg_text_scale=4.0` for reliable fine-grained instruction following.

---

## 3. Interactive HTML Web Studio

Launch the built-in HTML Web Studio to interactively load models, tune CFG (`default=4.0`) and denoising steps, upload camera observations, test action prediction across `versal4b` / `versal9b` / `versal16b`, and generate future subgoal images with **`versal16b`**:

```bash
python -m web.server --host 127.0.0.1 --port 7860 --models-root ./checkpoints

# Or autoload versal16b immediately on startup:
python -m web.server --host 127.0.0.1 --port 7860 --autoload ./checkpoints/versal16b --device cuda:0
```

Open `http://127.0.0.1:7860` on the same machine. For a remote GPU server, forward port `7860` over SSH. The Web Studio has no built-in authentication.

---

## 4. Command-Line & Python Inference (`CFG = 4.0`)

### Action Speed Modes (`Flash` vs. `Standard`)

For **Versal-4B and Versal-9B**, we recommend **Flash** for lowest latency. Both modes use the exact same checkpoint and return a normalized `50 × 38` action chunk.

| Mode | CLI | Python | When to use |
| :--- | :--- | :--- | :--- |
| **Flash** | `--speed flash` | `speed_mode="flash"` | Default for `versal4b` and `versal9b`. Reuses visual context across guidance branches and fuses operations in the action sampler. |
| **Standard** | `--speed standard` | `speed_mode="standard"` | Default for `versal16b`; use on 4B/9B for paired comparison or if Flash shows numerical drift on your GPU/CUDA stack. |

> GPU and CUDA versions can affect numerical results. When switching environments, compare `--speed flash` and `--speed standard` on the same recorded observations with identical checkpoint, prompt, calibration, seed, CFG scale, and step count. If accuracy drops under Flash, switch to Standard.

### Versal-4B and Versal-9B Action Inference (CLI)

Provide the head image from the start of the subtask (`--subtask-start`), the current head image (`--image`), and both current wrist images. Keep `--subtask-start` fixed until the subtask changes. Replace `versal9b` with `versal4b` to run the 4B checkpoint.

```bash
python -m inference.cli \
  --model-dir ./checkpoints/versal9b \
  --task action --speed flash \
  --subtask-start ./subtask_start.png --image ./top.png \
  --right-wrist ./right_wrist.png --left-wrist ./left_wrist.png \
  --prompt "pick up the cup and place it on the tray" \
  --cfg 4.0 --steps 10 --seed 42 \
  --output ./action_flash.npy
```

For a paired comparison, re-run with `--speed standard` and `--output ./action_standard.npy`. The CLI reports the actual path taken in `speed_mode` (and `result["speed_mode"]` in Python).

Flash requires the CUDA 13 toolkit (`nvcc`), a C++17 compiler, and `fla-core==0.5.2`. The first call compiles and caches kernels. The fast path uses four RGB views with matching resized dimensions and the default 10-step Euler schedule; missing views, partial wrist calibration, unsupported layouts, or missing build tools emit a warning and fall back cleanly to Standard. Omit unavailable wrist images.

### Versal-16B Action Inference & Future Image Generation (CLI)

For `versal16b`, provide the current head, right wrist, and left wrist views. For multi-step subtasks, pass `--subtask-start ./subtask_start.png` to condition the FLUX-VAE on the initial head frame (matching post-training); if omitted, the VAE uses the current head frame. The default `standard` mode batches compatible prefix projections, prefetches image transforms, reuses VAE latents within a request, and shares prefix K/V across Euler steps.

```bash
# Action chunk prediction (50 x 38)
python -m inference.cli \
  --model-dir ./checkpoints/versal16b \
  --task action --speed standard \
  --subtask-start ./subtask_start.png \
  --image ./top.png --right-wrist ./right_wrist.png --left-wrist ./left_wrist.png \
  --prompt "pick up the cup and place it on the tray" \
  --cfg 4.0 --steps 10 --seed 42 \
  --output ./versal16b_action.npy

# Future subgoal image generation (World Model)
python -m inference.cli \
  --model-dir ./checkpoints/versal16b \
  --task image \
  --image ./demo_top.png \
  --prompt "pick up the cup and place it on the tray" \
  --cfg 4.0 --steps 30 \
  --output ./predicted_future.png
```

> **Smoke-test safety note**: The CLI examples above use placeholder intrinsics and proprioception. **Do not send smoke-test outputs to a physical robot.** For recorded or live robot observations, supply `--intrinsic` (4 normalized camera parameters) and `--proprio` (20 measured values) as JSON arrays, and optionally `--wrist-calibration ./wrist.json` containing `wrist_extrinsic` (9 values per arm) and `wrist_intrinsic` (4 normalized values per arm) for `right` and `left`.

### Python API (with Exact Pose Decoding)

At the start of a subtask, `subtask_start_img` equals the initial head frame. Keep it fixed across subsequent steps until the subtask changes (`"vit_0": subtask_start_img` for 4B/9B; `"current_image_vae": subtask_start_img` for 16B).

```python
import numpy as np
from PIL import Image
from inference import VersalEngine

# For Versal-4B or Versal-9B, use speed_mode="flash" and pass "vit_0": subtask_start_img
engine = VersalEngine("./checkpoints/versal16b", device="cuda:0", speed_mode="standard")

subtask_start_img = Image.open("subtask_start.png").convert("RGB")
curr_img = Image.open("top.png").convert("RGB")
right_img = Image.open("right_wrist.png").convert("RGB")
left_img = Image.open("left_wrist.png").convert("RGB")

# 1. Versal-16B future subgoal image generation (default cfg_text_scale=4.0)
img_out = engine.generate_image(
    images={"vit_1": curr_img, "current_image_vae": subtask_start_img},
    prompt="pick up the cup and place it on the tray",
    cfg_text_scale=4.0,
    num_timesteps=30,
)
img_out["image"].save("future.png")

# 2. Compact 50x38 action chunk prediction (default cfg_text_scale=4.0)
#    normalized_pinhole_4d = [fx/W, fy/H, 2*cx/W - 1, 2*cy/H - 1] (or pass raw 3x3 K)
#    Replace illustrative proprioception below with measured primary-camera-frame robot state.
proprio = np.array([0., 0., 0., 1., 0., 0., 0., 1., 0., 0.] * 2, dtype=np.float32)
act_out = engine.predict_action(
    images={
        "vit_1": curr_img,
        "vit_2": right_img,
        "vit_3": left_img,
        "current_image_vae": subtask_start_img,
    },
    prompt="pick up the cup and place it on the tray",
    intrinsic=[0.8, 0.8, 0.0, 0.0],
    proprio=proprio,
    seed=42,
    cfg_text_scale=4.0,
    num_timesteps=10,
)
print(act_out["speed_mode"], act_out["actions_normalized"].shape)

if engine.codec is not None:
    decoded = engine.decode_action_chunk(
        act_out["actions_normalized"], proprio_camera=proprio, branch="camera"
    )
    right_xyz = decoded["right"]["xyz_camera"]     # [50, 3] meters in primary camera frame
    right_rot = decoded["right"]["rotmat_camera"]  # [50, 3, 3] SO(3)
    right_grip = decoded["right"]["gripper"]       # [50] in [0, 1]
```

---

## 5. Custom Dataset Preparation & Post-Training

Pre-training datasets are not bundled with this repository. To convert your own demonstrations and post-train `versal4b`, `versal9b`, or `versal16b`, follow [`skills/versal-data-adapter/SKILL.md`](../skills/versal-data-adapter/SKILL.md) and [`skills/versal-posttrain/SKILL.md`](../skills/versal-posttrain/SKILL.md).

### Quick Synthetic Verification Dataset

```bash
DEMO_DIR="$(mktemp -d)"
python tools/build_verse_dataset.py --output "$DEMO_DIR/data" --synthetic
sed -e "s|/path/to/your/verse_dataset|$DEMO_DIR/data|" \
    -e 's/640, 480/256, 256/g' configs/datasets/example_dataset.yaml > "$DEMO_DIR/datasets.yaml"
export DATASET_LIST_FILE="$DEMO_DIR/datasets.yaml"
python -m data.verse.action_dimensions --dataset-config configs/datasets/posttrain_versal_vla.yaml --dataset-group verse_posttrain
python -m data.verse.prepare_unified_stats --dataset-config configs/datasets/posttrain_versal_vla.yaml \
  --dataset-group verse_posttrain --output "$DEMO_DIR/smoke_stats.json"
```

### Launch Post-Training

Create `configs/datasets/my_datasets.yaml` from `configs/datasets/example_dataset.yaml`. Set each camera resolution to match its stored frames, and pass an absolute path for `DATASET_LIST_FILE` (relative paths are resolved from the base YAML directory).

```bash
# Versal-4B (recommended for fast few-shot adaptation)
MODEL_PATH=./checkpoints/versal4b \
DATASET_LIST_FILE="$PWD/configs/datasets/my_datasets.yaml" \
  bash scripts/posttrain_versal4b.sh

# Versal-9B
MODEL_PATH=./checkpoints/versal9b \
DATASET_LIST_FILE="$PWD/configs/datasets/my_datasets.yaml" \
  bash scripts/posttrain_versal9b.sh

# Versal-16B (World Model + Action)
MODEL_PATH=./checkpoints/versal16b \
DATASET_LIST_FILE="$PWD/configs/datasets/my_datasets.yaml" \
  bash scripts/posttrain_versal16b.sh
```

Use a separate output directory for each dataset and model. On a fresh run, the launchers automatically transfer frozen `q01/q99` quantiles from `$MODEL_PATH/action_stats.json` (verify the file exists before launching) and preserve `text_cond_dropout_prob=0.1` so `CFG=4.0` remains effective after fine-tuning. See [`skills/versal-posttrain/SKILL.md`](../skills/versal-posttrain/SKILL.md) for validation and throughput recipes.

---

## 6. Exporting Self-Contained BF16 Release Checkpoints

Export a saved training step into a clean, self-contained BF16 directory (copies tokenizer and model config from the base model while stripping optimizer states and dataset inventories):

```bash
python tools/export_checkpoint.py \
  --model-name versal9b \
  --checkpoint ./outputs/versal9b_posttrain/checkpoints/0020000 \
  --base-model ./checkpoints/versal9b \
  --stats ./outputs/versal9b_posttrain/action_stats.json \
  --output ./releases/versal9b_posttrain
```
