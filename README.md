# Versal

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC_BY--NC_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

**Versal** is a unified open-source Vision-Language-Action (VLA) and World Model robotics framework featuring three dense foundation models with a compact **38-dim action / 20-dim proprioception** end-effector & gripper interface:

| Model | HuggingFace Hub | Backbone | Capabilities | Default CFG | Action Layout |
|---|---|---|---|---|---|
| **`versal4b`** | [`LatentVerseTech/versal4b`](https://huggingface.co/LatentVerseTech/versal4b) | Qwen3.5-4B + Dense Action Expert | Action Prediction, VQA | `4.0` | Compact 38/20 (EEF + Gripper, 50-step chunk) |
| **`versal9b`** | [`LatentVerseTech/versal9b`](https://huggingface.co/LatentVerseTech/versal9b) | Qwen3.5-9B + Dense Action Expert | Action Prediction, VQA | `4.0` | Compact 38/20 (EEF + Gripper, 50-step chunk) |
| **`versal16b`** | [`LatentVerseTech/versal16b`](https://huggingface.co/LatentVerseTech/versal16b) | Unified VLM + FLUX-VAE World Model + Dense Action Expert | **Future Image Generation (World Model)**, Action Prediction, VQA | `4.0` | Compact 38/20 (EEF + Gripper, 50-step chunk) |

## Repository Structure

```text
├── configs/datasets/          # Post-training YAML templates (38/20 compact slot contract)
├── data/                      # VerseFlow Lance preprocessing, reader, unified action codec & stats transfer
├── inference/                 # Unified fast inference engine (CUDA graphs, batched CFG=4.0, CLI)
├── modeling/                  # Converged dense nojoint architectures for versal4b, versal9b, versal16b
├── scripts/                   # Single-node & multi-node FSDP post-training launchers
├── skills/                    # Agent-ready Skills for data adaptation, post-training & deployment
│   ├── versal-data-adapter/   # VerseFlow Lance schema & coordinate alignment contract
│   ├── versal-posttrain/      # End-to-end post-training, q01/q99 stats & throughput contract
│   └── versal-inference-deploy/ # Robot deployment, subtask-start frame, denorm & Web Studio contract
├── tools/                     # Environment checker, Verse dataset builder, BF16 release exporter
├── train/                     # Converged FSDP post-training trainer
├── web/                       # Interactive HTML Studio for model loading, CFG tuning & versal16b image generation
├── ENVIRONMENT.md             # Pinned software & kernel stack for speed reproducibility
└── requirements.txt
```

## Agent-Ready Skills (Quick Start with Coding Agents)

If you are using an AI coding agent to prepare data, post-train, or deploy Versal on your robot/simulator, point your agent to the corresponding skill file first — each skill specifies the exact alignment invariants (subtask start frame, 38/20 action & proprio space, `q01/q99` normalization/denormalization, `Rot6D` row convention, `normalized_pinhole_4d` intrinsics, `CFG=4.0`, and speed settings):

| Skill | Purpose |
|---|---|
| [`skills/versal-data-adapter/SKILL.md`](skills/versal-data-adapter/SKILL.md) | Convert & validate custom robot trajectories into VerseFlow Lance format |
| [`skills/versal-posttrain/SKILL.md`](skills/versal-posttrain/SKILL.md) | Post-train `versal4b` / `versal9b` / `versal16b` with frozen `q01/q99` stats transfer & full throughput |
| [`skills/versal-inference-deploy/SKILL.md`](skills/versal-inference-deploy/SKILL.md) | Deploy action inference, `versal16b` image generation, pose decoding & HTML Web Studio |

## 1. Environment Setup

See [ENVIRONMENT.md](ENVIRONMENT.md) for the tested CUDA, PyTorch, Triton, FlashAttention-2 and PyLance versions. Run the examples from the repository root. Supply your own RGB image files at the example paths.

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

### Download Pretrained Models

```bash
huggingface-cli download LatentVerseTech/versal4b  --local-dir ./checkpoints/versal4b
huggingface-cli download LatentVerseTech/versal9b  --local-dir ./checkpoints/versal9b
huggingface-cli download LatentVerseTech/versal16b --local-dir ./checkpoints/versal16b
```

## 2. Interactive HTML Web Studio (Versal-16B Image Generation & Deployment)

Launch the built-in HTML web server to interactively load models, adjust CFG (`default=4.0`) and denoising parameters, upload camera observations, and generate future frames with **`versal16b`** (as well as test action inference on `versal4b`, `versal9b`, and `versal16b`):

```bash
python -m web.server --host 127.0.0.1 --port 7860 --models-root ./checkpoints
# Or autoload versal16b immediately on startup:
python -m web.server --host 127.0.0.1 --port 7860 --autoload ./checkpoints/versal16b --device cuda:0
```

Open `http://127.0.0.1:7860` on the same machine. For a remote GPU server, forward port 7860 over SSH. The Studio has no built-in authentication.

## 3. Command-Line & Python Inference (Default `CFG = 4.0`)

### Versal-16B Future Image Generation (World Model)

```bash
python -m inference.cli \
  --model-dir ./checkpoints/versal16b \
  --task image \
  --image ./demo_top.png \
  --prompt "pick up the cup and place it on the tray" \
  --cfg 4.0 \
  --steps 30 \
  --output ./predicted_future.png
```

### Action inference

For **Versal-4B and Versal-9B**, we recommend **Flash** for faster action inference. Both modes use the same checkpoint and return a normalized `50 × 38` action chunk.

| Mode | CLI | Python | When to use it |
|---|---|---|---|
| **Flash** | `--speed flash` | `speed_mode="flash"` | Default for 4B and 9B. Reuses visual context across guidance branches and fuses operations in the action sampler. |
| **Standard** | `--speed standard` | `speed_mode="standard"` | Use for comparison or when Flash produces less accurate predictions on your setup. |

GPU and CUDA versions can affect numerical results. When changing environments, compare both modes on the same recorded observations with the same checkpoint, prompt, calibration, seed, CFG scale and step count. If you see a drop in accuracy with Flash, switch to Standard.

#### Versal-4B and Versal-9B

Use the head image from the start of the subtask, the current head image, and both current wrist images. Keep the start frame fixed until the subtask changes. For 4B, replace `versal9b` with `versal4b` in the command below.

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

For a paired comparison, run the command again with `--speed standard` and `--output ./action_standard.npy`. The CLI reports the mode actually used in `speed_mode`. In Python, read `result["speed_mode"]` from `predict_action`.

Flash uses the CUDA 13 toolkit (`nvcc`), a C++17 compiler, and `fla-core==0.5.2` in the environment above. The first call builds and caches kernels. The fast path uses four RGB views with the same resized dimensions and the default 10-step schedule. Missing views, partial wrist calibration, unsupported layouts or missing build prerequisites trigger a warning and a switch to Standard. Omit unavailable wrist images.

#### Versal-16B

For Versal-16B, provide the current head, right wrist, and left wrist views. For a multi-step subtask, add `--subtask-start ./subtask_start.png` to condition the VAE on the initial head frame, as in post-training. If omitted, the VAE uses the current head frame. The default `standard` mode batches compatible prefix projections, prefetches image transforms, reuses VAE distribution parameters within a request, and shares prefix keys and values across Euler steps. Each CFG branch keeps its own suffix. Missing wrist views and other image layouts use incremental prefix encoding.

```bash
python -m inference.cli \
  --model-dir ./checkpoints/versal16b \
  --task action --speed standard \
  --image ./top.png --right-wrist ./right_wrist.png --left-wrist ./left_wrist.png \
  --prompt "pick up the cup and place it on the tray" \
  --cfg 4.0 --steps 10 --seed 42 \
  --output ./versal16b_action.npy
```

Both CLI action examples use placeholder intrinsics and proprioception for a smoke test. Do not send these outputs to a robot. For recorded observations, provide `--intrinsic` (four normalized camera parameters) and `--proprio` (20 measured values) as JSON arrays. If available, pass `--wrist-calibration ./wrist.json` with `wrist_extrinsic` and `wrist_intrinsic` objects. Each maps `right` and `left` to the corresponding 9-value extrinsic and 4-value normalized intrinsic vectors.

### Python API

This example uses the current head frame for both inputs at the start of a subtask. For later observations, include `"current_image_vae": start_image` in the 16B image dictionary. For 4B and 9B, use `"vit_0": start_image` alongside `vit_1`, `vit_2` and `vit_3`.

```python
from PIL import Image
from inference import VersalEngine

engine = VersalEngine("./checkpoints/versal16b", device="cuda:0", speed_mode="standard")

# 1. Versal-16B future image generation (default cfg_text_scale=4.0)
img_out = engine.generate_image(
    images={"vit_1": Image.open("top.png")},
    prompt="pick up the cup and place it on the tray",
    cfg_text_scale=4.0,
    num_timesteps=30,
)
img_out["image"].save("future.png")

# 2. Compact 50x38 action chunk prediction (default cfg_text_scale=4.0)
#    normalized_pinhole_4d = [fx/W, fy/H, 2*cx/W - 1, 2*cy/H - 1] (or pass raw 3x3 K)
# Illustrative camera-frame pose and opening for each arm. Replace with measured state.
proprio = [0., 0., 0., 1., 0., 0., 0., 1., 0., 0.] * 2
act_out = engine.predict_action(
    images={
        "vit_1": Image.open("top.png").convert("RGB"),
        "vit_2": Image.open("right_wrist.png").convert("RGB"),
        "vit_3": Image.open("left_wrist.png").convert("RGB"),
    },
    prompt="pick up the cup and place it on the tray",
    intrinsic=[0.8, 0.8, 0.0, 0.0],
    proprio=proprio,
    seed=42,
    cfg_text_scale=4.0,
    num_timesteps=10,
)
print(act_out["actions_normalized"].shape)
if engine.codec is not None:
    decoded = engine.decode_action_chunk(
        act_out["actions_normalized"], proprio_camera=proprio, branch="camera"
    )
    print(decoded["right"]["xyz_camera"].shape)
```

## 4. Custom Dataset Preparation & Post-Training

Pretraining datasets are not included in this repository. To adapt your own robotics data and run post-training for `versal4b`, `versal9b`, or `versal16b`, follow [`skills/versal-data-adapter/SKILL.md`](skills/versal-data-adapter/SKILL.md) and [`skills/versal-posttrain/SKILL.md`](skills/versal-posttrain/SKILL.md).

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

Create `configs/datasets/my_datasets.yaml` for your data from `configs/datasets/example_dataset.yaml`. Set each camera size to match its stored frames. Use an absolute inventory path because the loader resolves relative inventory paths from the base YAML directory. Choose one launcher below.

```bash
# Versal-4B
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

Use a separate run directory for each dataset and model. On a fresh run the launchers transfer the frozen quantiles from `$MODEL_PATH/action_stats.json` if present. Verify that file before starting. A launcher can compute new statistics when the file is missing or reuse an existing run's cache. See the post-training skill for the validation commands.

## 5. Exporting Self-Contained BF16 Release Checkpoints

Use a saved step from your run and a fresh output directory. The example below uses the default 9B run name and step 20000. Keep the downloaded base model separate. The exporter copies its tokenizer and model configuration and omits optimizer state and the dataset inventory.

```bash
python tools/export_checkpoint.py \
  --model-name versal9b \
  --checkpoint ./outputs/versal9b_posttrain/checkpoints/0020000 \
  --base-model ./checkpoints/versal9b \
  --stats ./outputs/versal9b_posttrain/action_stats.json \
  --output ./releases/versal9b_posttrain
```

## License

Both the Versal codebase and released model checkpoints (`versal4b`, `versal9b`, `versal16b`) are licensed under **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** — see [LICENSE](LICENSE) and [creativecommons.org/licenses/by-nc/4.0](https://creativecommons.org/licenses/by-nc/4.0/).

For commercial licensing inquiries, please contact LatentVerseTech.
