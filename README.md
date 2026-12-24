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

See [ENVIRONMENT.md](ENVIRONMENT.md) for the exact CUDA, PyTorch, Triton, FlashAttention-2, and PyLance versions required to reproduce full training and inference speed.

```bash
git clone https://github.com/LatentVerseTech/Versal.git
cd Versal

conda create -n versal python=3.10 -y
conda activate versal
pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0
pip install -r requirements.txt
pip install flash-attn==2.8.3 --no-build-isolation
python tools/check_env.py
```

### Download Pretrained Models

```bash
huggingface-cli download LatentVerseTech/versal4b  --local-dir ./checkpoints/versal4b
huggingface-cli download LatentVerseTech/versal9b  --local-dir ./checkpoints/versal9b
huggingface-cli download LatentVerseTech/versal16b --local-dir ./checkpoints/versal16b
```

## 2. Interactive HTML Web Studio (Versal-16B Image Generation & Deployment)

Launch the built-in zero-dependency HTML web server to interactively load models, adjust CFG (`default=4.0`) and denoising parameters, upload camera observations, and generate future frames with **`versal16b`** (as well as test action inference on `versal4b`, `versal9b`, and `versal16b`):

```bash
python -m web.server --host 0.0.0.0 --port 7860 --models-root ./checkpoints
# Or autoload versal16b immediately on startup:
python -m web.server --host 0.0.0.0 --port 7860 --autoload ./checkpoints/versal16b --device cuda:0
```

Then open `http://<host>:7860` in your browser.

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

### Action Inference (`versal4b`, `versal9b`, `versal16b`)

```bash
python -m inference.cli \
  --model-dir ./checkpoints/versal9b \
  --task action \
  --image ./demo_top.png \
  --prompt "pick up the cup and place it on the tray" \
  --cfg 4.0 \
  --steps 10 \
  --output ./action_chunk.json
```

For Versal-16B, provide the current head, right wrist, and left wrist views. The default `fullgraph` mode batches compatible prefix projections, prefetches image transforms, reuses VAE distribution parameters within a request, and shares prefix keys and values across Euler steps. Each CFG branch keeps its own suffix. Missing wrist views and other image layouts use incremental prefix encoding.

```bash
python -m inference.cli \
  --model-dir ./checkpoints/versal16b \
  --task action --speed fullgraph \
  --image ./top.png --right-wrist ./right_wrist.png --left-wrist ./left_wrist.png \
  --prompt "pick up the cup and place it on the tray" \
  --cfg 4.0 --steps 10 --seed 42 \
  --output ./versal16b_action.npy
```

The CLI example uses placeholder intrinsics and proprioception. For recorded observations, supply the matching `--intrinsic` and `--proprio` arrays. The Python API also accepts wrist calibration.

### Python API

```python
from PIL import Image
from inference import VersalEngine

engine = VersalEngine("./checkpoints/versal16b", device="cuda:0", speed_mode="fullgraph")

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
python tools/build_verse_dataset.py --output /tmp/versal_demo_dataset --synthetic --overwrite
```

### Launch Post-Training

Create a dataset inventory YAML based on `configs/datasets/example_dataset.yaml`, then launch any of the three models:

```bash
# Versal-4B
MODEL_PATH=./checkpoints/versal4b \
DATASET_LIST_FILE=./configs/datasets/my_datasets.yaml \
  bash scripts/posttrain_versal4b.sh

# Versal-9B
MODEL_PATH=./checkpoints/versal9b \
DATASET_LIST_FILE=./configs/datasets/my_datasets.yaml \
  bash scripts/posttrain_versal9b.sh

# Versal-16B (World Model + Action)
MODEL_PATH=./checkpoints/versal16b \
DATASET_LIST_FILE=./configs/datasets/my_datasets.yaml \
  bash scripts/posttrain_versal16b.sh
```

Each launcher automatically transfers the pretrained checkpoint's frozen normalization quantiles (`data/verse/transfer_stats.py`) and enables all validated FSDP, Triton, and FlashAttention training kernels.

## 5. Exporting Self-Contained BF16 Release Checkpoints

To package a training checkpoint into a sanitized, self-contained BF16 directory suitable for HuggingFace distribution (stripping optimizer states and any dataset inventory metadata):

```bash
python tools/export_checkpoint.py \
  --model-name versal9b \
  --checkpoint /path/to/training_run/0500000 \
  --base-model /path/to/Qwen3.5-9B \
  --output ./checkpoints/versal9b
```

## License

Both the Versal codebase and released model checkpoints (`versal4b`, `versal9b`, `versal16b`) are licensed under **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** — see [LICENSE](LICENSE) and [creativecommons.org/licenses/by-nc/4.0](https://creativecommons.org/licenses/by-nc/4.0/).

For commercial licensing inquiries, please contact LatentVerseTech.
