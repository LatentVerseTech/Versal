#!/usr/bin/env python3
"""Generate standardized CC BY-NC 4.0 HuggingFace Model Cards for Versal models."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


MODEL_SPECS: dict[str, dict[str, Any]] = {
    "versal4b": {
        "title": "Versal-4B",
        "repo_id": "LatentVerseTech/versal4b",
        "backbone": "Qwen3.5-4B Multimodal Backbone + Dense Flow-Matching Action Expert",
        "params": "~4.9B",
        "vram": "~12 GB (BF16)",
        "capabilities": "Compact 38/20 Action Chunk Prediction (50 steps), Visual Question Answering (VQA)",
        "visual_gen": False,
        "vit_patch": "32 (max area 65,536)",
        "action_expert": "hidden=1024, intermediate=4096, AdaLN, beta flow sampling",
        "subtask_slot": "`vit_0` (fixed primary-camera frame captured at subtask start)",
        "posttrain_script": "scripts/posttrain_versal4b.sh",
        "tags": ["robotics", "vla", "versal", "action-prediction", "flow-matching", "manipulation"],
    },
    "versal9b": {
        "title": "Versal-9B",
        "repo_id": "LatentVerseTech/versal9b",
        "backbone": "Qwen3.5-9B Multimodal Backbone + Dense Flow-Matching Action Expert",
        "params": "~9.5B",
        "vram": "~20 GB (BF16)",
        "capabilities": "Compact 38/20 Action Chunk Prediction (50 steps), Visual Question Answering (VQA)",
        "visual_gen": False,
        "vit_patch": "32 (max area 65,536)",
        "action_expert": "hidden=1024, intermediate=4096, AdaLN, beta flow sampling",
        "subtask_slot": "`vit_0` (fixed primary-camera frame captured at subtask start)",
        "posttrain_script": "scripts/posttrain_versal9b.sh",
        "tags": ["robotics", "vla", "versal", "action-prediction", "flow-matching", "manipulation"],
    },
    "versal16b": {
        "title": "Versal-16B",
        "repo_id": "LatentVerseTech/versal16b",
        "backbone": "Unified VLM (Qwen2-MoT + SigLIP) + FLUX-VAE World Model + Dense Flow-Matching Action Expert",
        "params": "~16B",
        "vram": "~40 GB (BF16)",
        "capabilities": "**Future Subgoal Image Generation (World Model)**, Compact 38/20 Action Chunk Prediction (50 steps), VQA",
        "visual_gen": True,
        "vit_patch": "14 ViT / 16 VAE (max area 65,536)",
        "action_expert": "shared MoT width, intermediate=3584, AdaLN, beta flow sampling",
        "subtask_slot": "`current_image_vae` (clean FLUX-VAE frame captured at subtask start)",
        "posttrain_script": "scripts/posttrain_versal16b.sh",
        "tags": [
            "robotics",
            "vla",
            "world-model",
            "image-generation",
            "versal",
            "action-prediction",
            "flow-matching",
            "manipulation",
        ],
    },
}


def render_model_card(model_name: str) -> str:
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unsupported model_name={model_name!r}; expected one of {sorted(MODEL_SPECS)}")
    s = MODEL_SPECS[model_name]
    tag_lines = "\n".join(f"  - {t}" for t in s["tags"])

    wm_section = ""
    if s["visual_gen"]:
        wm_section = f"""
### Future Image Generation (World Model, Default `CFG = 4.0`)

```bash
python -m inference.cli \\
  --model-dir ./checkpoints/{model_name} \\
  --task image \\
  --image /path/to/camera_front.png \\
  --prompt "pick up the cup and place it on the coaster" \\
  --cfg 4.0 \\
  --steps 30 \\
  --output ./predicted_future.png
```
"""

    py_wm_block = ""
    if s["visual_gen"]:
        py_wm_block = """
# Future subgoal image generation (default cfg_text_scale=4.0, cfg_img_scale=1.0, 30 steps)
wm_out = engine.generate_image(
    images={"vit_1": curr_img, "vit_2": right_img, "vit_3": left_img, "current_image_vae": subtask_start_img},
    prompt="pick up the cup and place it on the coaster",
    cfg_text_scale=4.0,
    num_timesteps=30,
)
wm_out["image"].save("future_subgoal.png")
"""

    action_mode = "standard" if s["visual_gen"] else "flash"
    mode_note = (
        "Versal-16B uses Standard for action prediction."
        if s["visual_gen"]
        else "We recommend Flash for faster action prediction. If accuracy changes with your GPU or CUDA version, compare the same recording and seed with `--speed standard` or `speed_mode=\"standard\"`. The `speed_mode` field reports the mode used."
    )
    subtask_img_dict = (
        '{"vit_1": curr_img, "vit_2": right_img, "vit_3": left_img, "current_image_vae": subtask_start_img}'
        if s["visual_gen"]
        else '{"vit_0": subtask_start_img, "vit_1": curr_img, "vit_2": right_img, "vit_3": left_img}'
    )

    return f"""---
license: cc-by-nc-4.0
license_name: cc-by-nc-4.0
license_link: https://creativecommons.org/licenses/by-nc/4.0/
library_name: transformers
pipeline_tag: robotics
tags:
{tag_lines}
---

# {s["title"]} (`{s["repo_id"]}`)

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC_BY--NC_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
[![GitHub](https://img.shields.io/badge/Code-LatentVerseTech%2FVersal-black.svg)](https://github.com/LatentVerseTech/Versal)

**{s["title"]}** is part of the **Versal** family of open-source Vision-Language-Action (VLA) and World Model foundation models for general-purpose robotic manipulation.

- **Official Code, Web Studio & Post-Training**: [https://github.com/LatentVerseTech/Versal](https://github.com/LatentVerseTech/Versal)
- **Model Family**: [`versal4b`](https://huggingface.co/LatentVerseTech/versal4b) · [`versal9b`](https://huggingface.co/LatentVerseTech/versal9b) · [`versal16b`](https://huggingface.co/LatentVerseTech/versal16b)
- **License**: **CC BY-NC 4.0** (Non-Commercial use only; see [License](#license))

---

## Model Specifications

| Property | Specification |
| :--- | :--- |
| **Backbone** | {s["backbone"]} |
| **Parameters** | {s["params"]} (self-contained BF16 safetensors) |
| **Capabilities** | {s["capabilities"]} |
| **Action / Proprio Space** | Compact **38-dim action / 20-dim proprioception** (bimanual & single-arm EEF + gripper, 50-step chunk) |
| **Action Expert** | {s["action_expert"]} |
| **Vision Patching** | {s["vit_patch"]} |
| **Subtask Start Conditioning** | {s["subtask_slot"]} |
| **Default Guidance** | `cfg_text_scale = 4.0` (action: 10 steps{" / image gen: 30 steps" if s["visual_gen"] else ""}) |
| **Min Inference VRAM** | {s["vram"]} |
| **Default action mode** | {action_mode.title()} |

### Included Release Files

This repository is **self-contained** for both inference and post-training:
- BF16 `model.safetensors` or multiple shards with `model.safetensors.index.json`
- `versal_config.json` — exact architecture, sequence layout, and default CFG metadata
- `action_stats.json` — frozen `q01/q99` normalization quantiles (`eef_xyz`, `eef_rot6d`, `eef_xyz_camera`, `eef_rot6d_camera`)
- Tokenizer, vision config{", and FLUX VAE (`ae.safetensors`)" if s["visual_gen"] else ""}
- `LICENSE` (CC BY-NC 4.0)

---

## Compact 38/20 Action & Proprioception Contract

| Role | Indices | Frame & Convention | Normalization |
| :--- | :---: | :--- | :--- |
| **Proprio (`20-dim`)** | `0..9` (Right), `10..19` (Left) | Primary camera optical frame (`+X` right, `+Y` down, `+Z` forward): `xyz` (m), `rot6d` (**first 2 rows** of 3×3 `R`), `gripper` (`[0, 1]`). Set `left` to `0.0` for single-arm robots. | **Unnormalized** (`apply_to_proprio=False`) |
| **Action — Wrist Branch** | `0..8` (Right), `10..18` (Left) | Delta `xyz` (m) & `rot6d` in frozen chunk-start wrist-camera frame | `q01/q99` (`eef_xyz`, `eef_rot6d`) |
| **Action — Grippers** | `9` (Right), `19` (Left) | Absolute gripper command in `[0.0, 1.0]` | `none` (clipped `[0, 1]`) |
| **Action — Camera Branch** | `20..28` (Right), `29..37` (Left) | Delta `xyz` (m) & `rot6d` in primary camera frame (works even without wrist extrinsics) | `q01/q99` (`eef_xyz_camera`, `eef_rot6d_camera`) |

> **Important alignment details** (see full checklist in [`skills/versal-inference-deploy/SKILL.md`](https://github.com/LatentVerseTech/Versal/blob/main/skills/versal-inference-deploy/SKILL.md)):
> - **Subtask start frame**: Capture the primary camera frame once at subtask start and keep it fixed in {s["subtask_slot"]} throughout the subtask.
> - **Camera intrinsics (`normalized_pinhole_4d`)**: `[fx/W, fy/H, 2*cx/W - 1, 2*cy/H - 1]` (a centered principal point maps to `0.0, 0.0`, or pass the raw 3×3 `K` matrix directly to `VersalEngine`).
> - **Denormalization**: Always use `engine.decode_action_chunk(out["actions_normalized"], proprio, branch="camera")` with this checkpoint's `action_stats.json`.
> - **CFG**: Keep `cfg_text_scale=4.0` for reliable instruction following.

---

## Quick Start

### 1. Install & Download

```bash
git clone https://github.com/LatentVerseTech/Versal.git
cd Versal
# Follow the environment setup in the repository README before downloading weights.
huggingface-cli download {s["repo_id"]} --local-dir ./checkpoints/{model_name}
```

### 2. Interactive HTML Web Studio

```bash
python -m web.server \\
  --host 127.0.0.1 \\
  --port 7860 \\
  --autoload ./checkpoints/{model_name} \\
  --device cuda:0
```

### 3. CLI Inference (`CFG = 4.0`)

{mode_note} The example uses placeholder state and intrinsics for a smoke test. For recorded data supply `--proprio`, `--intrinsic` and any available `--wrist-calibration`. Omit missing wrist views.

```bash
python -m inference.cli \\
  --model-dir ./checkpoints/{model_name} \\
  --task action --speed {action_mode} \\
  --image /path/to/camera_front.png \\
  --subtask-start /path/to/subtask_start.png \\
  --right-wrist /path/to/right_wrist.png --left-wrist /path/to/left_wrist.png \\
  --prompt "pick up the cup and place it on the coaster" \\
  --cfg 4.0 \\
  --steps 10 --seed 42 \\
  --output ./action_chunk.json
```
{wm_section}
### 4. Python API (with Exact Pose Decoding)

```python
import numpy as np
from PIL import Image
from inference import VersalEngine

engine = VersalEngine("./checkpoints/{model_name}", device="cuda:0", speed_mode="{action_mode}")

subtask_start_img = Image.open("subtask_start.png").convert("RGB")
curr_img = Image.open("current_front.png").convert("RGB")
right_img = Image.open("right_wrist.png").convert("RGB")
left_img = Image.open("left_wrist.png").convert("RGB")
# Replace both example poses and gripper values with measured camera-frame state.
proprio = np.array([0., 0., 0., 1., 0., 0., 0., 1., 0., 0.] * 2, dtype=np.float32)

act_out = engine.predict_action(
    images={subtask_img_dict},
    prompt="pick up the cup and place it on the coaster",
    intrinsic=[0.8, 0.8, 0.0, 0.0],  # or pass raw 3x3 K matrix
    proprio=proprio,
    cfg_text_scale=4.0,
    num_timesteps=10,
    seed=42,
)
print(act_out["speed_mode"])
decoded = engine.decode_action_chunk(act_out["actions_normalized"], proprio, branch="camera")
right_xyz = decoded["right"]["xyz_camera"]      # [50, 3] meters in primary camera frame
right_rot = decoded["right"]["rotmat_camera"]   # [50, 3, 3] SO(3)
right_grip = decoded["right"]["gripper"]        # [50] in [0, 1]
{py_wm_block}```

---

## Post-Training on Custom Robot Data

Versal ships with agent-ready skills covering data conversion, post-training, and deployment:
- **Data Adapter Skill**: [`skills/versal-data-adapter/SKILL.md`](https://github.com/LatentVerseTech/Versal/blob/main/skills/versal-data-adapter/SKILL.md)
- **Post-Training Skill**: [`skills/versal-posttrain/SKILL.md`](https://github.com/LatentVerseTech/Versal/blob/main/skills/versal-posttrain/SKILL.md)
- **Inference & Deployment Skill**: [`skills/versal-inference-deploy/SKILL.md`](https://github.com/LatentVerseTech/Versal/blob/main/skills/versal-inference-deploy/SKILL.md)

```bash
MODEL_PATH=./checkpoints/{model_name} \\
DATASET_LIST_FILE=/path/to/my_datasets.yaml \\
  bash {s["posttrain_script"]}
```

The post-training launcher automatically transfers the frozen `q01/q99` quantiles from `./checkpoints/{model_name}/action_stats.json` and preserves `text_cond_dropout_prob=0.1` so `CFG=4.0` remains effective after fine-tuning.

---

## Limitations & Safety

- **Physical Robot Safety**: Always validate decoded action trajectories offline (coordinate frame, meter units, rotation orthogonality, control frequency) and enforce workspace bounds and velocity/acceleration clamps in your low-level robot controller before executing on physical hardware.
- **Non-Commercial Scope**: Released weights are intended for academic research and non-commercial evaluation only.

---

## License

This model and the accompanying Versal codebase are licensed under the **Creative Commons Attribution-NonCommercial 4.0 International Public License (CC BY-NC 4.0)** — see [`LICENSE`](https://github.com/LatentVerseTech/Versal/blob/main/LICENSE) and [https://creativecommons.org/licenses/by-nc/4.0/](https://creativecommons.org/licenses/by-nc/4.0/).

For commercial licensing inquiries, please contact **LatentVerseTech**.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", choices=sorted(MODEL_SPECS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_model_card(args.model_name), encoding="utf-8")
    print(f"Wrote Model Card for {args.model_name} -> {args.output}")


if __name__ == "__main__":
    main()
