#!/usr/bin/env python3
"""Generate standardized CC BY-NC 4.0 HuggingFace Model Cards for Versal models."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


BLOG_URL = "https://latentversetech.com/blog/versal.html"
REPORT_URL = "https://latentversetech.com/assets/docs/versal_technical_report.pdf"
API_URL = "https://versal.latentversetech.com"
GITHUB_URL = "https://github.com/LatentVerseTech/Versal"
VERSALSCOPE_URL = "https://github.com/LatentVerseTech/VersalScope"
USAGE_URL = f"{GITHUB_URL}/blob/main/docs/USAGE.md"
ENV_URL = f"{GITHUB_URL}/blob/main/ENVIRONMENT.md"
SKILL_DATA_URL = f"{GITHUB_URL}/blob/main/skills/versal-data-adapter/SKILL.md"
SKILL_TRAIN_URL = f"{GITHUB_URL}/blob/main/skills/versal-posttrain/SKILL.md"
SKILL_DEPLOY_URL = f"{GITHUB_URL}/blob/main/skills/versal-inference-deploy/SKILL.md"


MODEL_SPECS: dict[str, dict[str, Any]] = {
    "versal4b": {
        "title": "Versal-4B",
        "repo_id": "LatentVerseTech/versal4b",
        "backbone": "Qwen3.5-4B Multimodal Backbone + Dense Flow-Matching Action Expert",
        "params": "~4.9B",
        "vram": "~12 GB (BF16)",
        "latency": "**58.1 ms (17.2 Hz)** no CFG · **74.0 ms (13.5 Hz)** at CFG=4.0 (**19.62× / 30.40×** speedup on RTX PRO 6000)",
        "capabilities": "Compact 38/20 Action Chunk Prediction (50 steps), Visual Question Answering (VQA)",
        "role_summary": (
            "**Versal-4B** is the compact, high-frequency model in the **Versal** family — purpose-built for "
            "low-latency edge deployment and rapid few-shot adaptation. Running at **58.1 ms/chunk (17.2 Hz)** "
            "without CFG (**74.0 ms / 13.5 Hz** at `CFG=4.0`) on an NVIDIA RTX PRO 6000, Versal-4B was used in "
            "our few-shot adaptation benchmark (for fair parameter parity against smaller baselines), where just "
            "**10 SFT demonstrations + 40 DAgger corrections** (~14.8 min active data per task) lift mean success "
            "across four contact-rich YAM tasks from **0% → 38.8% → 91.3%** (vs. 53.8% for π₀.₅)."
        ),
        "visual_gen": False,
        "vit_patch": "32 (max area 65,536)",
        "action_expert": "hidden=1024, intermediate=4096, AdaLN, beta flow sampling",
        "subtask_slot": "`vit_0` (fixed primary-camera frame captured at subtask start)",
        "posttrain_script": "scripts/posttrain_versal4b.sh",
        "tags": ["robotics", "embodied-ai", "versal", "action-prediction", "flow-matching", "manipulation"],
    },
    "versal9b": {
        "title": "Versal-9B",
        "repo_id": "LatentVerseTech/versal9b",
        "backbone": "Qwen3.5-9B Multimodal Backbone + Dense Flow-Matching Action Expert",
        "params": "~9.5B",
        "vram": "~20 GB (BF16)",
        "latency": "**68.9 ms (14.5 Hz)** no CFG · **89.2 ms (11.2 Hz)** at CFG=4.0 (**16.17× / 24.93×** speedup on RTX PRO 6000)",
        "capabilities": "Compact 38/20 Action Chunk Prediction (50 steps), Visual Question Answering (VQA)",
        "role_summary": (
            "**Versal-9B** is the flagship generalist manipulation checkpoint in the **Versal** family and the "
            "primary evaluation model in our technical report and release blog. Without any post-training, a single "
            "Versal-9B checkpoint achieves **92.7%** success on YAM and **52.5%** zero-shot success on two completely "
            "unseen embodiments (**50.9%** Tianji, **54.1%** LimX) across 22 real-world tasks, leads instruction "
            "following on **[VersalScope](https://github.com/LatentVerseTech/VersalScope)** (360 subtasks / 1,800 rollouts), stays robust across six languages, and "
            "runs at **68.9 ms/chunk (14.5 Hz)** without CFG (**89.2 ms / 11.2 Hz** at `CFG=4.0`) on an RTX PRO 6000."
        ),
        "visual_gen": False,
        "vit_patch": "32 (max area 65,536)",
        "action_expert": "hidden=1024, intermediate=4096, AdaLN, beta flow sampling",
        "subtask_slot": "`vit_0` (fixed primary-camera frame captured at subtask start)",
        "posttrain_script": "scripts/posttrain_versal9b.sh",
        "tags": ["robotics", "embodied-ai", "versal", "action-prediction", "flow-matching", "manipulation"],
    },
    "versal16b": {
        "title": "Versal-16B",
        "repo_id": "LatentVerseTech/versal16b",
        "backbone": "Unified 3-Expert MoT: VLM (Qwen2-MoT + SigLIP) + Single-Pass FLUX-VAE World Model + Dense Flow-Matching Action Expert",
        "params": "~16B",
        "vram": "~40 GB (BF16)",
        "latency": "**229.6 ms (4.35 Hz)** no CFG · **283.3 ms (3.53 Hz)** at CFG=4.0 (**8.73× / 13.49×** speedup on RTX PRO 6000)",
        "capabilities": "**Future Subgoal Image Generation (World Model)**, Compact 38/20 Action Chunk Prediction (50 steps), VQA",
        "role_summary": (
            "**Versal-16B** is the unified three-expert world-model and manipulation checkpoint in the **Versal** "
            "family, built on the Mixture-of-Transformers (MoT) UAM architecture with a BAGEL-initialized VLM, a "
            "single-pass FLUX-VAE visual-dynamics expert, and a dense flow-matching action expert. In addition to "
            "compact 38/20 action chunk prediction at **229.6 ms/chunk (4.35 Hz)** without CFG (**283.3 ms / 3.53 Hz** "
            "at `CFG=4.0`) on an RTX PRO 6000, Versal-16B natively generates future subgoal images conditioned on "
            "visual observations and natural language."
        ),
        "visual_gen": True,
        "vit_patch": "14 ViT / 16 VAE (max area 65,536)",
        "action_expert": "shared MoT width, intermediate=3584, AdaLN, beta flow sampling",
        "subtask_slot": "`current_image_vae` (clean FLUX-VAE frame captured at subtask start)",
        "posttrain_script": "scripts/posttrain_versal16b.sh",
        "tags": [
            "robotics",
            "embodied-ai",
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

    action_mode = "standard" if s["visual_gen"] else "flash"
    subtask_img_dict = (
        '{"vit_1": curr_img, "vit_2": right_img, "vit_3": left_img, "current_image_vae": subtask_start_img}'
        if s["visual_gen"]
        else '{"vit_0": subtask_start_img, "vit_1": curr_img, "vit_2": right_img, "vit_3": left_img}'
    )

    py_wm_block = ""
    if s["visual_gen"]:
        py_wm_block = """
# Future subgoal image generation (World Model, default cfg_text_scale=4.0, 30 steps)
wm_out = engine.generate_image(
    images={"vit_1": curr_img, "vit_2": right_img, "vit_3": left_img, "current_image_vae": subtask_start_img},
    prompt="pick up the cup and place it on the coaster",
    cfg_text_scale=4.0,
    num_timesteps=30,
)
wm_out["image"].save("future_subgoal.png")
"""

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

[![Blog](https://img.shields.io/badge/Blog-Versal_Release-0e5c47.svg)]({BLOG_URL})
[![Technical Report](https://img.shields.io/badge/Report-PDF-b4533c.svg)]({REPORT_URL})
[![Versal API](https://img.shields.io/badge/API-Versal-1f6feb.svg)]({API_URL})
[![GitHub](https://img.shields.io/badge/Code-LatentVerseTech%2FVersal-black.svg)]({GITHUB_URL})
[![VersalScope](https://img.shields.io/badge/Benchmark-VersalScope-2d5b88.svg)]({VERSALSCOPE_URL})
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC_BY--NC_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

<p align="center">
  <img src="assets/versal_overview.png" alt="Versal Overview" width="100%" />
</p>

{s["role_summary"]}

**Versal** is pre-trained exclusively on **21,446 hours** of demonstrations retained after cleaning and filtering public open-source robot datasets (zero proprietary post-training data), combining explicit camera-geometry conditioning, hierarchical multi-granularity atomic language annotations, and a unified **dual-camera fixed-frame TCP** action interface (`38-dim action / 20-dim proprioception`, zero robot-specific joint channels).

- **Release Blog & Rollout Galleries**: [{BLOG_URL}]({BLOG_URL})
- **Technical Report (PDF)**: [{REPORT_URL}]({REPORT_URL})
- **Official Codebase (GitHub)**: [{GITHUB_URL}]({GITHUB_URL})
- **VersalScope Simulation Benchmark (GitHub)**: [{VERSALSCOPE_URL}]({VERSALSCOPE_URL})
- **Hosted Versal API (40+ Embodiments)**: [{API_URL}]({API_URL})
- **Model Family**: [`versal4b`](https://huggingface.co/LatentVerseTech/versal4b) · [`versal9b`](https://huggingface.co/LatentVerseTech/versal9b) · [`versal16b`](https://huggingface.co/LatentVerseTech/versal16b)
- **License**: **CC BY-NC 4.0** (Non-Commercial use only; see [License](#license))

---

## Model Specifications

| Property | Specification |
| :--- | :--- |
| **Backbone** | {s["backbone"]} |
| **Parameters** | {s["params"]} (self-contained BF16 safetensors) |
| **Capabilities** | {s["capabilities"]} |
| **Action / Proprio Space** | Compact **38-dim action / 20-dim proprioception** (bimanual & single-arm dual-camera TCP + gripper, 50-step chunk) |
| **Action Expert** | {s["action_expert"]} |
| **Vision Patching** | {s["vit_patch"]} |
| **Subtask Start Conditioning** | {s["subtask_slot"]} |
| **Default Guidance** | `cfg_text_scale = 4.0` (action: 10 Euler steps{" / image gen: 30 steps" if s["visual_gen"] else ""}) |
| **Min Inference VRAM** | {s["vram"]} |
| **Default Action Mode** | {action_mode.title()} |
| **Inference Latency (RTX PRO 6000)** | {s["latency"]} |

### Included Release Files

This repository is **self-contained** for both inference and post-training:
- BF16 `model.safetensors` (or sharded safetensors with `model.safetensors.index.json`)
- `versal_config.json` — exact architecture, sequence layout, and default CFG metadata
- `action_stats.json` — frozen `q01/q99` normalization quantiles (`eef_xyz`, `eef_rot6d`, `eef_xyz_camera`, `eef_rot6d_camera`)
- Tokenizer and vision config{", plus FLUX VAE (`ae.safetensors`)" if s["visual_gen"] else ""}
- `LICENSE` (CC BY-NC 4.0)

---

## Documentation & Agent-Ready Skills

Full operational instructions (environment setup, Web Studio, CLI flags, `Flash` vs. `Standard` verification, custom dataset conversion, FSDP post-training, and BF16 release export) live in the main GitHub repository:

| Resource | Purpose |
| :--- | :--- |
| **[Detailed Usage Guide (`docs/USAGE.md`)]({USAGE_URL})** | End-to-end installation, Web Studio, CLI/Python inference, post-training & BF16 export |
| **[Environment Stack (`ENVIRONMENT.md`)]({ENV_URL})** | Pinned CUDA, PyTorch, Triton, FlashAttention-2 & `fla-core` versions |
| **[Data Adapter Skill]({SKILL_DATA_URL})** | VerseFlow Lance schema, calibration & 38/20 coordinate alignment contract |
| **[Post-Training Skill]({SKILL_TRAIN_URL})** | Fine-tuning with frozen `q01/q99` stats transfer & `CFG=4.0` dropout preservation |
| **[Inference & Deployment Skill]({SKILL_DEPLOY_URL})** | Robot controller alignment, subtask-start conditioning, pose decoding & Web Studio |

---

## Compact 38/20 Action & Proprioception Contract

| Role | Indices | Frame & Convention | Normalization |
| :--- | :---: | :--- | :--- |
| **Proprio (`20-dim`)** | `0..9` (Right), `10..19` (Left) | Primary camera optical frame (`+X` right, `+Y` down, `+Z` forward): `xyz` (m), `rot6d` (**first 2 rows** of 3×3 `R`), `gripper` (`[0, 1]`). Set `left` to `0.0` for single-arm robots. | **Unnormalized** (`apply_to_proprio=False`) |
| **Action — Wrist Branch** | `0..8` (Right), `10..18` (Left) | Delta `xyz` (m) & `rot6d` in frozen chunk-start wrist-camera frame | `q01/q99` (`eef_xyz`, `eef_rot6d`) |
| **Action — Grippers** | `9` (Right), `19` (Left) | Absolute gripper command in `[0.0, 1.0]` | `none` (clipped `[0, 1]`) |
| **Action — Camera Branch** | `20..28` (Right), `29..37` (Left) | Delta `xyz` (m) & `rot6d` in primary camera frame (works even without wrist extrinsics) | `q01/q99` (`eef_xyz_camera`, `eef_rot6d_camera`) |

> **Key alignment reminders** (see [`skills/versal-inference-deploy/SKILL.md`]({SKILL_DEPLOY_URL})): keep the initial head-camera frame fixed in {s["subtask_slot"]} throughout each subtask; pass camera intrinsics as `normalized_pinhole_4d = [fx/W, fy/H, 2*cx/W - 1, 2*cy/H - 1]` (or raw 3×3 `K`); always decode via `engine.decode_action_chunk(..., branch="camera")` using this checkpoint's `action_stats.json`; keep `cfg_text_scale=4.0`.

---

## Quick Start

```bash
git clone {GITHUB_URL}.git
cd Versal
# Follow docs/USAGE.md and ENVIRONMENT.md for environment setup, then download weights:
huggingface-cli download {s["repo_id"]} --local-dir ./checkpoints/{model_name}
```

### Minimal Python Inference

```python
import numpy as np
from PIL import Image
from inference import VersalEngine

engine = VersalEngine("./checkpoints/{model_name}", device="cuda:0", speed_mode="{action_mode}")

subtask_start_img = Image.open("subtask_start.png").convert("RGB")
curr_img = Image.open("current_front.png").convert("RGB")
right_img = Image.open("right_wrist.png").convert("RGB")
left_img = Image.open("left_wrist.png").convert("RGB")
# Replace example poses and gripper values with measured primary-camera-frame robot state.
proprio = np.array([0., 0., 0., 1., 0., 0., 0., 1., 0., 0.] * 2, dtype=np.float32)

act_out = engine.predict_action(
    images={subtask_img_dict},
    prompt="pick up the cup and place it on the coaster",
    intrinsic=[0.8, 0.8, 0.0, 0.0],  # normalized_pinhole_4d or raw 3x3 K
    proprio=proprio,
    cfg_text_scale=4.0,
    num_timesteps=10,
    seed=42,
)
decoded = engine.decode_action_chunk(act_out["actions_normalized"], proprio, branch="camera")
right_xyz = decoded["right"]["xyz_camera"]      # [50, 3] meters in primary camera frame
right_rot = decoded["right"]["rotmat_camera"]   # [50, 3, 3] SO(3)
right_grip = decoded["right"]["gripper"]        # [50] in [0, 1]
{py_wm_block}```

For CLI commands, the interactive HTML Web Studio, `Flash` vs. `Standard` comparison, and FSDP post-training (`{s["posttrain_script"]}`), see **[`docs/USAGE.md`]({USAGE_URL})**.

---

## Limitations & Safety

- **Physical Robot Safety**: Always validate decoded action trajectories offline (coordinate frame, meter units, rotation orthogonality, control frequency) and enforce workspace bounds and velocity/acceleration clamps in your low-level robot controller before executing on physical hardware.
- **Non-Commercial Scope**: Released weights are intended for academic research and non-commercial evaluation only.

---

## Citation

```bibtex
@misc{{latentverse2026versal,
  author       = {{{{LatentVerse Team}}}},
  title        = {{{{Versal: Generalizable, Language-Steerable Control Across Every Robot}}}},
  year         = {{2026}},
  howpublished = {{LatentVerse Blog}},
  url          = {{{BLOG_URL}}}
}}
```

---

## License

This model and the accompanying Versal codebase are licensed under the **Creative Commons Attribution-NonCommercial 4.0 International Public License (CC BY-NC 4.0)** — see [`LICENSE`]({GITHUB_URL}/blob/main/LICENSE) and [https://creativecommons.org/licenses/by-nc/4.0/](https://creativecommons.org/licenses/by-nc/4.0/).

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
