---
license: cc-by-nc-4.0
license_name: cc-by-nc-4.0
license_link: https://creativecommons.org/licenses/by-nc/4.0/
library_name: transformers
pipeline_tag: robotics
tags:
  - robotics
  - embodied-ai
  - world-model
  - image-generation
  - versal
  - action-prediction
  - flow-matching
  - manipulation
---

# Versal-16B (`LatentVerseTech/versal16b`)

[![Blog](https://img.shields.io/badge/Blog-Versal_Release-0e5c47.svg)](https://latentversetech.com/blog/versal.html)
[![Technical Report](https://img.shields.io/badge/Report-PDF-b4533c.svg)](https://latentversetech.com/assets/docs/versal_technical_report.pdf)
[![Versal API](https://img.shields.io/badge/API-Versal-1f6feb.svg)](https://versal.latentversetech.com)
[![GitHub](https://img.shields.io/badge/Code-LatentVerseTech%2FVersal-black.svg)](https://github.com/LatentVerseTech/Versal)
[![VersalScope](https://img.shields.io/badge/Benchmark-VersalScope-2d5b88.svg)](https://github.com/LatentVerseTech/VersalScope)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC_BY--NC_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

<p align="center">
  <img src="assets/versal_overview.png" alt="Versal Overview" width="100%" />
</p>

**Versal-16B** is the unified three-expert world-model and manipulation checkpoint in the **Versal** family, built on the Mixture-of-Transformers (MoT) UAM architecture with a BAGEL-initialized VLM, a single-pass FLUX-VAE visual-dynamics expert, and a dense flow-matching action expert. In addition to compact 38/20 action chunk prediction at **229.6 ms/chunk (4.35 Hz)** without CFG (**283.3 ms / 3.53 Hz** at `CFG=4.0`) on an RTX PRO 6000, Versal-16B natively generates future subgoal images conditioned on visual observations and natural language.

**Versal** is pre-trained exclusively on **21,446 hours** of demonstrations retained after cleaning and filtering public open-source robot datasets (zero proprietary post-training data), combining explicit camera-geometry conditioning, hierarchical multi-granularity atomic language annotations, and a unified **dual-camera fixed-frame TCP** action interface (`38-dim action / 20-dim proprioception`, zero robot-specific joint channels).

- **Release Blog & Rollout Galleries**: [https://latentversetech.com/blog/versal.html](https://latentversetech.com/blog/versal.html)
- **Technical Report (PDF)**: [https://latentversetech.com/assets/docs/versal_technical_report.pdf](https://latentversetech.com/assets/docs/versal_technical_report.pdf)
- **Official Codebase (GitHub)**: [https://github.com/LatentVerseTech/Versal](https://github.com/LatentVerseTech/Versal)
- **VersalScope Simulation Benchmark (GitHub)**: [https://github.com/LatentVerseTech/VersalScope](https://github.com/LatentVerseTech/VersalScope)
- **Hosted Versal API (40+ Embodiments)**: [https://versal.latentversetech.com](https://versal.latentversetech.com)
- **Model Family**: [`versal4b`](https://huggingface.co/LatentVerseTech/versal4b) · [`versal9b`](https://huggingface.co/LatentVerseTech/versal9b) · [`versal16b`](https://huggingface.co/LatentVerseTech/versal16b)
- **License**: **CC BY-NC 4.0** (Non-Commercial use only; see [License](#license))

---

## Model Specifications

| Property | Specification |
| :--- | :--- |
| **Backbone** | Unified 3-Expert MoT: VLM (Qwen2-MoT + SigLIP) + Single-Pass FLUX-VAE World Model + Dense Flow-Matching Action Expert |
| **Parameters** | ~16B (self-contained BF16 safetensors) |
| **Capabilities** | **Future Subgoal Image Generation (World Model)**, Compact 38/20 Action Chunk Prediction (50 steps), VQA |
| **Action / Proprio Space** | Compact **38-dim action / 20-dim proprioception** (bimanual & single-arm dual-camera TCP + gripper, 50-step chunk) |
| **Action Expert** | shared MoT width, intermediate=3584, AdaLN, beta flow sampling |
| **Vision Patching** | 14 ViT / 16 VAE (max area 65,536) |
| **Subtask Start Conditioning** | `current_image_vae` (clean FLUX-VAE frame captured at subtask start) |
| **Default Guidance** | `cfg_text_scale = 4.0` (action: 10 Euler steps / image gen: 30 steps) |
| **Min Inference VRAM** | ~40 GB (BF16) |
| **Default Action Mode** | Standard |
| **Inference Latency (RTX PRO 6000)** | **229.6 ms (4.35 Hz)** no CFG · **283.3 ms (3.53 Hz)** at CFG=4.0 (**8.73× / 13.49×** speedup on RTX PRO 6000) |

### Included Release Files

This repository is **self-contained** for both inference and post-training:
- BF16 `model.safetensors` (or sharded safetensors with `model.safetensors.index.json`)
- `versal_config.json` — exact architecture, sequence layout, and default CFG metadata
- `action_stats.json` — frozen `q01/q99` normalization quantiles (`eef_xyz`, `eef_rot6d`, `eef_xyz_camera`, `eef_rot6d_camera`)
- Tokenizer and vision config, plus FLUX VAE (`ae.safetensors`)
- `LICENSE` (CC BY-NC 4.0)

---

## Documentation & Agent-Ready Skills

Full operational instructions (environment setup, Web Studio, CLI flags, `Flash` vs. `Standard` verification, custom dataset conversion, FSDP post-training, and BF16 release export) live in the main GitHub repository:

| Resource | Purpose |
| :--- | :--- |
| **[Detailed Usage Guide (`docs/USAGE.md`)](https://github.com/LatentVerseTech/Versal/blob/main/docs/USAGE.md)** | End-to-end installation, Web Studio, CLI/Python inference, post-training & BF16 export |
| **[Environment Stack (`ENVIRONMENT.md`)](https://github.com/LatentVerseTech/Versal/blob/main/ENVIRONMENT.md)** | Pinned CUDA, PyTorch, Triton, FlashAttention-2 & `fla-core` versions |
| **[Data Adapter Skill](https://github.com/LatentVerseTech/Versal/blob/main/skills/versal-data-adapter/SKILL.md)** | VerseFlow Lance schema, calibration & 38/20 coordinate alignment contract |
| **[Post-Training Skill](https://github.com/LatentVerseTech/Versal/blob/main/skills/versal-posttrain/SKILL.md)** | Fine-tuning with frozen `q01/q99` stats transfer & `CFG=4.0` dropout preservation |
| **[Inference & Deployment Skill](https://github.com/LatentVerseTech/Versal/blob/main/skills/versal-inference-deploy/SKILL.md)** | Robot controller alignment, subtask-start conditioning, pose decoding & Web Studio |

---

## Compact 38/20 Action & Proprioception Contract

| Role | Indices | Frame & Convention | Normalization |
| :--- | :---: | :--- | :--- |
| **Proprio (`20-dim`)** | `0..9` (Right), `10..19` (Left) | Primary camera optical frame (`+X` right, `+Y` down, `+Z` forward): `xyz` (m), `rot6d` (**first 2 rows** of 3×3 `R`), `gripper` (`[0, 1]`). Set `left` to `0.0` for single-arm robots. | **Unnormalized** (`apply_to_proprio=False`) |
| **Action — Wrist Branch** | `0..8` (Right), `10..18` (Left) | Delta `xyz` (m) & `rot6d` in frozen chunk-start wrist-camera frame | `q01/q99` (`eef_xyz`, `eef_rot6d`) |
| **Action — Grippers** | `9` (Right), `19` (Left) | Absolute gripper command in `[0.0, 1.0]` | `none` (clipped `[0, 1]`) |
| **Action — Camera Branch** | `20..28` (Right), `29..37` (Left) | Delta `xyz` (m) & `rot6d` in primary camera frame (works even without wrist extrinsics) | `q01/q99` (`eef_xyz_camera`, `eef_rot6d_camera`) |

> **Key alignment reminders** (see [`skills/versal-inference-deploy/SKILL.md`](https://github.com/LatentVerseTech/Versal/blob/main/skills/versal-inference-deploy/SKILL.md)): keep the initial head-camera frame fixed in `current_image_vae` (clean FLUX-VAE frame captured at subtask start) throughout each subtask; pass camera intrinsics as `normalized_pinhole_4d = [fx/W, fy/H, 2*cx/W - 1, 2*cy/H - 1]` (or raw 3×3 `K`); always decode via `engine.decode_action_chunk(..., branch="camera")` using this checkpoint's `action_stats.json`; keep `cfg_text_scale=4.0`.

---

## Quick Start

```bash
git clone https://github.com/LatentVerseTech/Versal.git
cd Versal
# Follow docs/USAGE.md and ENVIRONMENT.md for environment setup, then download weights:
huggingface-cli download LatentVerseTech/versal16b --local-dir ./checkpoints/versal16b
```

### Minimal Python Inference

```python
import numpy as np
from PIL import Image
from inference import VersalEngine

engine = VersalEngine("./checkpoints/versal16b", device="cuda:0", speed_mode="standard")

subtask_start_img = Image.open("subtask_start.png").convert("RGB")
curr_img = Image.open("current_front.png").convert("RGB")
right_img = Image.open("right_wrist.png").convert("RGB")
left_img = Image.open("left_wrist.png").convert("RGB")
# Replace example poses and gripper values with measured primary-camera-frame robot state.
proprio = np.array([0., 0., 0., 1., 0., 0., 0., 1., 0., 0.] * 2, dtype=np.float32)

act_out = engine.predict_action(
    images={"vit_1": curr_img, "vit_2": right_img, "vit_3": left_img, "current_image_vae": subtask_start_img},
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

# Future subgoal image generation (World Model, default cfg_text_scale=4.0, 30 steps)
wm_out = engine.generate_image(
    images={"vit_1": curr_img, "vit_2": right_img, "vit_3": left_img, "current_image_vae": subtask_start_img},
    prompt="pick up the cup and place it on the coaster",
    cfg_text_scale=4.0,
    num_timesteps=30,
)
wm_out["image"].save("future_subgoal.png")
```

For CLI commands, the interactive HTML Web Studio, `Flash` vs. `Standard` comparison, and FSDP post-training (`scripts/posttrain_versal16b.sh`), see **[`docs/USAGE.md`](https://github.com/LatentVerseTech/Versal/blob/main/docs/USAGE.md)**.

---

## Limitations & Safety

- **Physical Robot Safety**: Always validate decoded action trajectories offline (coordinate frame, meter units, rotation orthogonality, control frequency) and enforce workspace bounds and velocity/acceleration clamps in your low-level robot controller before executing on physical hardware.
- **Non-Commercial Scope**: Released weights are intended for academic research and non-commercial evaluation only.

---

## Citation

```bibtex
@misc{latentverse2026versal,
  author       = {{LatentVerse Team}},
  title        = {{Versal: Generalizable, Language-Steerable Control Across Every Robot}},
  year         = {2026},
  howpublished = {LatentVerse Blog},
  url          = {https://latentversetech.com/blog/versal.html}
}
```

---

## License

This model and the accompanying Versal codebase are licensed under the **Creative Commons Attribution-NonCommercial 4.0 International Public License (CC BY-NC 4.0)** — see [`LICENSE`](https://github.com/LatentVerseTech/Versal/blob/main/LICENSE) and [https://creativecommons.org/licenses/by-nc/4.0/](https://creativecommons.org/licenses/by-nc/4.0/).

For commercial licensing inquiries, please contact **LatentVerseTech**.
