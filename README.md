# Versal: Generalizable, Language-Steerable Control Across Every Robot

[![Blog](https://img.shields.io/badge/Blog-Versal_Release-0e5c47.svg)](https://latentversetech.com/blog/versal.html)
[![Versal API](https://img.shields.io/badge/API-Versal_Platform-1f6feb.svg)](https://versal.latentversetech.com/platform/)
[![HuggingFace 4B](https://img.shields.io/badge/%F0%9F%A4%97-versal4b-ffd21e.svg)](https://huggingface.co/LatentVerseTech/versal4b)
[![HuggingFace 9B](https://img.shields.io/badge/%F0%9F%A4%97-versal9b-ffd21e.svg)](https://huggingface.co/LatentVerseTech/versal9b)
[![HuggingFace 16B](https://img.shields.io/badge/%F0%9F%A4%97-versal16b-ffd21e.svg)](https://huggingface.co/LatentVerseTech/versal16b)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC_BY--NC_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

> **A cross-embodiment generalist manipulation model steered by detailed natural language — purpose-built as the high-frequency physical execution substrate for agentic robotics.**

---

## Overview

Reasoning models have begun to understand the physical world and plan complex tasks, yet a universal action interface between high-level intent and real-world physical motion has remained missing. Driving every joint step directly from a reasoning model creates latency and contact-control bottlenecks, while training bespoke policies for each machine keeps robotics fragmented.

**Versal** bridges this gap through **grounded pre-training** exclusively on **21,446 hours** of demonstrations retained after cleaning and filtering public open-source robot datasets (zero proprietary post-training data). Rather than treating pre-training as a fine-tune-only warm start, Versal aligns four design pillars so that a single pretrained checkpoint deploys directly across robots:

- **Explicit Camera-Geometry Conditioning**: Multi-view RGB observations paired with explicit head and wrist camera calibration tokens.
- **Strict Language–Action Correspondence**: Hierarchical multi-granularity atomic action annotations with kinematic segmentation, idle trimming, and velocity alignment (`q99 = 0.020 m/step`) so natural language directly controls arm selection, approach direction, and motion constraints.
- **Unified Dual-Camera Fixed-Frame TCP Action Space**: A compact **38-dim action / 20-dim proprioception** (`50-step` chunk) fingertip interface anchored in calibrated head and wrist camera frames, removing robot-specific joint channels altogether.
- **Asynchronous Agentic Dual-System Control**: High-level LLM agents handle planning, detailed instruction expansion, and error recovery while Versal delivers smooth, high-frequency contact-rich execution.

Read the full story, interactive rollout galleries, and technical details in the **[Versal Release Blog](https://latentversetech.com/blog/versal.html)**.

---

## Key Highlights

- **Cross-Embodiment Zero-Shot Transfer**: Across 22 real-world tasks spanning four skill families, a single pretrained **Versal-9B** checkpoint achieves **92.7%** success on YAM and **52.5%** zero-shot success on two completely unseen embodiments (**50.9%** on Tianji, **54.1%** on LimX) — outperforming Poke Aurora (33.4%), Dream-1 (13.0%), and Ora (0.9%) with zero post-training.
- **Fine-Grained Language Steerability & VersalScope**: On **VersalScope** (360 atomic subtasks across 42 scenes and 1,800 rollouts), Versal disentangles trajectory-level instruction following from task completion across ARX X5 and unseen Franka 2F-85 and Tianji Marvin arms, while remaining robust across six languages (EN 91.7%, Mixed 90.0%, ZH 88.3%, JA 86.7%, RU 81.7%, PT 73.3%) without translation or tuning.
- **Rapid Few-Shot Precision Adaptation**: Because the pretrained checkpoint already captures ~80% of task structure and only lacks the final contact-rich alignment, fine-tuning **Versal-4B** (used for fair parameter parity against smaller baselines) with just **10 SFT demonstrations + 40 DAgger corrections** (~14.8 min active data/task) lifts mean success across four precision YAM tasks from **0% → 38.8% → 91.3%** (vs. 53.8% for π₀.₅).
- **Agentic Dual-System Execution**: Pairing **GPT-6.3-Astra** with zero-shot **Versal** cuts real-robot four-stage YAM desk-tidying time by **37.0%** (208.0 s → 131.0 s) and improves full-horizon RoboDojo completion (**40.5%** vs. 35.7%) with a **1.40×** wall-clock speedup and **37%** fewer VLM calls.
- **Real-Time Inference Optimization**: Packed multi-view prefixes, CUDA graphs, fused kernels, batched `CFG=4.0`, and tuned GEMMs deliver up to **30.40×** speedup on an NVIDIA RTX PRO 6000 — reaching **58.1 ms (17.2 Hz)** on **Versal-4B** and **68.9 ms (14.5 Hz)** on **Versal-9B**.

---

## Open-Source Models & Inference Speed

All three released checkpoints are self-contained BF16 models using the same compact **38-dim action / 20-dim proprioception** (50-step chunk) interface with default `cfg_text_scale = 4.0`. Latency is measured on an **NVIDIA RTX PRO 6000** (10 Euler steps, BF16 backbone, FP32 chunk transfer to host):

| Model | HuggingFace Hub | Architecture & Capabilities | Min VRAM | Default Mode | No CFG (ms / Hz) | CFG = 4.0 (ms / Hz) | Speedup vs. Eager |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Versal-4B** | [`LatentVerseTech/versal4b`](https://huggingface.co/LatentVerseTech/versal4b) | Qwen3.5-4B + Dense Flow-Matching Action Expert · Fast edge deployment & few-shot adaptation | ~12 GB | Flash | **58.1 ms** (17.2 Hz) | **74.0 ms** (13.5 Hz) | **19.62× / 30.40×** |
| **Versal-9B** | [`LatentVerseTech/versal9b`](https://huggingface.co/LatentVerseTech/versal9b) | Qwen3.5-9B + Dense Flow-Matching Action Expert · Flagship zero-shot evaluation checkpoint | ~20 GB | Flash | **68.9 ms** (14.5 Hz) | **89.2 ms** (11.2 Hz) | **16.17× / 24.93×** |
| **Versal-16B** | [`LatentVerseTech/versal16b`](https://huggingface.co/LatentVerseTech/versal16b) | Unified 3-Expert MoT (VLM + Single-Pass FLUX-VAE World Model + Action Expert) · **Future Image Generation** + Action | ~40 GB | Standard | **229.6 ms** (4.35 Hz) | **283.3 ms** (3.53 Hz) | **8.73× / 13.49×** |

---

## Documentation & Agent-Ready Skills

Detailed installation, inference, post-training, and deployment instructions are maintained in dedicated guides and **Agent-Ready Skills** (designed for both human engineers and AI coding agents):

| Guide / Skill | Scope |
| :--- | :--- |
| **[`docs/USAGE.md`](docs/USAGE.md)** | Complete setup, Web Studio, CLI & Python inference (`Flash` / `Standard`, `CFG=4.0`), custom dataset post-training, and BF16 release export |
| **[`ENVIRONMENT.md`](ENVIRONMENT.md)** | Pinned CUDA, PyTorch, Triton, FlashAttention-2, `fla-core`, and PyLance stack for speed reproducibility |
| **[`skills/versal-data-adapter/SKILL.md`](skills/versal-data-adapter/SKILL.md)** | Agent skill: VerseFlow Lance data format, camera calibration & 38/20 coordinate alignment |
| **[`skills/versal-posttrain/SKILL.md`](skills/versal-posttrain/SKILL.md)** | Agent skill: FSDP post-training with frozen `q01/q99` stats transfer, `CFG=4.0` dropout & throughput recipes |
| **[`skills/versal-inference-deploy/SKILL.md`](skills/versal-inference-deploy/SKILL.md)** | Agent skill: Real-robot & simulator deployment, subtask-start conditioning, pose decoding & Web Studio |

### Quick Start

```bash
git clone https://github.com/LatentVerseTech/Versal.git
cd Versal
# 1. Install pinned environment (see docs/USAGE.md & ENVIRONMENT.md)
# 2. Download a checkpoint (versal4b, versal9b, or versal16b)
huggingface-cli download LatentVerseTech/versal9b --local-dir ./checkpoints/versal9b
# 3. Launch the interactive HTML Web Studio (or see docs/USAGE.md for CLI / Python / post-training)
python -m web.server --host 127.0.0.1 --port 7860 --autoload ./checkpoints/versal9b --device cuda:0
```

---

## Versal API

Want to run Versal on your robot without self-hosting GPUs? The **[Versal API Platform](https://versal.latentversetech.com/platform/)** is free to try and supports **over 40 robot embodiments** (with guided camera calibration and **Pro** / **Flash** tiers).

---

## Repository Structure

```text
├── configs/datasets/          # Post-training YAML templates (38/20 compact slot contract)
├── data/                      # VerseFlow Lance preprocessing, reader, unified action codec & stats transfer
├── docs/                      # Detailed Usage Guide (USAGE.md) & HuggingFace Model Cards
├── inference/                 # Fast inference engine (Flash & Standard, CUDA graphs, batched CFG=4.0, CLI)
├── modeling/                  # Converged dense architectures for versal4b, versal9b, and versal16b
├── scripts/                   # Single-node & multi-node FSDP post-training launchers
├── skills/                    # Agent-ready Skills for data adaptation, post-training & robot deployment
├── tools/                     # Environment checker, Verse dataset builder, BF16 release exporter
├── train/                     # Converged FSDP post-training trainer
├── web/                       # Interactive HTML Studio for action testing & versal16b image generation
├── ENVIRONMENT.md             # Pinned software & kernel stack
└── requirements.txt
```

---

## Citation

If you find Versal useful in your research, please cite:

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

Both the Versal codebase and released model checkpoints (`versal4b`, `versal9b`, `versal16b`) are licensed under **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** — see [`LICENSE`](LICENSE) and [creativecommons.org/licenses/by-nc/4.0](https://creativecommons.org/licenses/by-nc/4.0/).

For commercial licensing inquiries, please contact **LatentVerseTech**.
