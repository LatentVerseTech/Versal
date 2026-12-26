# Versal: Generalizable, Language-Steerable Control Across Every Robot

[![Blog](https://img.shields.io/badge/Blog-Versal_Release-0e5c47.svg)](https://latentversetech.com/blog/versal.html)
[![Technical Report](https://img.shields.io/badge/Technical_Report-PDF-b4533c.svg)](https://latentversetech.com/assets/docs/versal_technical_report.pdf)
[![Versal API](https://img.shields.io/badge/API-Versal-1f6feb.svg)](https://versal.latentversetech.com)
[![VersalScope](https://img.shields.io/badge/Benchmark-VersalScope-2d5b88.svg)](https://github.com/LatentVerseTech/VersalScope)
[![HuggingFace 4B](https://img.shields.io/badge/%F0%9F%A4%97-versal4b-ffd21e.svg)](https://huggingface.co/LatentVerseTech/versal4b)
[![HuggingFace 9B](https://img.shields.io/badge/%F0%9F%A4%97-versal9b-ffd21e.svg)](https://huggingface.co/LatentVerseTech/versal9b)
[![HuggingFace 16B](https://img.shields.io/badge/%F0%9F%A4%97-versal16b-ffd21e.svg)](https://huggingface.co/LatentVerseTech/versal16b)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC_BY--NC_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

**Versal** is a cross-embodiment generalist manipulation model steered by detailed natural language — pre-trained exclusively on **21,446 hours** of cleaned public robot demonstrations (zero proprietary data) in a unified **dual-camera fixed-frame TCP** action space (`38-dim action / 20-dim proprio`, zero robot-specific joint channels). A single checkpoint deploys zero-shot across unseen robots, adapts rapidly to precision tasks, and serves as the high-frequency physical execution layer for agentic robotics.

<p align="center">
  <img src="docs/assets/versal_overview.png" alt="Versal Overview: Language Steerability, Out-of-the-Box Deployment, Agentic Collaboration, and Data-Efficient Adaptation" width="100%" />
</p>

## Highlights

- **Zero-Shot Cross-Embodiment**: **92.7%** on YAM and **52.5%** zero-shot on unseen Tianji (**50.9%**) & LimX (**54.1%**) across 22 real-world tasks (**Versal-9B**, zero post-training).
- **Fine-Grained Language Steerability**: Leads **[VersalScope](https://github.com/LatentVerseTech/VersalScope)** (360 atomic subtasks / 1,800 rollouts) across ARX X5, unseen Franka 2F-85 & Tianji Marvin, and six languages without translation.
- **Few-Shot Precision Adaptation**: **Versal-4B** lifts four contact-rich YAM tasks from **0% → 91.3%** with 10 SFT + 40 DAgger corrections (~14.8 min/task; vs. 53.8% for π₀.₅).
- **Agentic Dual-System & Speed**: Cuts YAM desk-tidying time by **37.0%** with Astra (1.40× faster on RoboDojo) and runs up to **30.40×** faster on RTX PRO 6000 (**58.1 ms / 17.2 Hz** on 4B).

For interactive rollout galleries, real-robot demos, and full methodology, visit the **[Versal Release Blog](https://latentversetech.com/blog/versal.html)** and read the **[Technical Report (PDF)](https://latentversetech.com/assets/docs/versal_technical_report.pdf)**.

## Open-Source Models

All checkpoints are self-contained BF16 releases sharing the compact `50 × 38` action / `20`-dim proprio interface (`CFG = 4.0`). Latency is measured on an **NVIDIA RTX PRO 6000** (10 Euler steps):

| Model | HuggingFace Hub | Backbone & Role | VRAM | Mode | Latency (No CFG / CFG=4) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Versal-4B** | [`LatentVerseTech/versal4b`](https://huggingface.co/LatentVerseTech/versal4b) | Qwen3.5-4B + Action Expert · Fast edge & few-shot adaptation | ~12 GB | Flash | **58.1 ms** (17.2 Hz) / **74.0 ms** (13.5 Hz) |
| **Versal-9B** | [`LatentVerseTech/versal9b`](https://huggingface.co/LatentVerseTech/versal9b) | Qwen3.5-9B + Action Expert · Flagship zero-shot checkpoint | ~20 GB | Flash | **68.9 ms** (14.5 Hz) / **89.2 ms** (11.2 Hz) |
| **Versal-16B** | [`LatentVerseTech/versal16b`](https://huggingface.co/LatentVerseTech/versal16b) | 3-Expert MoT (VLM + FLUX-VAE World Model + Action) · **Future Image Gen** + Action | ~40 GB | Standard | **229.6 ms** (4.35 Hz) / **283.3 ms** (3.53 Hz) |

## Usage & Agent-Ready Skills

Full setup, Web Studio, CLI/Python inference, post-training, and BF16 export instructions are maintained in dedicated guides and **Agent-Ready Skills**:

| Guide / Skill | Scope |
| :--- | :--- |
| **[`docs/USAGE.md`](docs/USAGE.md)** | Full setup, Web Studio, CLI & Python inference (`Flash` / `Standard`), post-training & BF16 export |
| **[`ENVIRONMENT.md`](ENVIRONMENT.md)** | Pinned CUDA, PyTorch, Triton, FlashAttention-2 & `fla-core` stack |
| **[`skills/versal-data-adapter/SKILL.md`](skills/versal-data-adapter/SKILL.md)** | Agent skill: VerseFlow Lance schema, calibration & 38/20 coordinate alignment |
| **[`skills/versal-posttrain/SKILL.md`](skills/versal-posttrain/SKILL.md)** | Agent skill: FSDP post-training with frozen `q01/q99` stats & `CFG=4.0` dropout |
| **[`skills/versal-inference-deploy/SKILL.md`](skills/versal-inference-deploy/SKILL.md)** | Agent skill: Robot deployment, subtask-start frame, pose decoding & Web Studio |
| **[`LatentVerseTech/VersalScope`](https://github.com/LatentVerseTech/VersalScope)** | Simulation benchmark: 360-subtask diagnostic evaluation suite across ARX X5, Franka 2F-85 & Tianji Marvin |

```bash
git clone https://github.com/LatentVerseTech/Versal.git && cd Versal
huggingface-cli download LatentVerseTech/versal9b --local-dir ./checkpoints/versal9b
python -m web.server --host 127.0.0.1 --port 7860 --autoload ./checkpoints/versal9b --device cuda:0
```

> **Hosted API**: Try Versal on **40+ robot embodiments** without self-hosting via the free **[Versal API](https://versal.latentversetech.com)**.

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

## License

Code and model checkpoints (`versal4b`, `versal9b`, `versal16b`) are licensed under **CC BY-NC 4.0** — see [`LICENSE`](LICENSE). For commercial licensing inquiries, please contact **LatentVerseTech**.
