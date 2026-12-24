# Versal Environment & Speed Reproducibility Guide

To reproduce Versal's exact numerical outputs **and** training/inference throughput for `versal4b`, `versal9b`, and `versal16b`, follow the verified software and runtime stack below.

## 1. Verified Reference Environment

| Component | Verified Version | Why It Matters for Speed & Reproducibility |
|---|---|---|
| OS | Linux x86_64 (glibc ≥ 2.31) | Required for Triton, FlashAttention-2, and PyLance native wheels |
| Python | `3.10.20` (3.10.x) | Matches tested PyTorch / FlashAttention / PyLance wheels |
| CUDA / cuDNN | `CUDA 13.0` (`cu130`), `cuDNN 9.19` | Tested on NVIDIA Hopper / Blackwell GPUs with native BF16 & TF32 |
| PyTorch | `torch==2.11.0+cu130`, `torchvision==0.26.0+cu130` | Provides `torch.compile` inductor kernels, CUDA graphs, FSDP, fused AdamW |
| Triton | `triton==3.6.0` | Powers custom Triton partition scatter & routed causal conv kernels |
| FlashAttention | `flash-attn==2.8.3` (compiled for exact Torch+CUDA ABI) | Powers `flash_attn_varlen_func` and shared-prefix repeat attention |
| GatedDeltaNet Kernels *(training)* | `causal-conv1d`, `flash-linear-attention` (`fla`) | Powers `UAM_QWEN35_TRAIN_GDN=varlen` & `compact_repeat_gdn` for peak `versal4b`/`versal9b` training speed (automatic Triton/PyTorch fallback if absent) |
| Transformers / Safetensors | `transformers==4.57.1`, `accelerate==1.13.0`, `safetensors==0.4.5` | Exact tokenizer, Qwen2/Qwen3.5 config loading, and streaming BF16 weight loading |
| VerseFlow Data Stack | `pylance==10.0.0`, `pyarrow==25.0.1`, `av==17.1.0` | Zero-copy Lance table scanning + PyAV compressed video decoding |

## 2. Step-by-Step Installation

```bash
conda create -n versal python=3.10 -y
conda activate versal

# 1. Install PyTorch with CUDA 13.0
pip install --index-url https://download.pytorch.org/whl/cu130 \
  torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0

# 2. Install remaining pinned dependencies
pip install -r requirements.txt

# 3. Install FlashAttention-2 compiled against the installed PyTorch & CUDA toolkit
pip install flash-attn==2.8.3 --no-build-isolation

# 4. Flash action inference on Versal-4B and Versal-9B
pip install fla-core==0.5.2
# Optional training kernels for these models. Keep the matching core version.
# pip install causal-conv1d flash-linear-attention fla-core==0.5.2 --no-build-isolation

# 5. Verify environment and speed kernels
python tools/check_env.py
```

> **Note on CUDA 12.x systems**: If your driver uses CUDA 12.4/12.6/12.8 instead of 13.0, install the matching `torch` CUDA wheel and build/install `flash-attn==2.8.3` against that exact Torch/CUDA combination. Run `python tools/check_env.py` to check imports and device support. Confirm the actual action mode in the `speed_mode` field of a prediction.

## 3. Speed-Critical Runtime Flags

All post-training launchers (`scripts/posttrain_versal*.sh`) and the inference engine (`inference/loader.py`) enable these flags by default.

### Action inference

Use `speed_mode="flash"` (default on 4B/9B) or `speed_mode="standard"` (default on 16B). For Flash, use the matching CUDA 13 toolkit, a C++17 compiler and `pip install fla-core==0.5.2`. The build cache is stored under `$XDG_CACHE_HOME/versal/flash` or `$HOME/.cache/versal/flash`.

### Standard inference
- **CUDA Graph Action Sampler (`inference/action_graph.py`)**: Captures the complete Euler denoising loop + batched 2-branch CFG (`inference/cfg_batch.py`) + vision/prefix encoders into bounded CUDA graphs.
- **Fused Inference Kernels (`inference/inference_kernels.py`)**: `torch.compile` RMSNorm / GatedNorm and shared AdaLN time projection across denoising tokens.
- **Dense Combined ACT Decoder (`inference/act_decoder.py`)**: Runs `versal16b` action + condition tokens through a single dense FFN/attention pass.
- **Packed Prefix Encoding (`UAM_QWEN35_PACK_PREFIX=1`)**: Packs all ViT views into one prefix forward pass on `versal4b` / `versal9b`.
- **GPU FP32 FLUX VAE (`versal16b`)**: Runs VAE encode/decode on GPU and skips redundant VAE encoding on `pure_noise` slots.

### Training Speed Stack (Pre-configured in `scripts/posttrain_*.sh`)
- **Versal-4B / Versal-9B**:
  - `UAM_REPEAT_FLASH_ATTENTION=1`, `UAM_QWEN35_TRAIN_KERNELS=batched`, `UAM_QWEN35_TRAIN_GDN=varlen`
  - `UAM_QWEN35_TRAIN_FUSED_NORM=1`, `UAM_QWEN35_TRAIN_ROUTING=1`, `UAM_QWEN35_GVA=1`, `UAM_QWEN35_SCAN_PARTITION=1`
  - `UAM_QWEN35_LOCAL_GDN=1`, `UAM_QWEN35_COMPACT_ADALN=1`, `UAM_QWEN35_DENSE_ADALN=1`, `UAM_QWEN35_FUSED_PARTITION=1`, `UAM_QWEN35_FUSED_SWIGLU=1`
  - `UAM_FSDP_WRAP=root` (single node with multiple GPUs) / `layer` (one GPU or multiple nodes)
- **Versal-16B**:
  - `UAM_REPEAT_FLASH_ATTENTION=1`, `UAM_BAGEL_FUSED_NORM=1`, `UAM_BAGEL_FUSED_SWIGLU=1`, `UAM_BAGEL_FUSED_ROPE=1`
  - `UAM_BAGEL_FUSED_PARTITION=1`, `UAM_BAGEL_PERSISTENT_ROUTES=1`, `UAM_BAGEL_DENSE_ADALN=1`
  - `UAM_FSDP_WRAP=layer`, `UAM_FSDP_LIMIT_ALL_GATHERS=0` (when `ACTION_NOISE_REPEATS=8`)
- **Shared I/O & Memory Stability**:
  - `UAM_FUSED_ADAMW=1`, `UAM_DISABLE_EMA=1`, `UAM_PACK_OWNED_STATE=1`, `UAM_TRAIN_GC_EVERY=1000`
  - `MALLOC_ARENA_MAX=2`, `OMP_NUM_THREADS=1`, `UAM_VIDEO_DECODER_THREADS=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

## 4. GPU Memory Requirements (Approximate)

| Model | Inference (BF16, single GPU) | Post-Training (FSDP, `activation_checkpointing=False`) | Post-Training (FSDP, `activation_checkpointing=True`) |
|---|---|---|---|
| `versal4b` | ~12 GB | 1×80GB+ or 4–8×48GB+ | 1×48GB+ |
| `versal9b` | ~20 GB | 4–8×80GB+ | 2–4×48GB+ |
| `versal16b` | ~38 GB | 8×80GB+ | 4–8×48GB+ |
