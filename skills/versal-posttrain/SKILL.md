---
name: versal-posttrain
description: Agent-ready post-training alignment contract for Versal (versal4b, versal9b, versal16b). Covers VerseFlow Lance data & subtask segmentation, 38/20 compact action space, q01/q99 statistics transfer vs recomputation, CFG dropout preservation, differential LRs, multi-GPU & single-GPU speed/memory recipes, loss diagnostics, and sanitized BF16 deployment export.
---

# Versal Post-Training Skill

Use this skill whenever an agent is asked to fine-tune / post-train **Versal** (`versal4b`, `versal9b`, or `versal16b`) on custom robot demonstrations, verify training convergence and throughput, and export a deployment-ready checkpoint.

> **Prerequisite**: Before running post-training, prepare your dataset in VerseFlow Lance format following **`skills/versal-data-adapter/SKILL.md`** (or build a synthetic smoke-test dataset with `python tools/build_verse_dataset.py --output /tmp/versal_demo --synthetic`).

---

## 1. End-to-End Agent Workflow

Follow this exact 6-stage pipeline; never skip validation stages:

1. **Verify environment**: `python tools/check_env.py` (confirm PyTorch `2.11.0+cu130`, FlashAttention-2, Triton; for peak `versal4b`/`9b` multi-GPU GDN speed, also verify `causal-conv1d` and `flash-linear-attention`).
2. **Prepare & validate dataset inventory YAML** (based on `configs/datasets/example_dataset.yaml`): bind camera keys, instruction keys, intrinsics, optional wrist calibration, and active EEF/gripper slots.
3. **Check action/proprio dimensions & transfer `q01/q99` statistics**: confirm `38 20` and transfer the pretrained checkpoint's frozen `q01/q99` quantiles (`data.verse.transfer_stats`) — verified with `prepare_unified_stats --check-only`.
4. **Launch converged post-training script**:
   - `versal4b`: `scripts/posttrain_versal4b.sh`
   - `versal9b`: `scripts/posttrain_versal9b.sh`
   - `versal16b`: `scripts/posttrain_versal16b.sh`
5. **Monitor loss & step timing**: check data loading times, finite `act_mse` (and `mse` for `versal16b`) and loss trends across active slots.
6. **Export sanitized BF16 checkpoint & run round-trip inference verification**: use the export and replay commands in §4.

---

## 2. Non-Negotiable Alignment Invariants

### Invariant A — Subtask Segmentation & Temporal Frame Alignment

Both model families rely heavily on `subtask_start` / `subtask_end` frames defined by `episodes.lance["segments"]`:

| Model Family | Base Config YAML | Visual Sequence & Subtask Frames | Action Chunk Boundary |
| :--- | :--- | :--- | :--- |
| **`versal4b` / `versal9b`** | `configs/datasets/posttrain_versal_vla.yaml` | `vit_0` (`subtask_start`, primary cam), `vit_1` (`current`, primary cam), optional `vit_2` (right wrist), optional `vit_3` (left wrist) | Clamped to `end_frame_index` of current subtask (`end_inclusive: true`) |
| **`versal16b`** | `configs/datasets/posttrain_versal16b.yaml` | `vit_1` (`current`), optional `vit_2`/`vit_3`, `current_image_vae` (`subtask_start`, clean), `future_image_target` (`subtask_end`, **WM MSE loss**), `future_image_noise` (`pure_noise` condition) | Clamped to `end_frame_index` of current subtask (`end_inclusive: true`) |

**Critical rules for `segments` in `episodes.lance`**:
- Each segment entry must contain: `segment_index`, `start_frame_index`, `end_frame_index`, and caption fields (`concise_caption` / `detail_caption`, or fallback to episode-level `task`).
- For **single-subtask episodes**, emit one segment covering `[0, length - 1]` so `subtask_start = frame 0` and `subtask_end = frame length - 1`.
- For **multi-subtask episodes**, annotate clean boundaries — especially for **`versal16b`**, because `future_image_target` trains the World Model to predict the visual goal at `subtask_end`!
- Keep `vit_0` (`versal4b`/`9b`) and `current_image_vae` (`versal16b`) mapped automatically to the primary camera (`vit_1`); never break the sequence ordering in the base YAML.

---

### Invariant B — Compact 38/20 Action Space, Representations & Coordinates

**NEVER modify these group-level invariants** in `posttrain_versal_vla.yaml` / `posttrain_versal16b.yaml` when post-training from released Versal weights:
- `total_dim: 38`, `proprio_dim: 20`, `action_horizon: 50`
- `use_tcp_offset: true`, `wrist_camera_relative: true`, `mask_padding_loss: true`
- `representations`: `action` produces both `wrist` (`0..19`) and `camera` (`20..37`); `proprio` uses `camera` (`0..19`) **unnormalized** (`apply_to_proprio=False`).
- `action_sampling_origin`: `previous_action_with_initial_state_v3`

**What you DO customize per dataset in `DATASET_LIST_FILE`** (see `configs/datasets/example_dataset.yaml`):
1. **Only bind active slot keys**:
   - Single-arm robot: bind `right_arm_eef_xyz`, `right_arm_eef_rot6d`, `right_gripper`; leave `left_*` as `key: null`. The dataset automatically builds `action_loss_mask` and `action_dim_mask` so inactive dimensions incur zero loss.
   - Bimanual robot: bind both `right_*` and `left_*`.
2. **Coordinate convention**:
   - `xyz_mat_g` (length 13): `[x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22, gripper]` in **meters**, row-major SO(3) (`det(R) = +1`), gripper in `[0.0, 1.0]`.
   - Either store poses directly in the **primary camera optical frame** (`+X` right, `+Y` down, `+Z` forward), OR store in world/base frame and set `reference_transform_key` to a per-frame 4×4 `T_camera_world` column (`p_cam = E_t @ p_world`).
   - Rot6D encoding (`matrix9_to_rot6d`) uses the **first two ROWS** of `R` (`[r00, r01, r02, r10, r11, r12]`).
3. **TCP offset (`tcp_offset_eef_m`)**:
   - Set per-dataset at the dataset entry top level (e.g. `tcp_offset_eef_m: {right: [0.0, 0.0, 0.13]}`). Do **NOT** put `use_tcp_offset` or `wrist_camera_relative` inside individual dataset entries (the loader rejects dataset-level overrides of group invariants).
4. **Intrinsics & optional wrist calibration**:
   - Primary `intrinsic` (`normalized_pinhole_4d`): requires 3×3 row-major `K` + `image_size: [W, H]` -> encoded as `[fx/W, fy/H, 2*cx/W - 1, 2*cy/H - 1]`.
   - Optional `wrist_extrinsic_{right,left}`: 4×4 `T_camera_tcp` (TCP -> wrist camera optical frame); set `key: null` if unavailable.
   - Note: With `wrist_camera_relative: true`, wrist-frame pose slots (`0..8` and `10..18`) require valid `wrist_extrinsic_{side}` to be supervised; camera-frame pose slots (`20..37`) and shared grippers (`9`, `19`) remain available for active arms without wrist extrinsics. At deployment, use `branch="camera"` if your robot has no wrist extrinsics!
5. **Action frequency (`action_sampling`)**:
   - Set `action_sampling: {mode: none}` to train at the dataset's native `target_fps`, OR `action_sampling: {mode: interpolate, target_fps: 15.0}` to resample actions to a uniform control rate.
   - **Record this exact Hz** — deployment MUST execute chunks at the same frequency!

---

### Invariant C — `q01/q99` Normalization Statistics (Transfer vs Recompute)

> **CRITICAL RULE**: When post-training from a released Versal checkpoint (`versal4b`, `versal9b`, `versal16b`), **ALWAYS reuse the pretrained checkpoint's frozen `q01/q99` quantiles**!

The launchers reuse existing run statistics. For a fresh run they transfer `$MODEL_PATH/action_stats.json` if present and otherwise compute statistics from the dataset. Check the file first to preserve the pretrained scale. Use a new run directory when changing the model or dataset.

Run this example from the repository root in one shell. Use the same checkpoint, inventory and run directory for training. The 4B and 9B models share the VLA configuration. For 16B set `CONFIG=configs/datasets/posttrain_versal16b.yaml` and select its checkpoint and a separate run directory.

```bash
export DATASET_LIST_FILE="$PWD/configs/datasets/my_datasets.yaml"
MODEL_PATH="$PWD/checkpoints/versal9b"
CONFIG=configs/datasets/posttrain_versal_vla.yaml
RUN_DIR="$PWD/outputs/my_task_versal9b"
python -m data.verse.action_dimensions --dataset-config "$CONFIG" --dataset-group verse_posttrain
# Expected output is 38 20
python -m data.verse.transfer_stats \
  --pretrained-stats "$MODEL_PATH/action_stats.json" \
  --dataset-config "$CONFIG" --dataset-group verse_posttrain \
  --output "$RUN_DIR/action_stats.json"
python -m data.verse.prepare_unified_stats \
  --dataset-config "$CONFIG" --dataset-group verse_posttrain \
  --output "$RUN_DIR/action_stats.json" --check-only
```

The check validates an existing cache. If intentionally learning new scales, use `RECOMPUTE_STATS=1` in a fresh run directory and pass the resulting `action_stats.json` to the exporter. Changing quantiles changes the physical meaning of normalized actions.

---

### Invariant D — Architecture, CFG Dropout & Optimizer Hyperparameters

Do **NOT** break these training defaults unless you have a verified reason:

| Setting | `versal4b` / `versal9b` | `versal16b` | Why It Matters |
| :--- | :--- | :--- | :--- |
| `--model_family` | `uam_qwen35` | `bagelvla` | Selects backbone & GDN/MoT layers |
| `--layer_module` | `Qwen35MoTDecoderLayer` | `Qwen2MoTDecoderLayer` | Exact checkpoint parameter layout |
| `--vit_patch_size` | `32` | `14` | Matches ViT patch embeddings |
| `--action_hidden_size` / `--action_intermediate_size` | `1024` / `4096` | `0` / `3584` | Exact dense Action Expert width |
| `--tie_word_embeddings` | `True` | `False` | Strict weight tying match |
| `--visual_gen` | `False` | `True` | Enables FLUX-VAE World Model loss on 16B |
| `--text_cond_dropout_prob` | **`0.1`** | **`0.1`** | Train both text-conditioned and text-free branches for guidance. |
| `--action_flow_sampling` | `beta` | `beta` | Matches pretrained flow-matching noise schedule |
| `--action_noise_repeats` / `--action_repeat_sampling` | `8` / `combined` | `8` / `combined` | Amortizes VLM/vision prefix across 8 action noise draws |
| `--vlm_lr` / `--wm_lr` / `--action_lr` | `1e-5` / — / `1e-4` | `1e-5` / `1e-5` / `1e-4` | Preserves VLM/WM representations while adapting actions fast |
| `--lr_scheduler` / `--min_lr` / `--warmup_steps` | `cosine` / `1e-6` / `500` | `cosine` / `1e-6` / `500` | Stable convergence on small or large post-training sets |

**Weight loading rules (`train/posttrain.py`)**:
- **Starting from a released HF folder** (`MODEL_PATH=/path/to/versal9b`, which contains `versal_config.json` and either `model.safetensors` or `model.safetensors.index.json`): `posttrain.py` auto-detects `versal_config.json` and loads `model.safetensors` as initial weights automatically (`RESUME_FROM` not needed).
- **Resuming a paused post-training run**: keep `AUTO_RESUME=True` pointing to the same `RUN_DIR` (resumes weights + optimizer + scheduler + dataloader state), or use `AUTO_RESUME=False RESUME_FROM=/path/to/ckpt_step RESUME_MODEL_ONLY=True` in a fresh run directory to start a new schedule from those weights.

---

### Invariant E — Throughput, Speed Kernels & Hardware Scaling Recipes

All three launchers (`scripts/posttrain_versal{4b,9b,16b}.sh`) pre-enable the exact production speed stack:
- **Shared kernels**: `UAM_REPEAT_FLASH_ATTENTION=1`, `UAM_FUSED_ADAMW=1`, `UAM_DISABLE_EMA=1`, `UAM_PACK_OWNED_STATE=1`, `UAM_LOG_STEP_TIMING=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **`versal4b` / `versal9b` (`uam_qwen35`)**: `UAM_QWEN35_TRAIN_KERNELS=batched`, `UAM_QWEN35_TRAIN_GDN=varlen`, `UAM_QWEN35_LOCAL_GDN=1`, `UAM_QWEN35_GVA=1`, `UAM_QWEN35_SCAN_PARTITION=1`, `UAM_QWEN35_COMPACT_ADALN=1`, `UAM_QWEN35_DENSE_ADALN=1`, `UAM_QWEN35_FUSED_PARTITION=1`, `UAM_QWEN35_FUSED_SWIGLU=1`, `UAM_QWEN35_TRAIN_FUSED_NORM=1`, `UAM_QWEN35_TRAIN_ROUTING=1`.
  - **Note on `causal-conv1d` & `fla`**: Install both for peak GDN training throughput on `versal4b`/`9b` (see `ENVIRONMENT.md`). If absent, `packed_gated_deltanet_mot.py` automatically falls back to the native routed PyTorch path without crashing.
- **`versal16b` (`bagelvla`)**: `UAM_BAGEL_FUSED_NORM=1`, `UAM_BAGEL_FUSED_SWIGLU=1`, `UAM_BAGEL_FUSED_ROPE=1`, `UAM_BAGEL_FUSED_PARTITION=1`, `UAM_BAGEL_PERSISTENT_ROUTES=1`, `UAM_BAGEL_DENSE_ADALN=1`.
- **Lance & PyAV worker memory stability**: `MALLOC_ARENA_MAX=2`, `UAM_VIDEO_DECODER_THREADS=1`, `UAM_VERSE_BATCH_FRAME_COLUMNS=1`, `UAM_VERSE_LANCE_CACHE_MIB=3072`, `UAM_VERSE_TRIM_EVERY=512`, `UAM_VERSE_RECYCLE_EVERY=2048`.

#### Recommended Launch Commands by Hardware Budget

1. **Production Multi-GPU (Recommended: 8×80/96GB for 4B/9B; 8–16×80/96GB for 16B)**:
   ```bash
   # Single-node 8 GPUs (versal4b or versal9b)
   MODEL_PATH=/path/to/versal9b \
   DATASET_LIST_FILE=/path/to/my_datasets.yaml \
   EXP_NAME=my_task_versal9b \
   TOTAL_STEPS=10000 SAVE_EVERY=2000 \
     bash scripts/posttrain_versal9b.sh

   # Run on both nodes with a shared output directory. Set NODE_RANK to 1 on the second node.
   NNODES=2 NODE_RANK=0 MASTER_ADDR=10.0.0.1 MASTER_PORT=29500 \
   MODEL_PATH=/path/to/versal16b \
   DATASET_LIST_FILE=/path/to/my_datasets.yaml \
   EXP_NAME=my_task_versal16b \
     bash scripts/posttrain_versal16b.sh
   ```

2. **Single-GPU (1×80/96GB) Quick Finetuning / Smoke Verification**:
   - `scripts/posttrain_versal4b.sh` / `scripts/posttrain_versal9b.sh` automatically switch `UAM_FSDP_WRAP=layer` when `NPROC_PER_NODE=1` to avoid monolithic flat-gradient spikes.
   ```bash
   # Versal-4B single-GPU example. Adjust the token budget for available memory.
   CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 \
   MODEL_PATH=/path/to/versal4b \
   DATASET_LIST_FILE=/path/to/my_datasets.yaml \
   ACTIVATION_CHECKPOINTING=True \
   ACTION_NOISE_REPEATS=4 \
   EXPECTED_NUM_TOKENS=2000 MAX_NUM_TOKENS=2600 MAX_NUM_TOKENS_PER_SAMPLE=2600 PREFER_BUFFER_BEFORE=2000 \
   NUM_WORKERS=4 TOTAL_STEPS=2000 SAVE_EVERY=500 \
     bash scripts/posttrain_versal4b.sh

   # Versal-16B memory test with CPU offload. Freezing the language model also freezes its expert layers.
   CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 STAGE_MODEL_ON_GPU=0 \
   MODEL_PATH=/path/to/versal16b \
   DATASET_LIST_FILE=/path/to/my_datasets.yaml \
   ACTIVATION_CHECKPOINTING=True ACTION_NOISE_REPEATS=2 \
   EXPECTED_NUM_TOKENS=2000 MAX_NUM_TOKENS=3000 MAX_NUM_TOKENS_PER_SAMPLE=3000 PREFER_BUFFER_BEFORE=2000 \
   NUM_WORKERS=4 TOTAL_STEPS=2000 SAVE_EVERY=500 \
     bash scripts/posttrain_versal16b.sh --cpu_offload True --freeze_llm True --freeze_vit True
   ```

---

## 3. Monitoring, Diagnostics & Troubleshooting

Check the step log lines (`UAM_LOG_STEP_TIMING=1`):
```text
(step=0000100) Train Loss mse: 0.0262, Train Loss ce: 0.0000, Train Loss act_mse: 0.0077,
Action Slot Loss [right_arm_eef_xyz: 0.0091, right_arm_eef_rot6d: 0.0007, right_gripper: 0.0439, ...],
Train Steps/Sec: ..., Step Timing(ms) [data: 0.4, fwd: ..., bwd: ..., clip: ..., opt: ...]
```

| Symptom | Root Cause | Fix |
| :--- | :--- | :--- |
| `data` timing `> 50 ms` after step 5 | Too few DataLoader workers or slow video codec/disk | Increase `NUM_WORKERS` (8–10), verify `UAM_VIDEO_DECODER_THREADS=1`, keep Lance tables on fast local/PFS storage |
| `act_mse` stays huge (`> 1.0`) or explodes | Units in mm instead of m, non-orthogonal `R`, or wrong `action_stats.json` | Inspect raw `frames.lance` units & `det(R)`; re-run `transfer_stats` from pretrained `MODEL_PATH` |
| `CFG=4.0` ignores prompts after finetuning | `TEXT_COND_DROPOUT_PROB` was set to `0.0` | Keep `TEXT_COND_DROPOUT_PROB=0.1` during post-training |
| Single-arm dataset shows NaN/wrong loss on left arm | Left slots were bound to garbage/zero column instead of `key: null` | Set unused `left_*` slot keys to `null` in `DATASET_LIST_FILE` |
| OOM on step 1 (after step 0 succeeded) | Unsharded AdamW states + `UAM_FSDP_WRAP=root` on 1 GPU | Enable `ACTIVATION_CHECKPOINTING=True`, `UAM_FSDP_WRAP=layer`, reduce `ACTION_NOISE_REPEATS` / `EXPECTED_NUM_TOKENS` |
| `causal_conv1d` / `fla` warning in `check_env.py` | Optional GDN kernels not installed | Install `causal-conv1d` + `flash-linear-attention` for peak 4B/9B training speed (see `ENVIRONMENT.md`) |

---

## 4. Exporting a Deployment-Ready BF16 Release After Post-Training

Once post-training finishes, convert your FSDP training checkpoint into a compact, self-contained BF16 deployment folder (strips optimizer shards, training logs, and dataset inventory metadata):

```bash
python tools/export_checkpoint.py \
  --model-name versal9b \
  --checkpoint outputs/my_task_versal9b/checkpoints/0010000 \
  --base-model /path/to/versal9b \
  --stats outputs/my_task_versal9b/action_stats.json \
  --output releases/my_task_versal9b \
  --dtype bf16
```

Run this four-view smoke test on the exported 9B directory. Check that the printed `speed_mode` is `flash`. Use `--speed standard` to compare on the same inputs. To evaluate predictions, supply measured `--proprio`, `--intrinsic` and any available `--wrist-calibration` as described in the README and `skills/versal-inference-deploy/SKILL.md`.

```bash
python -m inference.cli \
  --model-dir releases/my_task_versal9b \
  --task action --speed flash \
  --subtask-start ./subtask_start.png --image ./top.png \
  --right-wrist ./right_wrist.png --left-wrist ./left_wrist.png \
  --prompt "your task instruction" \
  --cfg 4.0 --steps 10 --seed 42 --output ./replay.npy
```
