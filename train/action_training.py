"""Numerical/update rules shared by all UAM action backends."""
import math
import torch
import torch.distributed as dist


def apply_action_defaults(model_args, training_args, argv):
    """Resolve model/training defaults before snapshotting; explicit CLI wins."""
    qwen35 = model_args.model_family == 'uam_qwen35'
    if model_args.action_intermediate_size == 0:
        model_args.action_intermediate_size = 4096 if qwen35 else 3584
    if not qwen35:
        return
    if model_args.action_hidden_size == 0:
        model_args.action_hidden_size = 1024
    explicit = {arg.split('=', 1)[0] for arg in argv if arg.startswith('--')}
    defaults = dict(lr=1e-5, vlm_lr=1e-5, action_lr=1e-4, min_lr=1e-6,
                    lr_scheduler='cosine', warmup_steps=5000, total_steps=200000,
                    save_every=10000)
    for key, value in defaults.items():
        if '--' + key not in explicit:
            setattr(training_args, key, value)


def all_ranks_finite(value):
    flag = torch.isfinite(value.detach()).all().to(dtype=torch.int32)
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        if not flag.is_cuda and torch.cuda.is_available() and dist.get_backend() == "nccl":
            flag = flag.cuda()
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


def cosine_multiplier(step, warmup_steps, total_steps, min_ratio):
    if warmup_steps and step < warmup_steps:
        return max(1e-8, step / warmup_steps)
    progress = min(1.0, max(0.0, (step-warmup_steps) / max(1, total_steps-warmup_steps)))
    return min_ratio + (1-min_ratio) * (1+math.cos(math.pi*progress)) / 2


def validate_action_checkpoint(state_dict):
    if any('act_time_embedder.' in name for name in state_dict):
        raise ValueError("This checkpoint uses the retired action architecture. Start the new ACT from VLM/WM weights, or resume a new action checkpoint.")
