"""Flash action backend. Standard remains independently selectable."""

from contextlib import contextmanager
from importlib import metadata
import os
import shutil
import subprocess
import threading
import warnings

import numpy as np
import torch

from .extensions import cuda_home


def use_vision_flash(model_name, scale):
    return not (model_name == "versal4b" and scale > 1.0)


def runtime_issue(device):
    if not (torch.version.cuda or "").startswith("13."):
        return "requires CUDA 13"
    if torch.cuda.get_device_capability(device) < (8, 0):
        return "requires BF16 CUDA hardware"
    if not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph"):
        return "requires torch.cuda.CUDAGraph.raw_cuda_graph"
    if not (cuda_home() / "bin/nvcc").is_file() or not shutil.which(os.getenv("CXX", "c++")):
        return "requires nvcc and a C++17 compiler"
    try:
        if metadata.version("fla-core") != "0.5.2":
            return "requires fla-core==0.5.2"
    except metadata.PackageNotFoundError:
        return "install fla-core==0.5.2"
    return None


def layout(runner, item):
    """Return supported grid and input size without changing any optional token."""
    model = runner.model
    if (
        model.training
        or model.action_hidden_size != 1024
        or not model.action_adaln
        or len(model.language_model.model.layers) != 32
        or model.language_model.model.embed_tokens.weight.dtype != torch.bfloat16
        or (model.act2llm.in_features, model.proprio2llm.in_features) != (38, 20)
        or not model.use_wrist_extrinsic
        or not model.use_wrist_intrinsic
        or not runner.use_intrinsic
        or not runner.use_proprio
        or getattr(model.config, "rtc_training_max_delay", 0)
    ):
        return None
    if (
        item["action_shape"] != (50, 38)
        or item["num_timesteps"] != 10
        or not np.isfinite(item["cfg_text_scale"])
        or tuple(item["cfg_interval"]) != (0.0, 1.0)
        or item["cfg_renorm_type"] != "text_channel"
        or item["cfg_renorm_min"] != 0.0
        or item["timestep_shift"] != model.config.timestep_shift
    ):
        return None
    seq = item["sequence_config"]
    if (
        [x.get("type") for x in seq]
        != ["vit_image"] * 4
        + ["text", "intrinsic"]
        + ["wrist_extrinsic"] * 2
        + ["wrist_intrinsic"] * 2
        + ["proprio", "action"]
        or [x.get("attention_mode") for x in seq] != ["full"] * 4 + ["causal"] + ["full"] * 7
        or [x.get("side") for x in seq[6:10]] != ["right", "left"] * 2
        or "rtc_time" in seq[4]
    ):
        return None
    calibrated = any(item[field] for field in ("wrist_extrinsic", "wrist_intrinsic"))
    for field, width in (("wrist_extrinsic", 9), ("wrist_intrinsic", 4)) if calibrated else ():
        for side in ("right", "left"):
            if np.shape((item[field] or {}).get(side)) != (width,):
                return None
    mask = item["action_dim_mask"]
    if mask is not None:
        if torch.is_tensor(mask) and mask.is_cuda:
            return None
        m = np.asarray(mask)
        if m.shape != (38,) or not ((m == 0) | (m == 1)).all() or not m.any():
            return None
    tr = runner.vit_transform
    resize = getattr(tr.resize_transform, "_aligned_size", None)
    if (
        not resize
        or tr.stride != 32
        or tuple(tr.normalize_transform.mean) != (0.5,) * 3
        or tuple(tr.normalize_transform.std) != (0.5,) * 3
        or tr.resize_transform.interpolation.name != "BICUBIC"
    ):
        return None
    shapes = set()
    sources = set()
    for j, field in enumerate(seq[:4]):
        name = f"vit_{j}"
        im = item["images_by_name"].get(name)
        if field["name"] != name or im is None or im.mode != "RGB" or "transparency" in im.info:
            return None
        shapes.add(tuple(resize(*im.size)))
        sources.add(im.size)
    if len(shapes) != 1:
        return None
    width, height = shapes.pop()
    return (height // 32, width // 32), sources.pop() if len(sources) == 1 else None


@contextmanager
def temporarily_disabled(switches):
    saved = []
    try:
        for obj, flag in switches:
            if getattr(obj, flag, False):
                saved.append((obj, flag))
                setattr(obj, flag, False)
        yield
    finally:
        for obj, flag in saved:
            setattr(obj, flag, True)


class FlashActions:
    """Own per-model plans, leaving Standard weights, VQA and other instances intact."""

    def __init__(self, runner, name):
        self.runner = runner
        self.name = name
        self.device = runner.model.language_model.device
        self.engine = None
        self.lock = threading.RLock()
        self.issue = runtime_issue(self.device)
        self.last_backend = None
        self.last_reason = None
        self.warned = set()

    def capture_scope(self):
        # The plan captures its own native prefix and action graphs. Nesting
        # the compatibility graphs would freeze their original input buffers.
        switches = [(w, "enabled") for w in self.runner.model._robot_fullgraph_wrappers]
        switches.extend(
            (m, k)
            for m in self.runner.model.modules()
            for k in ("use_sdpa", "_robot_fused_enabled")
            if getattr(m, k, False)
        )
        return temporarily_disabled(switches)

    def fallback(self, item, reason):
        self.last_backend = "standard"
        self.last_reason = reason
        if reason not in self.warned:
            warnings.warn(f"Versal Flash is using Standard for this input ({reason}).", stacklevel=3)
            self.warned.add(reason)
        switches = []
        if not use_vision_flash(self.name, item["cfg_text_scale"]):
            tower = self.runner.model.vit_model.vision_model
            switches = [(block.attn, "use_flash") for block in tower.blocks]
            switches.extend(
                (w, "enabled")
                for w in self.runner.model._robot_fullgraph_wrappers
                if getattr(w, "module", None) is tower
            )
        with temporarily_disabled(switches):
            return self.runner.interleave_inference_action_sequence(**item)

    @torch.inference_mode()
    def __call__(self, **item):
        with self.lock, torch.cuda.device(self.device):
            if self.issue:
                return self.fallback(item, self.issue)
            shape = layout(self.runner, item)
            if shape is None:
                return self.fallback(item, "unsupported input layout or sampling settings")
            from .core import Recipe
            from .engine import Engine

            scale = item["cfg_text_scale"]
            recipe = Recipe(scale > 1.0, use_vision_flash(self.name, scale), bool(item["wrist_extrinsic"]))
            if item["action_dim_mask"] is None:
                item["action_dim_mask"] = np.ones(38, dtype=np.float32)
            if item["action_noise"] is None:
                item["action_noise"] = torch.randn((50, 38), device="cpu", dtype=torch.float32)
            if self.engine is None:
                # Build before capture so a missing compiler/header cannot leave a
                # partially initialized graph. Never retry a failed CUDA execution.
                from .extensions import build

                try:
                    for name in ("native.cu", "dot.cu", "lt.cpp"):
                        build(name)
                except (OSError, subprocess.CalledProcessError) as exc:
                    self.issue = f"CUDA extension build failed: {exc}"
                    return self.fallback(item, self.issue)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if self.engine is None:
                    self.engine = Engine(self.runner)
                output = self.engine.predict(item, recipe, *shape, self.capture_scope)
            self.last_backend = "flash"
            self.last_reason = None
            return output

    def close(self):
        if self.engine is not None:
            self.engine.close()
            self.engine = None
