"""Inference speed optimizations (CUDA graphs, fused norms, dense ACT decoder)."""

from __future__ import annotations

from contextlib import contextmanager
import os


def configure(model, *, family: str, vae=None, mode: str = "fullgraph") -> dict:
    """Configure instance-local inference speedups for versal4b/9b/16b."""
    if mode not in {"baseline", "safe", "kernels", "fullgraph"}:
        raise ValueError(f"Unknown speed mode: {mode!r}")

    from .inference_kernels import configure as configure_kernels
    from .act_decoder import configure as configure_act_decoder

    fused = configure_kernels(model, mode == "fullgraph")
    dense_act = configure_act_decoder(model, mode == "fullgraph")
    configure_fullgraph(model, family=family, vae=vae, enabled=(mode == "fullgraph"))

    if family == "uam_qwen35":
        from modeling.uam_qwen35.speed import configure_speed

        use_kernels = mode == "kernels" or (
            mode == "fullgraph"
            and os.environ.get("UAM_QWEN35_FULLGRAPH_KERNELS", "1") == "1"
        )
        configure_speed(model, "kernels" if use_kernels else "inference")
        return {
            "family": family,
            "mode": mode,
            "attention": "sdpa/flash" if use_kernels else "baseline",
            "fused_inference_kernels": fused,
            "full_sampler_graph": mode == "fullgraph",
            "prefix_graph": mode == "fullgraph",
            "vision_graph": mode == "fullgraph",
        }

    model.language_model.model.fast_inference_layout = mode != "baseline"
    return {
        "family": family,
        "mode": mode,
        "shared_attention_layout": mode != "baseline",
        "dense_act_inference": dense_act,
        "fused_inference_kernels": fused,
        "full_sampler_graph": mode == "fullgraph",
        "prefix_graph": mode == "fullgraph",
    }


def configure_fullgraph(model, *, family: str, vae=None, enabled: bool = True) -> None:
    wrappers = getattr(model, "_robot_fullgraph_wrappers", None)
    if wrappers is None and enabled:
        from .action_graph import (
            ActionGraph,
            QwenPrefixGraph,
            QwenVisionGraph,
            UamPrefixGraph,
            TensorModuleGraph,
            VaeContextGraph,
        )

        if family not in ("bagelvla", "uam_qwen35"):
            raise ValueError(f"Unsupported model family for fullgraph: {family!r}")
        devices = {p.device for p in model.parameters()}
        if len(devices) != 1 or next(iter(devices)).type != "cuda":
            raise ValueError("Full graph requires the complete model on one CUDA device")

        action = ActionGraph(model, family)
        model.generate_action_upvla_vpp = action
        core = model.language_model.model
        if family == "uam_qwen35":
            prefix = QwenPrefixGraph(core)
            core._forward_all_und_official = prefix
            vision = QwenVisionGraph(model.vit_model.vision_model)
            model.vit_model.vision_model.forward = vision
            wrappers = [action, prefix, vision]
        else:
            prefix = UamPrefixGraph(core)
            core.forward_inference = prefix
            vision = TensorModuleGraph(model.vit_model)
            model.vit_model.forward = vision
            wrappers = [action, prefix, vision]
            if vae is not None:
                vae_graph = VaeContextGraph(model, vae)
                model.forward_cache_update_vae = vae_graph
                wrappers.append(vae_graph)
        model._robot_fullgraph_wrappers = wrappers

    for wrapper in wrappers or []:
        wrapper.enabled = enabled
        if not enabled:
            if hasattr(wrapper, "entry"):
                wrapper.entry = None
            if hasattr(wrapper, "entries"):
                wrapper.entries.clear()
            if hasattr(wrapper, "packed_plans"):
                wrapper.packed_plans.clear()
            if hasattr(wrapper, "graph"):
                wrapper.graph.entry = None


@contextmanager
def task_graph_scope(model, task: str):
    """Enable the exact CUDA-graph subset valid for ``act``, ``wm`` or ``vqa``."""
    wrappers = getattr(model, "_robot_fullgraph_wrappers", None) or []
    if not wrappers:
        yield
        return
    previous = [w.enabled for w in wrappers]
    for wrapper in wrappers:
        name = type(wrapper).__name__
        if task == "vqa":
            wrapper.enabled = name in ("TensorModuleGraph", "QwenVisionGraph")
        elif task == "wm":
            # Keep WM prefix/ViT graphs; keep VAE context eager for exact image fidelity.
            wrapper.enabled = name != "VaeContextGraph"
        elif task == "act":
            wrapper.enabled = True
        else:
            raise ValueError(f"Unknown inference task: {task!r}")
    try:
        yield
    finally:
        for wrapper, enabled in zip(wrappers, previous, strict=True):
            wrapper.enabled = enabled
