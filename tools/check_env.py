#!/usr/bin/env python3
"""Verify that the local environment satisfies Versal's speed & reproducibility requirements."""

from __future__ import annotations

import importlib
import importlib.metadata as md
import platform
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


REQUIRED_PACKAGES = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("triton", "triton"),
    ("flash_attn", "flash-attn"),
    ("transformers", "transformers"),
    ("accelerate", "accelerate"),
    ("safetensors", "safetensors"),
    ("lance", "pylance"),
    ("pyarrow", "pyarrow"),
    ("av", "av"),
    ("einops", "einops"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("PIL", "pillow"),
    ("yaml", "PyYAML"),
    ("jinja2", "Jinja2"),
]


def main() -> int:
    print(f"Python:   {sys.version.split()[0]} ({platform.platform()})")
    failures = []

    for mod_name, dist_name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(mod_name)
            ver = md.version(dist_name)
            print(f"  [OK] {dist_name}=={ver}")
        except Exception as exc:
            print(f"  [FAIL] {dist_name} ({mod_name}): {exc}")
            failures.append(dist_name)

    try:
        import torch
        print(f"PyTorch:  {torch.__version__} | CUDA: {torch.version.cuda} | cuDNN: {torch.backends.cudnn.version()}")
        if not torch.cuda.is_available():
            print("  [WARN] CUDA not available — CUDA graphs & FlashAttention require an NVIDIA GPU.")
        else:
            count = torch.cuda.device_count()
            for idx in range(count):
                props = torch.cuda.get_device_properties(idx)
                print(f"  [GPU {idx}] {props.name} | {props.total_memory / (1024**3):.1f} GiB | CC {props.major}.{props.minor}")
            if not torch.cuda.is_bf16_supported():
                print("  [FAIL] GPU does not support native bfloat16.")
                failures.append("bf16")
            # Quick flash_attn_varlen_func + Triton smoke check.
            from flash_attn import flash_attn_varlen_func  # noqa: F401
            from modeling.uam_qwen35.partition_scatter import scatter_partition  # noqa: F401
            print("  [OK] FlashAttention-2 varlen & Triton partition scatter kernels import cleanly.")
            from inference.flash import runtime_issue

            issue = runtime_issue(torch.device("cuda"))
            if issue:
                print(f"  [INFO] 4B/9B Flash unavailable ({issue}). Using Standard.")
            else:
                print("  [OK] 4B/9B Flash prerequisites found. Check speed_mode on your first prediction.")
            for opt_mod, opt_name in (("causal_conv1d", "causal-conv1d"), ("fla", "fla")):
                try:
                    importlib.import_module(opt_mod)
                    print(f"  [OK] {opt_name} import succeeded.")
                except ImportError:
                    print(f"  [INFO] {opt_name} not installed (optional; install for peak versal4b/9b GDN training speed; fallback active).")
    except Exception as exc:
        print(f"  [FAIL] CUDA/kernel check failed: {exc}")
        failures.append("cuda_kernels")

    if failures:
        print(f"\nEnvironment check FAILED ({len(failures)} issue(s)): {', '.join(failures)}")
        return 1
    print("\nRequired package checks passed. Review the device and optional kernel messages above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
