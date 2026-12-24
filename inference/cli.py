#!/usr/bin/env python3
"""Unified CLI for Versal action inference and Versal-16B image generation.

Defaults to CFG=4.0, flash for Versal-4B/9B and standard for Versal-16B.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .loader import VersalEngine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Released Versal model directory or checkpoint.")
    parser.add_argument("--base-model-path", type=Path, default=None, help="Optional base model dir for raw checkpoints.")
    parser.add_argument("--model-name", choices=["versal4b", "versal9b", "versal16b"], default=None)
    parser.add_argument("--task", choices=["image", "action", "vqa"], required=True)
    parser.add_argument("--image", type=Path, required=True, help="Primary camera image.")
    parser.add_argument("--right-wrist", type=Path, default=None, help="Optional right wrist camera image.")
    parser.add_argument("--left-wrist", type=Path, default=None, help="Optional left wrist camera image.")
    parser.add_argument("--subtask-start", type=Path, default=None, help="Optional subtask start frame (defaults to --image).")
    parser.add_argument("--prompt", type=str, required=True, help="Task instruction or question.")
    parser.add_argument("--cfg", type=float, default=4.0, help="Text CFG scale (default: 4.0).")
    parser.add_argument("--cfg-img", type=float, default=1.0, help="Image CFG scale for versal16b (default: 1.0).")
    parser.add_argument("--steps", type=int, default=None, help="Denoising steps (default: 30 for image, 10 for action).")
    parser.add_argument("--timestep-shift", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--speed", choices=["flash", "standard"], default=None,
                        help="4B/9B action inference: flash (default) or standard.")
    parser.add_argument("--intrinsic", type=str, default=None, help="JSON list of 4 normalized intrinsics [fx/W,fy/H,2*cx/W-1,2*cy/H-1].")
    parser.add_argument("--wrist-calibration", type=Path, help="JSON file with wrist_extrinsic and wrist_intrinsic keyed by right and left.")
    parser.add_argument("--proprio", type=str, default=None, help="JSON list of 20 proprio values.")
    parser.add_argument("--output", type=Path, default=None, help="Output PNG (image) or JSON/NPY (action).")
    args = parser.parse_args()

    engine = VersalEngine(
        args.model_dir,
        device=args.device,
        speed_mode=args.speed,
        base_model_path=args.base_model_path,
        model_name=args.model_name,
    )
    top = Image.open(args.image).convert("RGB")
    right = Image.open(args.right_wrist).convert("RGB") if args.right_wrist else None
    left = Image.open(args.left_wrist).convert("RGB") if args.left_wrist else None
    start = Image.open(args.subtask_start).convert("RGB") if args.subtask_start else top

    if args.task == "image":
        res = engine.generate_image(
            images={"vit_1": top, "vit_2": right, "vit_3": left, "current_image_vae": start},
            prompt=args.prompt,
            cfg_text_scale=args.cfg,
            cfg_img_scale=args.cfg_img,
            num_timesteps=args.steps if args.steps is not None else 30,
            timestep_shift=args.timestep_shift,
            seed=args.seed,
        )
        out_path = args.output or Path("versal16b_output.png")
        res["image"].save(out_path)
        print(json.dumps({
            "task": "image",
            "model_name": res["model_name"],
            "output": str(out_path.resolve()),
            "latency_ms": res["latency_ms"],
            "cfg_text_scale": res["cfg_text_scale"],
            "cfg_img_scale": res["cfg_img_scale"],
            "num_timesteps": res["num_timesteps"],
        }, indent=2))
    elif args.task == "action":
        intrinsic = json.loads(args.intrinsic) if args.intrinsic else [0.8, 0.8, 0.0, 0.0]
        proprio = json.loads(args.proprio) if args.proprio else [0.0] * 20
        images = {
            "vit_0": start,
            "vit_1": top,
            "vit_2": right,
            "vit_3": left,
            "current_image_vae": start,
        }
        calibration = {}
        if args.wrist_calibration is not None:
            calibration = json.loads(args.wrist_calibration.read_text(encoding="utf-8"))
            if not isinstance(calibration, dict) or not set(calibration) <= {"wrist_extrinsic", "wrist_intrinsic"}:
                parser.error("--wrist-calibration expects wrist_extrinsic and/or wrist_intrinsic.")
        res = engine.predict_action(
            **calibration,
            images=images,
            prompt=args.prompt,
            intrinsic=intrinsic,
            proprio=proprio,
            cfg_text_scale=args.cfg,
            num_timesteps=args.steps if args.steps is not None else 10,
            timestep_shift=args.timestep_shift,
            seed=args.seed,
        )
        if args.output:
            if args.output.suffix == ".npy":
                np.save(args.output, res["actions_normalized"])
            else:
                args.output.write_text(
                    json.dumps({**res, "actions_normalized": res["actions_normalized"].tolist()}, indent=2),
                    encoding="utf-8",
                )
        print(json.dumps({
            "task": "action",
            "model_name": res["model_name"],
            "shape": res["shape"],
            "speed_mode": res["speed_mode"],
            "latency_ms": res["latency_ms"],
            "cfg_text_scale": res["cfg_text_scale"],
            "num_timesteps": res["num_timesteps"],
            "first_step_preview": np.round(res["actions_normalized"][0, :10], 4).tolist(),
        }, indent=2))
    else:
        imgs = [img for img in (top, right, left) if img is not None]
        res = engine.generate_text(images=imgs, prompt=args.prompt)
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
