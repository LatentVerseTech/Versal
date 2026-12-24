#!/usr/bin/env python3
"""Interactive HTML web server for Versal (model loading, CFG tuning, Versal-16B image generation).

Zero external web-framework dependencies: uses Python's standard ThreadingHTTPServer.

Example:
    python -m web.server --host 0.0.0.0 --port 7860 --models-root ./checkpoints
    python -m web.server --port 7860 --autoload /path/to/versal16b --device cuda:0
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import threading
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import torch
from PIL import Image

from inference.loader import VersalEngine


STATIC_DIR = Path(__file__).resolve().parent / "static"


def _decode_data_url_image(payload: str | None) -> Image.Image | None:
    if not payload:
        return None
    if "," in payload:
        payload = payload.split(",", 1)[1]
    raw = base64.b64decode(payload)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _encode_image_png_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _list_available_devices() -> list[str]:
    if not torch.cuda.is_available():
        return ["cpu"]
    devices = [f"cuda:{idx}" for idx in range(torch.cuda.device_count())]
    devices.append("cpu")
    return devices


def _discover_models(root: Path | None) -> list[dict[str, Any]]:
    if root is None or not root.exists():
        return []
    found: list[dict[str, Any]] = []
    candidates = [root] + sorted(p for p in root.iterdir() if p.is_dir())
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        if (resolved / "model.safetensors").is_file():
            seen.add(resolved)
            cfg_path = resolved / "versal_config.json"
            model_name = resolved.name
            supports_image_gen = "16b" in model_name.lower()
            if cfg_path.is_file():
                try:
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    model_name = cfg.get("model_name", model_name)
                    supports_image_gen = bool(cfg.get("visual_gen", supports_image_gen))
                except Exception:
                    pass
            found.append(
                {
                    "label": f"{model_name} ({resolved.name})",
                    "model_name": model_name,
                    "path": str(resolved),
                    "supports_image_gen": supports_image_gen,
                }
            )
    return found


class VersalWebState:
    """Thread-safe container managing the active VersalEngine instance."""

    def __init__(self, *, models_root: Path | None = None, default_device: str = "cuda:0"):
        self.models_root = models_root.expanduser().resolve() if models_root else None
        self.default_device = default_device
        self.lock = threading.Lock()
        self.engine: VersalEngine | None = None

    def status(self) -> dict[str, Any]:
        with self.lock:
            engine_status = (
                self.engine.status()
                if self.engine is not None
                else {
                    "loaded": False,
                    "model_name": None,
                    "model_family": None,
                    "model_dir": None,
                    "device": self.default_device,
                    "supports_image_gen": False,
                    "supports_action": False,
                    "default_cfg_text_scale": 4.0,
                    "speed": None,
                    "load_seconds": None,
                    "gpu_memory_allocated_mb": 0.0,
                    "gpu_memory_reserved_mb": 0.0,
                }
            )
        return {
            **engine_status,
            "available_devices": _list_available_devices(),
            "discovered_models": _discover_models(self.models_root),
            "models_root": str(self.models_root) if self.models_root else "",
        }

    def load_model(
        self,
        *,
        model_dir: str,
        device: str | None = None,
        speed_mode: str | None = None,
        base_model_path: str | None = None,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            if self.engine is not None:
                self.engine.unload()
                self.engine = None
            self.engine = VersalEngine(
                model_dir,
                device=device or self.default_device,
                speed_mode=speed_mode,
                base_model_path=base_model_path or None,
                model_name=model_name or None,
            )
            return self.engine.status()

    def unload_model(self) -> dict[str, Any]:
        with self.lock:
            if self.engine is not None:
                self.engine.unload()
                self.engine = None
        return self.status()

    def generate_image(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.engine is None:
                raise RuntimeError("No model is currently loaded. Please load versal16b first.")
            if not self.engine.supports_image_gen:
                raise ValueError(
                    f"Loaded model {self.engine.model_name!r} does not support image generation. "
                    "Please load versal16b."
                )
            vit_1 = _decode_data_url_image(payload.get("primary_image"))
            if vit_1 is None:
                raise ValueError("primary_image is required.")
            vit_2 = _decode_data_url_image(payload.get("right_wrist_image"))
            vit_3 = _decode_data_url_image(payload.get("left_wrist_image"))
            start_img = _decode_data_url_image(payload.get("subtask_start_image")) or vit_1
            prompt = str(payload.get("prompt", "")).strip()
            if not prompt:
                raise ValueError("prompt must be non-empty.")

            cfg_text_scale = float(payload.get("cfg_text_scale", 4.0))
            cfg_img_scale = float(payload.get("cfg_img_scale", 1.0))
            num_timesteps = int(payload.get("num_timesteps", 30))
            timestep_shift = float(payload.get("timestep_shift", 1.0))
            cfg_renorm_type = str(payload.get("cfg_renorm_type", "text_channel"))
            cfg_interval_raw = payload.get("cfg_interval", [0.0, 1.0])
            cfg_interval = (float(cfg_interval_raw[0]), float(cfg_interval_raw[1]))
            seed_raw = payload.get("seed")
            seed = int(seed_raw) if seed_raw not in (None, "") else None

            res = self.engine.generate_image(
                images={
                    "vit_1": vit_1,
                    "vit_2": vit_2,
                    "vit_3": vit_3,
                    "current_image_vae": start_img,
                },
                prompt=prompt,
                cfg_text_scale=cfg_text_scale,
                cfg_img_scale=cfg_img_scale,
                num_timesteps=num_timesteps,
                timestep_shift=timestep_shift,
                cfg_interval=cfg_interval,
                cfg_renorm_type=cfg_renorm_type,
                seed=seed,
            )
            return {
                "ok": True,
                "image": _encode_image_png_data_url(res["image"]),
                "width": res["image"].width,
                "height": res["image"].height,
                "latency_ms": res["latency_ms"],
                "cfg_text_scale": res["cfg_text_scale"],
                "cfg_img_scale": res["cfg_img_scale"],
                "num_timesteps": res["num_timesteps"],
                "timestep_shift": res["timestep_shift"],
                "cfg_renorm_type": cfg_renorm_type,
                "seed": seed,
                "model_name": res["model_name"],
            }

    def predict_action(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.engine is None:
                raise RuntimeError("No model is currently loaded. Please load versal4b/9b/16b first.")
            vit_1 = _decode_data_url_image(payload.get("primary_image"))
            if vit_1 is None:
                raise ValueError("primary_image is required.")
            vit_2 = _decode_data_url_image(payload.get("right_wrist_image"))
            vit_3 = _decode_data_url_image(payload.get("left_wrist_image"))
            start_img = _decode_data_url_image(payload.get("subtask_start_image")) or vit_1
            prompt = str(payload.get("prompt", "")).strip()
            if not prompt:
                raise ValueError("prompt must be non-empty.")

            intrinsic = payload.get("intrinsic") or [0.8, 0.8, 0.0, 0.0]
            proprio = payload.get("proprio") or [0.0] * 20
            cfg_text_scale = float(payload.get("cfg_text_scale", 4.0))
            num_timesteps = int(payload.get("num_timesteps", 10))
            seed_raw = payload.get("seed")
            seed = int(seed_raw) if seed_raw not in (None, "") else None

            res = self.engine.predict_action(
                images={
                    "vit_0": start_img,
                    "vit_1": vit_1,
                    "vit_2": vit_2,
                    "vit_3": vit_3,
                    "current_image_vae": start_img,
                },
                prompt=prompt,
                intrinsic=intrinsic,
                proprio=proprio,
                wrist_extrinsic=payload.get("wrist_extrinsic"),
                wrist_intrinsic=payload.get("wrist_intrinsic"),
                cfg_text_scale=cfg_text_scale,
                num_timesteps=num_timesteps,
                seed=seed,
            )
            arr = res["actions_normalized"]
            return {
                "ok": True,
                "model_name": res["model_name"],
                "shape": res["shape"],
                "speed_mode": res["speed_mode"],
                "latency_ms": res["latency_ms"],
                "cfg_text_scale": res["cfg_text_scale"],
                "num_timesteps": res["num_timesteps"],
                "actions_normalized": arr.tolist(),
                "summary": {
                    "min": round(float(arr.min()), 4),
                    "max": round(float(arr.max()), 4),
                    "mean": round(float(arr.mean()), 4),
                    "std": round(float(arr.std()), 4),
                    "first_step_right_arm": [round(float(x), 4) for x in arr[0, :10]],
                    "first_step_left_arm": [round(float(x), 4) for x in arr[0, 10:20]],
                },
            }


def make_handler(state: VersalWebState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[versal-web] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, data: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                html = (STATIC_DIR / "index.html").read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html)
                return
            if parsed.path == "/api/status":
                self._send_json(state.status())
                return
            self._send_json({"ok": False, "error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                body = self._read_json()
                if parsed.path == "/api/load":
                    model_dir = str(body.get("model_dir", "")).strip()
                    if not model_dir:
                        raise ValueError("model_dir is required.")
                    res = state.load_model(
                        model_dir=model_dir,
                        device=body.get("device"),
                        speed_mode=body.get("speed_mode"),
                        base_model_path=body.get("base_model_path"),
                        model_name=body.get("model_name"),
                    )
                    self._send_json({"ok": True, **res, "discovered_models": _discover_models(state.models_root)})
                    return
                if parsed.path == "/api/unload":
                    self._send_json({"ok": True, **state.unload_model()})
                    return
                if parsed.path == "/api/generate_image":
                    self._send_json(state.generate_image(body))
                    return
                if parsed.path == "/api/predict_action":
                    self._send_json(state.predict_action(body))
                    return
                self._send_json({"ok": False, "error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                    status=HTTPStatus.BAD_REQUEST,
                )

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--models-root", type=Path, default=None, help="Optional directory containing versal4b/9b/16b.")
    parser.add_argument("--autoload", type=Path, default=None, help="Optional model directory to load at startup.")
    parser.add_argument("--base-model-path", type=Path, default=None, help="Optional base model path for raw checkpoint.")
    parser.add_argument("--model-name", choices=["versal4b", "versal9b", "versal16b"], default=None)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--speed", choices=["flash", "standard"], default=None)
    args = parser.parse_args()

    state = VersalWebState(models_root=args.models_root, default_device=args.device)
    if args.autoload is not None:
        print(f"[versal-web] Autoloading {args.autoload} on {args.device} ({args.speed})...", flush=True)
        info = state.load_model(
            model_dir=str(args.autoload),
            device=args.device,
            speed_mode=args.speed,
            base_model_path=str(args.base_model_path) if args.base_model_path else None,
            model_name=args.model_name,
        )
        print(f"[versal-web] Loaded {info['model_name']} in {info['load_seconds']}s", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"[versal-web] Serving Versal Studio at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[versal-web] Shutting down...", flush=True)
    finally:
        state.unload_model()
        server.server_close()


if __name__ == "__main__":
    main()
