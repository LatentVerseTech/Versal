"""Check input conventions shared by the documentation, CLI and Python API."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from inference import VersalEngine, cli


@pytest.mark.parametrize("explicit", [False, True])
def test_16b_action_cli_vae_frame(monkeypatch, tmp_path, explicit):
    current, start = tmp_path / "current.png", tmp_path / "start.png"
    Image.new("RGB", (16, 16), "red").save(current)
    Image.new("RGB", (16, 16), "blue").save(start)

    def predict_action(**kwargs):
        images = kwargs["images"]
        assert images["vit_1"].getpixel((0, 0)) == (255, 0, 0)
        expected = (0, 0, 255) if explicit else (255, 0, 0)
        assert images["current_image_vae"].getpixel((0, 0)) == expected
        return dict(
            actions_normalized=np.zeros((50, 38)),
            shape=[50, 38],
            speed_mode="standard",
            model_name="versal16b",
            cfg_text_scale=4.0,
            num_timesteps=10,
            latency_ms=0,
        )

    demo = SimpleNamespace(family="bagelvla", predict_action=predict_action)
    monkeypatch.setattr(cli, "VersalEngine", lambda *a, **kw: demo)
    args = [
        "cli",
        "--model-dir",
        "example",
        "--task",
        "action",
        "--prompt",
        "test",
        "--image",
        str(current),
    ]
    if explicit:
        args += ["--subtask-start", str(start)]
    monkeypatch.setattr("sys.argv", args)
    cli.main()


def test_wrist_intrinsics_use_each_cameras_size():
    seen = {}

    def capture(**kwargs):
        seen.update(kwargs)
        return torch.zeros((50, 38))

    engine = object.__new__(VersalEngine)
    engine.config = {"action_sequence": []}
    engine.device = torch.device("cpu")
    engine.model = SimpleNamespace()
    engine.speed_info = {"mode": "standard"}
    engine.model_name = "versal9b"
    engine.family = "uam_qwen35"
    engine.inferencer = SimpleNamespace(interleave_inference_action_sequence=capture)
    engine._flash_actions = None
    k = [[200, 0, 160], [0, 180, 120], [0, 0, 1]]
    args = dict(
        images={
            "vit_1": Image.new("RGB", (640, 480)),
            "vit_2": Image.new("RGB", (320, 240)),
        },
        prompt="test",
        intrinsic=[0.8, 0.8, 0, 0],
        proprio=[0.0] * 20,
    )
    engine.predict_action(
        **args, wrist_intrinsic={"right": k, "left": {"K": k, "image_size": (400, 300)}}
    )
    np.testing.assert_allclose(seen["wrist_intrinsic"]["right"], [0.625, 0.75, 0, 0])
    np.testing.assert_allclose(seen["wrist_intrinsic"]["left"], [0.5, 0.6, -0.2, -0.2])
    engine.predict_action(**args, wrist_intrinsic={"right": [0.7, 0.65, 0, 0]})
    np.testing.assert_allclose(seen["wrist_intrinsic"]["right"], [0.7, 0.65, 0, 0])
    with pytest.raises(ValueError, match="left wrist"):
        engine.predict_action(**args, wrist_intrinsic={"left": k})
