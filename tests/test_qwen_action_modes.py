"""Offline routing, graph identity and legacy compatibility for the Qwen action API."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from inference import VersalEngine
from inference.flash import layout, temporarily_disabled, use_vision_flash
from inference.flash.core import Recipe
from inference.loader import VERSAL_VLA_ACTION_SEQUENCE


@pytest.mark.parametrize(
    "name, scale, expected",
    [
        ("versal4b", 1.0, True),
        ("versal4b", 1.01, False),
        ("versal4b", 4.0, False),
        ("versal9b", 1.0, True),
        ("versal9b", 4.0, True),
    ],
)
def test_vision_backend_is_request_local(name, scale, expected):
    assert use_vision_flash(name, scale) is expected


def test_mode_validation_precedes_checkpoint_loading():
    with pytest.raises(ValueError, match="speed_mode"):
        VersalEngine("unused", speed_mode="fullgraph")


def test_distinct_graph_keys():
    assert (
        len(
            {
                Recipe(False, True, True),
                Recipe(True, False, True),
                Recipe(True, True, True),
                Recipe(True, False, False),
            }
        )
        == 4
    )


def test_restore_on_capture_failure():
    obj = SimpleNamespace(use_sdpa=True, enabled=False)
    with pytest.raises(RuntimeError):
        with temporarily_disabled([(obj, "use_sdpa"), (obj, "enabled")]):
            assert not obj.use_sdpa and not obj.enabled
            raise RuntimeError
    assert obj.use_sdpa and not obj.enabled


def sample():
    ns = SimpleNamespace
    core = ns(layers=range(32), embed_tokens=ns(weight=torch.ones(1, dtype=torch.bfloat16)))
    model = ns(
        training=False,
        config=ns(),
        action_hidden_size=1024,
        action_adaln=True,
        language_model=ns(model=core),
        act2llm=ns(in_features=38),
        proprio2llm=ns(in_features=20),
        use_wrist_extrinsic=True,
        use_wrist_intrinsic=True,
    )
    transform = ns(
        stride=32,
        normalize_transform=ns(mean=[0.5] * 3, std=[0.5] * 3),
        resize_transform=ns(interpolation=ns(name="BICUBIC"), _aligned_size=lambda w, h: (w, h)),
    )
    model.config.timestep_shift = 1.0
    runner = ns(model=model, use_intrinsic=True, use_proprio=True, vit_transform=transform)
    item = dict(
        images_by_name={f"vit_{i}": Image.new("RGB", (288, 224)) for i in range(4)},
        sequence_config=VERSAL_VLA_ACTION_SEQUENCE,
        action_shape=(50, 38),
        num_timesteps=10,
        cfg_text_scale=4.0,
        cfg_interval=(0.0, 1.0),
        cfg_renorm_type="text_channel",
        cfg_renorm_min=0.0,
        timestep_shift=1.0,
        wrist_extrinsic=None,
        wrist_intrinsic=None,
        action_dim_mask=None,
    )
    return runner, item


def test_optional_inputs_are_not_fabricated():
    runner, item = sample()
    assert layout(runner, item) == ((7, 9), (288, 224))
    assert item["wrist_extrinsic"] is None and item["wrist_intrinsic"] is None
    item["wrist_extrinsic"] = {"right": np.ones(9), "left": np.ones(9)}
    assert layout(runner, item) is None
    item["wrist_intrinsic"] = {"right": np.ones(4), "left": np.ones(4)}
    assert layout(runner, item) == ((7, 9), (288, 224))
    item["images_by_name"]["vit_2"] = None
    assert layout(runner, item) is None


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(num_timesteps=12),
        dict(cfg_interval=(0.0, 0.5)),
        dict(cfg_renorm_min=0.2),
        dict(timestep_shift=2.0),
        dict(action_dim_mask=np.zeros(38)),
        dict(action_dim_mask=np.ones(39)),
        dict(action_shape=(25, 38)),
    ],
)
def test_nonstandard_inputs_keep_standard_sampler(kwargs):
    runner, item = sample()
    assert layout(runner, dict(item, **kwargs)) is None


@pytest.mark.parametrize("mode,expected", [(None, "flash"), ("flash", "flash"), ("standard", "standard")])
def test_action_cli_modes(monkeypatch, tmp_path, mode, expected):
    from inference import cli

    path = tmp_path / "frame.png"
    Image.new("RGB", (32, 32)).save(path)

    class Demo:
        family = "uam_qwen35"

        def __init__(self, model_dir, **kw):
            assert kw["speed_mode"] == mode

        def predict_action(self, **kw):
            assert list(kw["images"])[:4] == ["vit_0", "vit_1", "vit_2", "vit_3"]
            return dict(
                actions_normalized=np.zeros((50, 38)),
                shape=[50, 38],
                cfg_text_scale=kw["cfg_text_scale"],
                num_timesteps=kw["num_timesteps"],
                model_name="versal4b",
                speed_mode=expected,
                latency_ms=1.0,
            )

    monkeypatch.setattr(cli, "VersalEngine", Demo)
    output = tmp_path / "action.npy"
    argv = [
        "cli",
        "--model-dir",
        "demo",
        "--image",
        str(path),
        "--task",
        "action",
        "--output",
        str(output),
        "--prompt",
        "pick up the block",
    ]
    if mode:
        argv += ["--speed", mode]
    monkeypatch.setattr("sys.argv", argv)
    cli.main()
    assert np.load(output).shape == (50, 38)
