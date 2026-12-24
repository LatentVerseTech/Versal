"""Regression checks for the request boundary of Versal-16B action sampling."""

from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from inference.action_graph import UamPrefixGraph, VaeContextGraph
from inference.loader import VERSAL16B_ACTION_SEQUENCE, VERSAL_VLA_ACTION_SEQUENCE
from inference.packed_prefix import (
    ActionRequest,
    _standard_sequence,
    action_prefill,
    active_request,
)
from modeling.bagelvla.qwen2_navit import NaiveCache


def test_only_three_view_bagel_layout_is_deferred():
    images = {f"vit_{i}": object() for i in range(4)}
    assert _standard_sequence(VERSAL16B_ACTION_SEQUENCE, images)
    assert not _standard_sequence(VERSAL_VLA_ACTION_SEQUENCE, images)
    images["vit_2"] = None
    assert not _standard_sequence(VERSAL16B_ACTION_SEQUENCE, images)


@torch.no_grad()
def test_request_cleanup_on_failure():
    core = SimpleNamespace(forward_inference=lambda **kw: None)
    prefix = UamPrefixGraph(core)
    core.forward_inference = prefix
    model = SimpleNamespace(
        training=False,
        language_model=SimpleNamespace(model=core),
        _robot_fullgraph_wrappers=[prefix],
    )
    runner = SimpleNamespace(
        model=model,
        vit_transform=lambda image: image.size,
        vae_transform=lambda image: image.size,
    )
    images = {f"vit_{i}": Image.new("RGB", (8, 8)) for i in (1, 2, 3)}
    with pytest.raises(RuntimeError, match="interrupted"):
        with action_prefill(
            runner, VERSAL16B_ACTION_SEQUENCE, images, True, False, 42
        ) as r:
            assert active_request(model) is r
            assert active_request(object()) is None
            assert r.collect
            raise RuntimeError("interrupted")
    assert active_request(model) is None
    with action_prefill(runner, VERSAL16B_ACTION_SEQUENCE, {}, False, False, 42) as r:
        assert not r.collect and not r.pending and r.moments is None


def test_nonstandard_geometry_forks_before_text():
    class Incremental:
        core = None

        def __call__(self, past_key_values, label, **kwargs):
            cache = past_key_values.key_cache
            cache[0] = (cache[0] or ()) + (label,)

    request = ActionRequest(None, Incremental(), True, None)
    request.collect = True
    cond, uncond = NaiveCache(1), NaiveCache(1)
    for i, cache in enumerate([cond, cond, cond, cond, cond, uncond, cond, uncond]):
        request.defer(
            dict(
                packed_query_sequence=torch.zeros(1, 1),
                packed_query_position_ids=torch.zeros(1),
                past_key_values=cache,
                label=i,
            )
        )
    request.finish()
    assert cond.key_cache[0] == (0, 1, 2, 3, 4, 6)
    assert uncond.key_cache[0] == (0, 1, 2, 5, 7)


def test_posterior_reuse_does_not_reuse_a_sample(monkeypatch):
    import inference.packed_prefix as prefill

    wrapper = object.__new__(VaeContextGraph)
    wrapper.model = object()
    wrapper.enabled = True
    wrapper.reuse_hits = 0
    wrapper.encoder = torch.nn.Identity()
    wrapper.encoder.register_parameter("weight", torch.nn.Parameter(torch.ones(1)))
    wrapper.vae = SimpleNamespace(
        reg=SimpleNamespace(sample=True, chunk_dim=1), scale_factor=1, shift_factor=0
    )
    wrapper.original = lambda vae, image: vae.encode(image)
    wrapper.graph = lambda image: torch.cat([image, torch.zeros_like(image)], dim=1)
    request = ActionRequest(wrapper.model, SimpleNamespace(core=None), True, 42)
    monkeypatch.setattr(prefill, "active_request", lambda model: request)
    image = torch.ones(1, 4, 4, 4)
    a, b = wrapper(None, image), wrapper(None, image.clone())
    assert wrapper.reuse_hits == 1 and not torch.equal(a, b)
    image.add_(1)
    wrapper(None, image)
    assert wrapper.reuse_hits == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("branches", [1, 2])
def test_gate_preserves_bf16_product_rounding(branches):
    from inference.fused_gate import residual

    x, y = torch.randn(2, 56 * branches, 3584, device="cuda", dtype=torch.bfloat16)
    m = torch.randn(1, 3 * 3584, device="cuda", dtype=x.dtype)
    rows = torch.zeros(len(x), dtype=torch.long, device=x.device)
    rows.view(branches, 56)[:, :6] = -1
    expected = x + torch.where(rows[:, None] >= 0, y * m[:, 2 * 3584 :], y)
    actual = residual(x, y, SimpleNamespace(values=m, rowmap=rows))
    assert torch.equal(actual, expected)
