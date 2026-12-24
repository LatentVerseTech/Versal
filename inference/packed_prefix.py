"""Request-local prefill for the released three-view Versal-16B action layout.

Only the dense projections are batched. Each image retains its own attention
span, instruction tokens remain causal, and CFG branches never share suffixes.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from data.data_utils import pil_img2rgb
from modeling.bagelvla.qwen2_navit import (
    BaseNavitOutputWithPast,
    apply_rotary_pos_emb,
    flash_attn_varlen_func,
)


_current = ContextVar("versal_action_prefill", default=None)


def collecting_prefix(prefix):
    request = _current.get()
    if request is not None and request.prefix is prefix and request.collect:
        return request
    return None


def active_request(model):
    request = _current.get()
    if request is not None and request.model is model:
        return request
    return None


def _standard_sequence(sequence, images):
    """Only defer calls whose cache outputs are consumed at action decode."""
    kinds = []
    for item in sequence:
        kind = item["type"]
        if kind == "action":
            break
        if kind == "vit_image":
            if item.get("attention_mode") != "full" or images.get(item["name"]) is None:
                return False
            kinds.append(item["name"])
        elif kind == "text":
            kinds.append("text")
        elif (
            kind == "vae_image" and not item.get("loss") and item.get("condition", True)
        ):
            kinds.append(item.get("vae_type", "clean"))
    return kinds == ["vit_1", "vit_2", "vit_3", "text", "clean", "pure_noise"]


@torch.no_grad()
def _transform(transform, image):
    rgb = pil_img2rgb(image)
    return rgb, transform(rgb)


@contextmanager
def action_prefill(runner, sequence, images, guided, debug, seed):
    from .action_graph import UamPrefixGraph

    model = runner.model
    prefix = next(
        (
            w
            for w in getattr(model, "_robot_fullgraph_wrappers", ())
            if isinstance(w, UamPrefixGraph)
        ),
        None,
    )
    if (
        prefix is None
        or not prefix.enabled
        or model.training
        or torch.is_grad_enabled()
        or model.language_model.model.forward_inference is not prefix
    ):
        yield None
        return
    request = ActionRequest(model, prefix, guided, seed)
    token = _current.set(request)
    try:
        if debug or not _standard_sequence(sequence, images):
            yield request
            return
        # Keep input buffers, futures and posterior parameters request-local.
        # Thread workers do only CPU transforms. No model methods are replaced.
        request.collect = True
        # A top view can feed both encoders. Finish lazy PIL decoding on the
        # caller thread before two transforms read the same file object.
        for image in images.values():
            if hasattr(image, "load"):
                image.load()
        with ThreadPoolExecutor(max_workers=2) as pool:
            for is_vae, transform, names in (
                (False, runner.vit_transform, ("vit_1", "vit_2", "vit_3")),
                (
                    True,
                    runner.vae_transform,
                    ("current_image_vae", "future_image_noise"),
                ),
            ):
                for name in names:
                    image = images.get(name)
                    if image is None:
                        image = next(x for x in images.values() if x is not None)
                    key = (is_vae, id(image))
                    if key not in request.futures:
                        request.futures[key] = pool.submit(_transform, transform, image)
            yield request
    finally:
        _current.reset(token)


class ActionRequest:
    def __init__(self, model, prefix, guided, seed):
        self.model = model
        self.prefix = prefix
        self.core = prefix.core
        self.guided = guided
        self.collect = False
        self.pending = []
        self.futures = {}
        self.previous_image = self.moments = None
        self.generator = (
            None
            if seed is None
            else torch.Generator(device="cpu").manual_seed(int(seed))
        )

    def update_image(self, runner, image, context, **kwargs):
        future = self.futures.get((kwargs["vae"], id(image)))
        if future is None:
            return runner.update_context_image(pil_img2rgb(image), context, **kwargs)
        rgb, tensor = future.result()
        return runner.update_context_image(
            rgb, context, image_transform=lambda _: tensor, **kwargs
        )

    def defer(self, kw):
        self.pending.append(kw)
        return BaseNavitOutputWithPast(
            packed_query_sequence=None, past_key_values=kw["past_key_values"]
        )

    def finish(self):
        if not self.collect:
            return
        self.collect = False
        inputs, self.pending = self.pending, []
        if len(inputs) != (8 if self.guided else 6):
            raise RuntimeError("Incomplete Versal-16B cache prefill")
        ns = tuple(len(x["packed_query_sequence"]) for x in inputs)
        tokens = [x["packed_query_sequence"] for x in inputs]
        positions = [x["packed_query_position_ids"] for x in inputs]
        caches = [inputs[3]["past_key_values"]]
        if self.guided:
            caches.append(inputs[5]["past_key_values"])
        if not self.supported(inputs, ns, tokens, positions, caches):
            # The guidance fork occurred before the deferred ViT calls were
            # materialized. Recreate the shared prefix immediately before text.
            for i, kw in enumerate(inputs):
                if self.guided and i == 3:
                    caches[1].key_cache = dict(caches[0].key_cache)
                    caches[1].value_cache = dict(caches[0].value_cache)
                self.prefix(**kw)
            return

        plans = self.prefix.packed_plans
        key = (ns, tokens[0].device)
        if key not in plans:
            if len(plans) >= 2:
                plans.popitem(last=False)
            plans[key] = self.capture(self.core, ns, tokens, positions, len(caches))
            self.prefix.packed_captures += 1
        plans.move_to_end(key)
        xt, pt, graph, out, _ = plans[key]
        for src, dst in zip(tokens, xt, strict=True):
            dst.copy_(src)
        for src, dst in zip(positions, pt, strict=True):
            dst.copy_(src)
        graph.replay()
        self.prefix.packed_replays += 1
        for cache, (keys, vals) in zip(caches, out, strict=True):
            cache.key_cache = dict(enumerate(keys))
            cache.value_cache = dict(enumerate(vals))

    @staticmethod
    def supported(inputs, ns, tokens, positions, caches):
        # Retain the projection shapes validated for the released BF16 model.
        if (
            ns[:3] != (317,) * 3
            or not 0 < ns[3] <= 256
            or ns[4:] != (254,) * (len(ns) - 4)
        ):
            return False
        if len(caches) == 2 and caches[0] is caches[1]:
            return False
        for i, (kw, t, p, n) in enumerate(
            zip(inputs, tokens, positions, ns, strict=True)
        ):
            branch = (i - 4) % len(caches) if i >= 4 else 0
            if (
                kw["mode"] != ("und" if i < 4 else "gen")
                or kw["is_causal"] != (i == 3)
                or not kw["update_past_key_values"]
                or kw["past_key_values"] is not caches[branch]
                or not t.is_cuda
                or t.dtype != torch.bfloat16
                or t.shape != (n, 3584)
                or p.dtype != torch.long
                or p.shape != (n,)
                or p.device != t.device
                or t.device != tokens[0].device
                or kw["query_lens"].numel() != 1
                or kw["packed_query_indexes"].numel() != n
                or kw["packed_key_value_indexes"].numel()
                != (
                    sum(ns[:i])
                    if i < 4
                    else sum(ns[: 4 - branch]) + sum(ns[4 + branch : i : len(caches)])
                )
                or (
                    i >= 4
                    and (
                        kw["packed_text_indexes"].numel() != 2
                        or kw["packed_vae_token_indexes"].numel() != n - 2
                    )
                )
            ):
                return False
        return True

    @staticmethod
    def capture(core, ns, tokens, positions, branches):
        dev = tokens[0].device
        xt = [t.clone() for t in tokens]
        pt = [t.clone() for t in positions]
        nv = sum(ns[:3])
        nu = nv + ns[3]
        ng = len(ns) - 4
        # Each update sees its own earlier segments, never future images.
        visible = [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3]]
        for j in range(ng):
            b = j % branches
            visible.append(list(range(4 - b)) + list(range(4 + b, 5 + j, branches)))

        def cu(n):
            return torch.tensor([0, n], device=dev, dtype=torch.int32)

        spans = []
        for i, (keys, n) in enumerate(zip(visible, ns, strict=True)):
            k = sum(ns[j] for j in keys)
            spans.append((cu(n), cu(k), n, k, i == 3))

        def cat(xs):
            return torch.cat(xs, dim=0)

        def run():
            # Route START/END through understanding weights, interiors through generation.
            pos = cat(pt)
            cos, sin = core.rotary_emb(xt[0], pos.unsqueeze(0))
            cos, sin = cos[0], sin[0]

            def route(xs):
                u = cat(xs[:4] + [a for t in xs[4:] for a in (t[:1], t[-1:])])
                g = cat([t[1:-1] for t in xs[4:]])
                return u, g

            def interleave(t, g):
                shape = t.shape[1:]
                tags = t.view(ng, 2, *shape)
                return torch.cat(
                    (tags[:, :1], g.view(ng, ns[4] - 2, *shape), tags[:, 1:]), 1
                ).flatten(0, 1)

            # Retain GEMM rows which select the original BF16 reduction order.
            # The 317 and 252 token buckets do not always share a cuBLAS kernel.
            def project(u_op, g_op, x, y, key):
                first = x[:nv]
                a = (
                    u_op(first)
                    if key == "q"
                    else cat([u_op(t) for t in first.split(ns[0])])
                )
                if key == "o":
                    b = u_op(x[nv:nu])
                    c = cat([u_op(t) for t in x[nu:].split(2)])
                    d = cat([a, b, c])
                else:
                    d = cat([a, u_op(x[nv:])])
                return d, cat([g_op(t) for t in y.split(ns[4] - 2)])

            u, g = route(xt)
            result = [([], []) for _ in range(branches)]
            for li, layer in enumerate(core.layers):
                last = li == len(core.layers) - 1
                a = layer.self_attn
                un = layer.input_layernorm(u)
                gn = layer.input_layernorm_moe_gen(g)

                def qk(key):
                    tu, tg = project(
                        getattr(a, key + "_proj"),
                        getattr(a, key + "_proj_moe_gen"),
                        un,
                        gn,
                        key,
                    )
                    tu = tu.view(len(u), -1, a.head_dim)
                    tg = tg.view(len(g), -1, a.head_dim)
                    norm = getattr(a, key + "_norm")
                    xu = norm(tu[:nu])
                    xg = interleave(
                        norm(tu[nu:].float()),
                        getattr(a, key + "_norm_moe_gen")(tg.float()),
                    )
                    return xu, xg

                ku, kg = qk("k")
                qu, qg = (ku, kg) if last else qk("q")
                qu, ku = apply_rotary_pos_emb(
                    qu, ku, cos[:nu], sin[:nu], unsqueeze_dim=1
                )
                qg, kg = apply_rotary_pos_emb(
                    qg, kg, cos[nu:], sin[nu:], unsqueeze_dim=1
                )
                vu, vg = project(a.v_proj, a.v_proj_moe_gen, un, gn, "v")
                v = cat([vu[:nu], interleave(vu[nu:], vg)]).view(
                    -1, a.num_key_value_heads, a.head_dim
                )
                k = cat([ku, kg.bfloat16()])
                if not last:
                    q = cat([qu, qg.bfloat16()]).split(ns)

                def branches_kv(h):
                    splits = h.split(ns)
                    return [
                        cat([splits[j] for j in vis]) for vis in visible[-branches:]
                    ]

                keys, vals = branches_kv(k), branches_kv(v)
                for b in range(branches):
                    result[b][0].append(keys[b])
                    result[b][1].append(vals[b])
                # Only K and V are observable by the next stage on the final layer.
                if last:
                    break
                zs = []
                for i, (cq, ck, n, m, causal) in enumerate(spans):
                    b = 0 if i < 4 else (i - 4) % branches
                    z = flash_attn_varlen_func(
                        q[i], keys[b][:m], vals[b][:m], cq, ck, n, m, causal
                    )
                    zs.append(z.reshape(n, -1))
                zu, zg = route(zs)
                ou, og = project(a.o_proj, a.o_proj_moe_gen, zu, zg, "o")
                u = u + ou
                g = g + og
                un = layer.post_attention_layernorm(u)
                u = u + cat(
                    [layer.mlp(un[:nv]), layer.mlp(un[nv:nu]), layer.mlp(un[nu:])]
                )
                g = g + layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(g))
            return result

        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
        torch.cuda.current_stream(dev).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = run()
        return xt, pt, graph, out, run
