"""BF16 inference for the image-first, numeric, dense UAM Qwen3.5 profile."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import exact, kernels as ops


@dataclass
class Linear:
    """BF16 projection. Concatenation is along output channels only."""

    weight: torch.Tensor
    tuner: object = None

    def __call__(self, x):
        if self.tuner is not None:
            return self.tuner(x, self.weight)
        return F.linear(x, self.weight)


@dataclass(frozen=True)
class Recipe:
    """Attention choices are part of a captured plan, never shared across modes."""

    guided: bool
    vision_flash: bool
    calibrated: bool


class Projections:
    """Share a separate workspace for the independent gates and K/V.

    This only affects construction of a multi-stream CUDA graph. Each
    fan-out is joined before the next block can reuse either workspace.
    """

    def __init__(self, tuner):
        self.tuner = tuner
        self.stream = torch.cuda.Stream(device=tuner.scratch.device)
        self.extra = torch.empty_like(tuner.scratch)
        with torch.cuda.stream(self.stream):
            torch.cuda.current_blas_handle()

    def __call__(self, large, small):
        if not torch.cuda.is_current_stream_capturing():
            return large(), small()
        main = torch.cuda.current_stream()
        self.stream.wait_stream(main)
        scratch = self.tuner.scratch
        with torch.cuda.stream(self.stream):
            self.tuner.scratch = self.extra
            try:
                aux = small()
            finally:
                self.tuner.scratch = scratch
        output = large()
        main.wait_stream(self.stream)
        return output, aux

    def deferred(self, fn):
        """Leave a side projection running through the independent GDN work."""
        if not torch.cuda.is_current_stream_capturing():
            return fn()
        self.stream.wait_stream(torch.cuda.current_stream())
        scratch = self.tuner.scratch
        with torch.cuda.stream(self.stream):
            self.tuner.scratch = self.extra
            try:
                return fn()
            finally:
                self.tuner.scratch = scratch

    def end(self):
        if torch.cuda.is_current_stream_capturing():
            torch.cuda.current_stream().wait_stream(self.stream)


def gdn_inputs(expert, x, packed):
    # QKV, output gate, and beta/decay use independent projections.
    late = "late_z" in packed and (
        packed["late_z"] == "und" or x.size(0) * x.size(1) <= 104 * packed["limit"]
    )

    def major():
        if late:
            return packed["split_in"](x), None
        a = packed["in"](x)
        return (a, packed["z"](x)) if "z" in packed else a.split([8192, 4096], -1)

    def gates():
        beta, g = exact.gdn_params(packed["ba"](x), *packed["params"])
        if "side_scan" in packed:
            g = ops.decay_scan(g)
        return beta, g

    (mixed, z), (beta, decay) = packed["fork"](major, gates)
    if late:
        z = packed["fork"].deferred(lambda: packed["split_z"](x))
    return mixed, z.unflatten(-1, (32, 128)), beta, decay


def gdn_output(y, z, packed, norm):
    if "late_z" in packed:
        packed["fork"].end()
    return packed["out"](exact.gated_norm(y, z, norm))


def mlp(x, packed):
    gate, up = packed["ff"](x).chunk(2, -1)
    return packed["down"](exact.silu_mul(gate, up))


def qkv(expert, x, rope, packed):
    qg, kv = packed["fork"](lambda: packed["in"](x), lambda: packed["kv"](x))
    k, v = kv.chunk(2, -1)
    q, k, gate = exact.qk_rope(qg, k, expert, rope, True, packed.get("form", 0))
    return q, k, v.view(*x.shape[:2], 4, 256), gate


def attn_out(y, gate, packed):
    return packed["out"](exact.attention_gate(y, gate, packed.get("form", 0)))


def pack_layer(layer, route, aligned=None, gates=False, late=0):
    m = layer.token_mixer.experts[route]
    f = layer.mlp[route]

    def pack(*args):
        weights = [a.weight for a in args]
        op = Linear(torch.cat(weights) if len(weights) > 1 else weights[0], aligned)
        if aligned:
            aligned.register(op.weight, tuple(weights), route)
        return op

    packed = {"ff": pack(f.gate_proj, f.up_proj), "down": pack(f.down_proj)}
    if layer.block_type == "linear_attention":
        if aligned and route == "und":
            packed.update({"in": pack(m.in_proj_qkv), "z": pack(m.in_proj_z)})
        else:
            packed["in"] = pack(m.in_proj_qkv, m.in_proj_z)
        if late & (1 if route == "act" else 2):
            packed["late_z"] = route
            packed["split_in"] = packed["in"] if route == "und" else pack(m.in_proj_qkv)
            packed["split_z"] = packed["z"] if route == "und" else pack(m.in_proj_z)
        packed.update({"ba": pack(m.in_proj_b, m.in_proj_a), "out": pack(m.out_proj)})
        if gates:
            packed["params"] = (-m.A_log.float().exp(), m.dt_bias.float().contiguous())
    elif aligned:
        if gates:
            packed["direct_gate"] = True
        packed.update({"in": pack(m.q_proj), "kv": pack(m.k_proj, m.v_proj), "out": pack(m.o_proj)})
    else:
        packed.update(
            {
                "in": pack(m.q_proj, m.k_proj, m.v_proj),
                "qkw": torch.stack([m.q_norm.weight, m.k_norm.weight]),
                "out": pack(m.o_proj),
            }
        )
    return packed


class Weights:
    """Shared immutable plans. One instance per loaded inference checkpoint and recipe."""

    def __init__(self, runner):
        model = runner.model
        self.model = model
        self.core = model.language_model.model
        self.dim, self.pro = model.act2llm.in_features, model.proprio2llm.in_features
        self.wrists = bool(getattr(model, "use_wrist_extrinsic", False))
        self.runner = runner
        self.device = model.language_model.device
        # One locked request at a time. Replay completes before the next call.
        # A stage can reuse scratch from a different shape of the same stage.
        # Give producers and consumers separate pools. Keep outputs and all
        # cross-stage views live, including K/V, recurrent state and step index.
        self.pools = {stage: torch.cuda.graph_pool_handle() for stage in ("vision", "prefix", "init", "step")}
        from .lt import AlignedTuner

        self.tuner = AlignedTuner(self.device, wide=True, columns=True, measured=10)
        self.tuner.direct_tiles = True
        self.tuner.native_merger = True
        self.tuner.vision(model.vit_model.vision_model, 2)
        self.packs = {}
        # The 2560-wide prefix uses the model's own projections, so avoid
        # duplicating those large weights in the packing workspace.
        self.packs["und"] = []
        routes = ("act", "und") if self.core.embed_tokens.weight.size(1) == 4096 else ("act",)
        for route in routes:
            self.packs[route] = [pack_layer(layer, route, self.tuner, True, 3) for layer in self.core.layers]
        fork = Projections(self.tuner)
        for route in self.packs.values():
            for items in route:
                items["fork"] = fork
        for items in self.packs["und"]:
            if "kv" in items:
                items["form"] = 1
        for layer, items in zip(self.core.layers, self.packs["act"]):
            if "late_z" in items:
                items.update(limit=3)
            if "ba" in items:
                items["side_scan"] = True
            if layer.block_type == "linear_attention":
                w = layer.token_mixer.experts["act"].conv1d.weight
                items["conv"] = w.reshape(8192, 4).t().contiguous()
        self.schedule = torch.linspace(1, 0, 11, device=self.device)
        shift = float(model.config.timestep_shift)
        t = self.schedule
        self.schedule = t = shift * t / (1 + (shift - 1) * t)
        self.dt = t[:-1] - t[1:]
        self.pos = model.action_pos_embed(torch.arange(50, device=self.device)).to(torch.bfloat16)
        # Time is identical across the 50 action tokens, both CFG branches, and
        # every request on this fixed Euler grid. Keep M=1 GEMVs, as in kernels.
        mods = [a for layer in self.core.layers for a in (layer.action_attn_adaln, layer.action_mlp_adaln)]
        mods.append(self.core.action_final_adaln)
        self.mods = []
        for timestep in t[:-1]:
            embed = model.action_time_input(timestep.reshape(1))
            self.mods.append(tuple(F.linear(embed, mod.weight, mod.bias).view(-1) for mod in mods))
        self.table = torch.stack([torch.cat(ms) for ms in self.mods])

    def mod_at(self, i):
        if self.table is None or isinstance(i, int):
            return self.mods[i]
        return self.table.index_select(0, i).view(-1).split(3 * self.model.action_hidden_size)


class Graph:
    """A stage owns its output until the next replay, on one execution stream."""

    def __init__(self, fn, stream, keep=False, warmup=None, pool=None):
        parent = torch.cuda.current_stream()
        stream.wait_stream(parent)
        with torch.cuda.stream(stream):
            (warmup or fn)()
            # The first execution warms up lazy cuBLAS/FLA and JIT compilation.
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph(keep_graph=True) if keep else torch.cuda.CUDAGraph()
            self.graph.capture_begin(pool=pool)
            try:
                self.out = fn()
            finally:
                self.graph.capture_end()
            self.graph.replay()
        parent.wait_stream(stream)

    def __call__(self):
        self.graph.replay()
        return self.out
