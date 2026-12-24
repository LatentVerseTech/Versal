"""Optional shape-local cuBLASLt tuning on real activations before graph capture."""

import ctypes as c

import torch
from torch.nn.functional import linear


def load():
    from .extensions import build

    target = build("lt.cpp")
    lib = c.CDLL(str(target))
    ptr = c.c_void_p
    lib.prepare_lt.argtypes = [c.c_int, c.c_int, c.c_int, c.c_size_t, c.POINTER(c.c_int)]
    lib.prepare_lt.restype = ptr
    ip = c.POINTER(c.c_int)
    lib.prepare_like.argtypes = [c.c_int] * 5 + [c.c_size_t, c.c_int, c.c_int, ip, ip]
    lib.prepare_like.restype = ptr
    lib.prepare_hint.argtypes = [c.c_int] * 3 + [c.c_size_t, c.c_int, ip, c.c_int, c.c_int, c.c_int]
    lib.prepare_hint.restype = ptr
    lib.describe_lt.argtypes = [ptr, c.c_int, ip]
    lib.describe_lt.restype = None
    lib.describe_extra.argtypes = [ptr, c.c_int, ip]
    lib.describe_extra.restype = None
    lib.run_lt.argtypes = [ptr, c.c_int, ptr, ptr, ptr, ptr, ptr]
    lib.run_lt.restype = c.c_int
    lib.bias_lt.argtypes = lib.run_lt.argtypes + [ptr]
    lib.bias_lt.restype = c.c_int
    lib.release_lt.argtypes = [ptr]
    lib.release_lt.restype = None
    return lib


def elapsed_us(fn):
    # Replaying the candidates removes Python / ctypes overhead. Rotate weights
    # across layer instances so the benchmark does not consist of one hot GEMM.
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin()
    try:
        fn()
    finally:
        graph.capture_end()
    graph.replay()
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(5):
        graph.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 200.0


class AlignedTuner:
    """Reuse a weight read across rows with the same native split-K scheme.

    Different images, prompt tokens and action branches are separate reference
    GEMMs. Wider channel concatenation is allowed only when the original
    reduction order is reproduced. Plans and scratch belong to this engine.
    """

    def __init__(self, device, wide=False, custom=False, columns=False, measured=False):
        self.wide, self.custom = wide, custom
        self.measured = measured
        self.columns, self.transposed = columns, {}
        self.bias = {}
        self.lib = load()
        # Split-K=5 on the prefix down projection can exceed 128 MiB
        # for B>=8. Keep the original split and avoid 4*B separate GEMMs.
        mb = 384 if measured >= 3 else 128
        self.scratch = torch.empty(mb * 1024 * 1024, dtype=torch.uint8, device=device)
        self.plans, self.history = {}, {}
        self.pieces, self.shapes, self.basis = {}, {}, {}
        self.prefix = ()
        self.layout = {}
        self.direct_tiles = False
        self.source_info = {}
        self.native_merger = False
        self.merge_plans = {}
        self.body_tiles = 0

    def register(self, weight, parts, route):
        d = tuple(v.size(0) for v in parts)
        self.pieces[weight.data_ptr()] = (parts, route, d)
        self.shapes.setdefault((route, d, weight.size(1)), []).append(weight)

    def vision(self, tower, merger=False):
        for block in tower.blocks:
            for op in (block.attn.qkv, block.attn.proj, block.mlp.linear_fc1, block.mlp.linear_fc2):
                self.register(op.weight, (op.weight,), "vit")
                self.bias[op.weight.data_ptr()] = op.bias.bfloat16() if op.bias is not None else None
        if merger:
            for op in (tower.merger.linear_fc1, tower.merger.linear_fc2):
                self.register(op.weight, (op.weight,), "merger")
                self.bias[op.weight.data_ptr()] = op.bias.bfloat16() if op.bias is not None else None

    def signature(self, m, n, k):
        key = m, n, k
        if key not in self.basis:
            count, info = c.c_int(0), (c.c_int * 5)()
            ref = self.lib.prepare_lt(m, n, k, 8 * 1024 * 1024, c.byref(count))
            if ref and count.value:
                self.lib.describe_lt(ref, 0, info)
            self.lib.release_lt(ref)
            self.source_info[key] = tuple(info)
            # Tile sizes along the output don't change the reduction.
            # Keep native stage and tile for identifying split-K boundaries.
            self.basis[key] = tuple(info) if info[3] > 1 else (info[0], 1) if info[3] == 1 else (m, n, 0)
        return self.basis[key]

    def segments(self, sizes, n, k):
        key = sizes, n, k
        if key not in self.layout:
            groups = []
            last = None
            for length in sizes:
                signature = self.signature(length, n, k)
                if signature != last:
                    groups.append([])
                    last = signature
                groups[-1].append(length)
            self.layout[key] = tuple((sum(s), tuple(s)) for s in groups)
        return self.layout[key]

    def native(self, x, w, sizes):
        parts = self.pieces[w.data_ptr()][0]
        if len(parts) == 1 and len(sizes) == 1:
            return linear(x, w, self.bias.get(w.data_ptr()))

        def project(row):
            if len(parts) == 1:
                return linear(row, w, self.bias.get(w.data_ptr()))
            return torch.cat([linear(row, part) for part in parts], -1)

        if len(sizes) == 1:
            return project(x)
        return torch.cat([project(row) for row in x.split(sizes)])

    def _run(self, handle, i, w, x, y, stream):
        args = (handle, i, w.data_ptr(), x.data_ptr(), y.data_ptr(), self.scratch.data_ptr(), stream)
        bias = self.bias.get(w.data_ptr())
        if bias is not None:
            return self.lib.bias_lt(*args, bias.data_ptr())
        return self.lib.run_lt(*args)

    def tune(self, x, w, sizes, key):
        m, n, k, route, d = x.shape[0], w.shape[0], w.shape[1], key[0], key[1]
        count, info = c.c_int(0), (c.c_int * 5)()
        exhaustive = (self.wide == 2 and route == "act" and n > 64) or (
            self.wide == 3 and (route != "act" or m in (208, 312))
        )
        layouts = (self.columns == 2 and route in ("act", "und") and n >= 2048) or (
            self.columns == 3 and route == "act" and n >= 2048
        )
        tune_body = self.body_tiles and route in ("vit", "und") and m >= 160
        preset = self.measured and not exhaustive and not layouts and not tune_body
        full = self.measured >= 2
        width = 2 if exhaustive else 3 if full else bool(self.wide)
        spec = m, n, k, sizes[0], d[0], self.scratch.numel(), width
        packed = m == 104 or (full and (m in (208, 312) or (m == 416 and k == 4096)))
        transpose = preset and self.columns and route == "act" and packed and n == 2048 and k in (4096, 6144)
        handle = None
        preferred = None
        if preset and self.direct_tiles:
            from .tiles import hint

            basis = (sizes[0], d[0], k)
            self.signature(*basis)
            info[:] = self.source_info[basis]
            if self.measured >= 3:
                from .tiles import scaled

                suggestion = scaled(route, m, n, k, sizes, info, self.measured)
                if suggestion:
                    preferred = suggestion[:2]
                    transpose = bool(suggestion[2])
            tile = preferred or hint(route, m, n, k, sizes, info, full)
            if tile:
                handle = self.lib.prepare_hint(m, n, k, self.scratch.numel(), transpose, info, *tile, 0)
                count.value = 1 if handle else 0
        direct = bool(handle)
        if not direct:
            handle = self.lib.prepare_like(*spec, transpose, c.byref(count), info)
        stats = dict(native=list(info), candidates=count.value, identical=0, algo=-1, direct=direct)
        self.history[f"{route}/{sizes[0]}->{m}/{d}x{k}"] = stats
        stream = torch.cuda.current_stream().cuda_stream
        if preset and handle:
            from .tiles import hint

            tile = preferred or hint(route, m, n, k, sizes, info, full)
            if tile:
                for i in range(count.value):
                    self.lib.describe_lt(handle, i, info)
                    if info[0] != 21 or tuple(info)[1:3] != tile:
                        continue
                    ref = self.native(x, w, sizes)
                    y = torch.empty_like(ref)
                    # Replayed graphs contain the raw address used at capture.
                    # Every plan targeting NN must keep using the very same
                    # allocation, even across different batch sizes and layouts.
                    weight = self.column_weight(w) if transpose else w
                    if self._run(handle, i, weight, x, y, stream) or not torch.equal(ref, y):
                        break
                    stats.update(
                        algo=i,
                        chosen=list(info),
                        identical=1,
                        preset=True,
                        layout="NN" if transpose else "TN",
                    )
                    if transpose:
                        return handle, i, "NN"
                    return handle, i
        if transpose or direct:
            self.lib.release_lt(handle)
            handle = self.lib.prepare_like(*spec, False, c.byref(count), info)
            stats["candidates"] = count.value
        if not handle:
            return None
        # Rotate across layers for small GEMMs so a single hot L2 allocation
        # does not determine the steady-state algorithm.
        cold = self.custom == 2 or self.columns
        span = 85_000_000 if cold else 50_000_000
        source = self.shapes[(route, d, k)][: max(2, min(10 if cold else 6, 1 + span // w.numel()))]
        ref = [self.native(x, v, sizes) for v in source]
        ys = [torch.empty_like(y) for y in ref]

        def original():
            for v in source:
                self.native(x, v, sizes)

        elapsed = elapsed_us(original)
        stats["torch_us"] = stats["selected_us"] = elapsed / len(source)
        for i in range(count.value):

            def launch():
                for v, y in zip(source, ys):
                    if self._run(handle, i, v, x, y, stream):
                        return False
                return True

            if not launch() or not all(torch.equal(a, b) for a, b in zip(ref, ys)):
                continue
            stats["identical"] += 1
            duration = elapsed_us(launch)
            if duration < elapsed:
                elapsed = duration
                self.lib.describe_lt(handle, i, info)
                stats.update(algo=i, chosen=list(info), selected_us=elapsed / len(source))
                self.lib.describe_extra(handle, i, info)
                stats.update(swizzle=info[0], option=info[1])
        if layouts or (self.columns and route == "act" and n == 2048 and k in (4096, 6144)):
            alt = self.lib.prepare_like(*spec, True, c.byref(count), info)
            stats.update(
                layout="TN", tn_us=stats["selected_us"], nn_exact=0, nn_tries=count.value if alt else 0
            )
            if alt:
                cols = [v.t().contiguous() for v in source]
                for i in range(count.value):

                    def column_launch():
                        for v, y in zip(cols, ys):
                            if self._run(alt, i, v, x, y, stream):
                                return False
                        return True

                    if not column_launch() or not all(torch.equal(a, b) for a, b in zip(ref, ys)):
                        continue
                    stats["nn_exact"] += 1
                    duration = elapsed_us(column_launch)
                    stats["nn_us"] = min(stats.get("nn_us", float("inf")), duration / len(source))
                    if duration < elapsed:
                        elapsed = duration
                        self.lib.describe_lt(alt, i, info)
                        stats.update(
                            algo=i, chosen=list(info), layout="NN", selected_us=elapsed / len(source)
                        )
                        self.lib.describe_extra(alt, i, info)
                        stats.update(swizzle=info[0], option=info[1])
                if stats["layout"] == "NN":
                    self.lib.release_lt(handle)
                    return alt, stats["algo"], "NN"
                self.lib.release_lt(alt)
        if stats["algo"] < 0:
            self.lib.release_lt(handle)
            return None
        return handle, stats["algo"]

    def column_weight(self, w):
        token = w.data_ptr()
        if token not in self.transposed:
            self.transposed[token] = w.t().contiguous()
        return self.transposed[token]

    def matmul(self, x, w, route, d, sizes, y=None):
        key = (route, d, w.size(1), sizes)
        if key not in self.plans:
            self.plans[key] = self.tune(x, w, sizes, key)
        plan = self.plans[key]
        if not plan:
            fallback = self.native(x, w, sizes)
            return y.copy_(fallback) if y is not None else fallback
        if y is None:
            y = x.new_empty((x.size(0), w.size(0)))
        if len(plan) == 3:
            w = self.column_weight(w)
        rc = self._run(*plan[:2], w, x, y, torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"cuBLASLt error {rc} for {key}")
        return y

    def __call__(self, x, w):
        parts, route, d = self.pieces[w.data_ptr()]
        n, k = w.shape
        assert x.dtype == torch.bfloat16 and w.dtype == x.dtype and w.is_contiguous()
        matrix = x.reshape(-1, k).contiguous()
        if route in ("vit", "merger"):
            rows = matrix.size(0)
            extent = 1008 if route == "vit" else 252
            sizes = (extent,) * (rows // extent) if rows % extent == 0 else (rows,)
            if route == "merger" and self.native_merger:
                # With bias, Torch can choose a different split-K scheme
                # from an unbiased Lt heuristic. Compare actual addmm calls.
                ident = (rows, n, k)

                def together():
                    return linear(matrix, w, self.bias[w.data_ptr()])

                if ident not in self.merge_plans:
                    self.merge_plans[ident] = len(sizes) == 1 or torch.equal(
                        self.native(matrix, w, sizes), together()
                    )
                    self.history[f"merger/{sizes[0]}->{rows}/{d}x{k}"] = {
                        "batched_addmm": self.merge_plans[ident]
                    }
                shared = self.merge_plans[ident]
                return together() if shared else self.native(matrix, w, sizes)
            return self.matmul(matrix, w, route, d, sizes)
        if route == "act":
            rows = len(matrix)
            if rows not in (52, 56, 104, 112):
                raise ValueError("Unexpected action projection shape")
            sizes = (rows,) if rows < 64 else (rows // 2,) * 2
        else:
            sizes = self.prefix
        groups = self.segments(sizes, d[0], k)
        if len(groups) == 1:
            y = self.matmul(matrix, w, route, d, groups[0][1])
        else:
            # Independent split-K descriptors retain their native reductions.
            # Address output rows directly instead of a separate concatenate.
            y = matrix.new_empty((len(matrix), n))
            lo = 0
            for extent, lengths in groups:
                hi = lo + extent
                self.matmul(matrix[lo:hi], w, route, d, lengths, y[lo:hi])
                lo = hi
        return y.view(*x.shape[:-1], n)

    def close(self):
        for plan in self.plans.values():
            if plan and plan[0]:
                self.lib.release_lt(plan[0])
        self.plans.clear()
        self.pieces.clear()
        self.shapes.clear()
        self.bias.clear()
        self.transposed.clear()

    def __del__(self):
        # Engine.unload() normally releases plans. Cover short-lived Python callers too.
        if getattr(self, "plans", None):
            self.close()
