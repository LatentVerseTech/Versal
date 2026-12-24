"""Batch the exact 64-token WY problems of the five native prefix calls."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["T", "L", "RB"])
def _place(
    X,
    B,
    G,
    Ix,
    QK,
    V,
    Beta,
    Decay,
    T,
    L,
    RB,
    RC: tl.constexpr,
    RT: tl.constexpr,
    BLOCK: tl.constexpr,
    FUSE_NORM: tl.constexpr,
    TAIL: tl.constexpr,
):
    # The right padding of each 65-token segment is NOT part of the
    # convolution or the attention sequence. Only the WY recurrence sees it.
    p = tl.program_id(0)
    h = tl.program_id(1)
    row = tl.load(Ix + p % L)
    b = p // L
    if TAIL:
        local = p % L
        start_tail = (tl.num_programs(0) // L) * (L - 4)
        p = tl.where(local < L - 4, b * (L - 4) + local, start_tail + b * 4 + local - (L - 4))
    c = h * BLOCK + tl.arange(0, BLOCK)
    if h < 4096 // BLOCK:
        dst = (h // (2048 // BLOCK)) * (tl.num_programs(0) * 2048) + p * 2048 + c % 2048
        if FUSE_NORM:
            # Keep the same [head,128] reduction as FLA NB=1. The
            # channel-contiguous convolution output stays in BF16.
            col = tl.arange(0, 4)[:, None] * 128 + tl.arange(0, 128)[None, :]
            f = tl.load(X + b * RB + h * BLOCK + col + row * RT, row >= 0, other=0.0).to(tl.float32)
            inv = 1.0 / tl.sqrt(tl.sum(f * f, axis=1) + 1e-6)
            start = (h // 4) * (tl.num_programs(0) * 2048) + p * 2048 + (h % 4) * BLOCK
            tl.store(QK + start + col, f * inv[:, None])
        else:
            val = tl.load(X + b * RB + c * RC + row * RT, row >= 0, other=0.0)
            tl.store(QK + dst, val)
    else:
        val = tl.load(X + b * RB + c * RC + row * RT, row >= 0, other=0.0)
        tl.store(V + p * 4096 + c - 4096, val)
    if h == 0:
        j = tl.arange(0, 32)
        src = (b * T + row) * 32 + j
        tl.store(Beta + p * 32 + j, tl.load(B + src, row >= 0, other=0.0))
        tl.store(Decay + p * 32 + j, tl.load(G + src, row >= 0, other=0.0))


class ChunkLayout:
    """Complete the last chunk of each image with zero deltas and log-gates.

    FLA keeps an FP32 accumulator between chunks. The unconditioned ACT
    branch uses its BF16 snapshot just before text, exactly where the native
    path casts the image-only state for the read-only QH/WH dot products.
    """

    def __init__(
        self, segment, images, text, device, *, sizes=None, gather=False, pack_norm=False, singleton=0
    ):
        pad = (-segment) % 64
        indices, keep = [], []
        for i in range(images):
            keep.extend(range(len(indices), len(indices) + segment))
            indices.extend(range(i * segment, (i + 1) * segment))
            indices.extend([-1] * pad)
        self.boundary = len(indices) // 64
        keep.extend(range(len(indices), len(indices) + text))
        indices.extend(range(images * segment, images * segment + text))
        self.singleton = singleton if segment == 65 and images == 4 and text <= 64 and gather else 0
        if self.singleton:
            indices = [j * 65 + i for j in range(4) for i in range(64)]
            indices.extend(range(260, 260 + text))
            indices.extend(j * 65 + 64 for j in range(4))
        self.index = torch.tensor(indices, dtype=torch.int32, device=device)
        self.keep = torch.tensor(keep, dtype=torch.int64, device=device)
        self.gather = None
        self.pack_norm = pack_norm
        if gather:
            counts = sizes or (text,)
            span = len(indices)
            n = images * segment
            remap = [b * span + j for b in range(len(counts)) for j in keep[:n]]
            remap.extend(b * span + j for b, length in enumerate(counts) for j in keep[n : n + length])
            if self.singleton:
                stride = span - 4
                remap = [
                    (b * stride + j * 64 + i if i < 64 else -1 - (b * 4 + j))
                    for b in range(len(counts))
                    for j in range(4)
                    for i in range(65)
                ]
                remap.extend(b * stride + 256 + i for b, count in enumerate(counts) for i in range(count))
            self.gather = torch.tensor(remap, dtype=torch.int32, device=device)

    def __call__(self, data, beta, decay):
        from fla.modules.l2norm import l2norm_fwd
        from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
        from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
        from fla.ops.common.chunk_o import chunk_fwd_o
        from fla.ops.utils.constant import RCP_LN2
        from fla.ops.utils import chunk_local_cumsum

        b, _, t = data.shape
        length = self.index.numel()
        qk = data.new_empty(2, b, length, 16, 128)
        v = data.new_empty(b, length, 32, 128)
        weight = beta.new_empty(b, length, 32)
        g = decay.new_empty(b, length, 32)
        fuse = self.pack_norm and data.stride(1) == 1
        _place[(b * length, 16)](
            data,
            beta.contiguous(),
            decay.contiguous(),
            self.index,
            qk,
            v,
            weight,
            g,
            t,
            length,
            *data.stride(),
            512,
            fuse,
            bool(self.singleton),
            num_warps=1 if fuse else 4,
        )
        # FLA keys its L2 reduction layout on groups of 65,536 rows.
        # Retain the native group for the longest multi-worker shapes.
        groups = qk.view(-1, 128).split(65536)
        if fuse:
            q, k = qk.unbind(0)
        elif len(groups) == 1:
            q, k = l2norm_fwd(qk)[0].unbind(0)
        else:
            q, k = torch.cat([l2norm_fwd(u)[0] for u in groups]).view_as(qk).unbind(0)
        if self.singleton:
            from .image_tail import solve

            return solve((q, k), v, weight, g, self.singleton)
        g = chunk_local_cumsum(g, chunk_size=64, scale=RCP_LN2)
        w, u, _ = chunk_gated_delta_rule_fwd_intra(k=k, v=v, g=g, beta=weight, chunk_size=64)
        h, new, last = chunk_gated_delta_rule_fwd_h(
            k=k, w=w, u=u, g=g, initial_state=None, output_final_state=True, chunk_size=64
        )
        y = chunk_fwd_o(q=q, k=k, v=new, h=h, g=g, scale=128**-0.5, chunk_size=64)
        if self.gather is None:
            y = y.index_select(1, self.keep)
        return y, last.bfloat16(), h[:, self.boundary].contiguous()
