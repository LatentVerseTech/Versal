"""Image packing and read-only Gated DeltaNet kernels for Qwen3.5 action sampling."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_rgb(Pixels, LUT, Dest, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    # A row in the vision projection is [RGB, temporal=2, y=16, x=16].
    # Group four rows into one spatially merged token, in UAM's exact order.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    patch = i // 1536
    tile = patch // 4
    u = tile % (W // 32) * 32 + patch % 2 * 16 + i % 16
    v = tile // (W // 32) * 32 + patch // 2 % 2 * 16 + i // 16 % 16
    pix = tl.load(Pixels + (v * W + u) * 3 + (i // 512) % 3)
    tl.store(Dest + i, tl.load(LUT + pix.to(tl.int32)))


def pack_rgb(pixels, lut):
    n, h, w, _ = pixels.shape
    patches = torch.empty((n * (h // 16) * (w // 16), 1536), device=pixels.device, dtype=torch.bfloat16)
    _pack_rgb[(patches.numel() // 512,)](pixels, lut, patches, h, w, 512)
    return patches


@triton.jit
def _conv(
    X,
    State,
    Weight,
    Q,
    K,
    V,
    T: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
    L2: tl.constexpr,
    ROWS: tl.constexpr,
    REPEAT: tl.constexpr,
    TC: tl.constexpr,
):
    # Single ACT route. State is [B,8192,4], chronological, never mutated.
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.program_id(1)
    t = row % T
    col = tl.arange(0, D)
    ch = c * D + col
    acc = tl.full((ROWS, D), 0.0, tl.float32)
    for j in tl.static_range(4):
        now = t + j - 3
        a = tl.load(X + (row[:, None] + j - 3) * C + ch[None, :], mask=now[:, None] >= 0, other=0.0)
        if TC:
            # Match FLA's [2,16] lanes and eight BF16 values per thread
            # across the 128 channels. No cross-time lane reduction.
            offset = (row[:, None] // T * 4 + now[:, None] + 4) * 8192 + ch[None, :]
            woffset = j * 8192 + ch
        else:
            offset = ((row[:, None] // T) * 8192 + ch[None, :]) * 4 + now[:, None] + 4
            woffset = ch * 4 + j
        b = tl.load(State + offset, mask=now[:, None] < 0, other=0.0)
        weight = tl.load(Weight + woffset).to(tl.float32)
        acc += tl.where(now[:, None] >= 0, a, b).to(tl.float32) * weight[None, :]
    y = (acc * (1.0 / (1.0 + tl.exp(-acc)))).to(tl.bfloat16)
    if c < 32:
        if L2:
            f = y.to(tl.float32)
            inv = 1.0 / tl.sqrt(tl.sum(f * f, axis=1) + 1e-6)
            y = (f * inv[:, None]).to(tl.bfloat16)
        off = (row[:, None] * 16 + (c % 16)) * (D * REPEAT) + col[None, :]
        if c < 16:
            tl.store(Q + off, y)
            if REPEAT == 2:
                tl.store(Q + off + D, y)
        else:
            tl.store(K + off, y)
            if REPEAT == 2:
                tl.store(K + off + D, y)
    else:
        tl.store(V + (row[:, None] * 32 + c - 32) * D + col[None, :], y)


def causal_qkv(x, state, weight, l2=False, gva=False, native_l2=False, tc=False, rows=4):
    b, t, c = x.shape
    assert t % 4 == 0 and c == 8192 and x.stride(-1) == 1 and x.stride(0) == t * x.stride(1)
    copies = 1 if gva else 2
    qk = x.new_empty((2, b, t, 16 * copies, 128))
    q, k = qk.unbind(0)
    v = x.new_empty((b, t, 32, 128))
    if tc:
        assert state.shape == (b, 4, 8192) and weight.shape == (4, 8192)
    assert b * t % rows == 0
    _conv[(b * t // rows, 64)](
        x,
        state,
        weight,
        q,
        k,
        v,
        t,
        x.stride(1),
        128,
        l2 and not native_l2,
        rows,
        copies,
        tc,
        num_warps=rows // 4,
    )
    if l2 and native_l2:
        # Reuse the exact FLA reduction layout after BF16 convolution, for
        # both Q and K in one invocation. Do not fold it into _conv.
        from fla.modules.l2norm import l2norm_fwd

        q, k = l2norm_fwd(qk)[0].unbind(0)
    return q, k, v


@triton.jit
def _act_out(
    Q,
    K,
    W,
    U,
    H0,
    G,
    Out,
    Scale,
    T: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    GROUP: tl.constexpr,
    A=None,
    BETA=None,
):
    # Exactly one chunk. Both H0 paths in FLA consume BF16 at the dot.
    # There is no state write-back after a read-only action query.
    h = tl.program_id(1)
    v = tl.program_id(0) * BV + tl.arange(0, BV)
    t = tl.arange(0, 64)
    r = (h // 32 * T + t) * 32 + h % 32
    valid = t < T
    g = tl.load(G + r, valid, other=0.0).to(tl.float32)
    if A is not None:
        tri = tl.load(A + r[:, None] * 64 + t[None, :], valid[:, None], other=0.0)
        beta = tl.load(BETA + r, valid, other=0.0)
    qh = tl.zeros((64, BV), tl.float32)
    wh = tl.zeros((64, BV), tl.float32)
    att = tl.zeros((64, 64), tl.float32)
    for i in tl.static_range(0, 128, BK):
        k = i + tl.arange(0, BK)
        ix = r[:, None] * 128 + k[None, :]
        qix = (r // GROUP)[:, None] * 128 + k[None, :]
        q = tl.load(Q + qix, valid[:, None], other=0.0)
        kt = tl.load(K + qix, valid[:, None], other=0.0)
        if A is None:
            w = tl.load(W + ix, valid[:, None], other=0.0)
        else:
            weighted = (kt * beta[:, None]).to(tl.bfloat16)
            wk = (weighted * tl.exp2(g)[:, None]).to(tl.bfloat16)
            w = tl.dot(tri, wk).to(tl.bfloat16)
        s = tl.load(H0 + (h * 128 + k[:, None]) * 128 + v[None, :]).to(tl.bfloat16)
        wh += tl.dot(w, s)
        qh += tl.dot(q, s)
        att += tl.dot(q, tl.trans(kt))
    io = r[:, None] * 128 + v[None, :]
    u = tl.load(U + io, valid[:, None], other=0.0)
    if A is not None:
        u = tl.dot(tri, (u * beta[:, None]).to(tl.bfloat16)).to(tl.bfloat16)
    delta = (u.to(tl.float32) - wh).to(tl.bfloat16)
    a = att * tl.exp2(g[:, None] - g[None, :])
    a = tl.where(t[:, None] >= t[None, :], a, 0.0).to(tl.bfloat16)
    out = (qh * tl.exp2(g)[:, None]) * Scale + tl.dot(a, delta) * Scale
    tl.store(Out + io, out, valid[:, None])


def decay_scan(g):
    from fla.ops.utils import chunk_local_cumsum
    from fla.ops.utils.constant import RCP_LN2

    return chunk_local_cumsum(g.contiguous(), chunk_size=64, scale=RCP_LN2)


def read_only_gdn(q, k, v, decay, beta, h0, triangular=None, scanned=False):
    """Retain FLA's gate cumsum, WY factorization, and all BF16 boundaries."""
    from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra

    b, t, heads, d = v.shape
    assert t <= 64 and d == 128 and heads == 32
    g = decay if scanned else decay_scan(decay)
    if triangular is not None and triangular.inline:
        return triangular.output(q, k, v, g, beta.contiguous(), h0)
    if triangular is None:
        w, u, _ = chunk_gated_delta_rule_fwd_intra(k=k, v=v, g=g, beta=beta.contiguous(), chunk_size=64)
    else:
        w, u, _ = triangular(k, v, g, beta.contiguous())
    out = torch.empty_like(v)
    _act_out[(4, b * heads)](
        q, k, w, u, h0, g, out, d**-0.5, t, 64, 32, heads // q.shape[2], num_warps=2, num_stages=2
    )
    return out
