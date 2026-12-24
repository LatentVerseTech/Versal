"""64+1 image recurrence, without work on 63 padding rows per image.

Full 64-row chunks retain FLA's WY transform and output implementation. Each
singleton has a unit triangular matrix. Advance it using a 16-row MMA, keeping
the same BF16 inputs and the full FP32 carry across images and text.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _single(Q, K, V, G, B, Output, off, h0, h1, x, SCALE, BV: tl.constexpr):
    # Layout is [B,4,16,128] for Q/K, [B,4,32,128] for V. A single
    # active MMA row gives the same products as the original last chunk.
    r = tl.arange(0, 16)
    c = tl.arange(0, 64)
    m = r[:, None] == 0
    key = (off // 2) * 128 + c[None, :]
    k0 = tl.load(K + key + 0 * r[:, None], m, other=0.0)
    k1 = tl.load(K + key + 64 + 0 * r[:, None], m, other=0.0)
    q0 = tl.load(Q + key + 0 * r[:, None], m, other=0.0)
    q1 = tl.load(Q + key + 64 + 0 * r[:, None], m, other=0.0)
    b = tl.load(B + off)
    gate = tl.exp2(tl.load(G + off).to(tl.float32) * 1.4426950216)
    w0 = ((k0 * b).to(tl.bfloat16) * gate).to(tl.bfloat16)
    w1 = ((k1 * b).to(tl.bfloat16) * gate).to(tl.bfloat16)
    a0 = h0.to(tl.bfloat16)
    a1 = h1.to(tl.bfloat16)
    wh = tl.dot(w1, a1, tl.dot(w0, a0))
    qh = tl.dot(q1, a1, tl.dot(q0, a0))
    score = tl.dot(q1, tl.trans(k1), tl.dot(q0, tl.trans(k0)))
    idx = off * 128 + x[None, :] + 0 * r[:, None]
    u = (tl.load(V + idx, m, other=0.0) * b).to(tl.bfloat16)
    delta = (u.to(tl.float32) - wh).to(tl.bfloat16)
    y = (qh * gate) * SCALE + tl.dot(score.to(tl.bfloat16), delta) * SCALE
    tl.store(Output + off * 128 + x, tl.sum(tl.where(m, y, 0.0), 0))
    out0 = tl.dot(tl.trans(k0), delta, h0 * gate)
    out1 = tl.dot(tl.trans(k1), delta, h1 * gate)
    return out0, out1


@triton.jit
def _full(K, W, U, G, Vnew, BASE, i, h0, h1, x, T):
    t = i * 64 + tl.arange(0, 64)
    row = BASE + t * 32
    c = tl.arange(0, 64)
    cols = row[:, None] * 128 + c[None, :]
    valid = t < T
    gates = tl.load(G + row, valid, other=0.0)
    last = tl.load(G + BASE + tl.minimum(T - 1, i * 64 + 63) * 32)
    w0 = tl.load(W + cols, valid[:, None], other=0.0)
    w1 = tl.load(W + cols + 64, valid[:, None], other=0.0)
    p = row[:, None] * 128 + x[None, :]
    u = tl.load(U + p, valid[:, None], other=0.0)
    wh = tl.dot(w1, h1.to(tl.bfloat16), tl.dot(w0, h0.to(tl.bfloat16)))
    d = u.to(tl.float32) - wh
    tl.store(Vnew + p, d, valid[:, None])
    weighted = (d * tl.where(valid, tl.exp2(last - gates), 0.0)[:, None]).to(tl.bfloat16)
    gain = tl.exp2(last)
    addr = (row[:, None] // 2) * 128 + c[None, :]
    k0 = tl.load(K + addr, valid[:, None], other=0.0)
    k1 = tl.load(K + addr + 64, valid[:, None], other=0.0)
    return tl.dot(tl.trans(k0), weighted, h0 * gain), tl.dot(tl.trans(k1), weighted, h1 * gain)


@triton.jit(do_not_specialize=["T"])
def _walk(K, W, U, G, QT, KT, VT, GT, BT, H, New, Last, Tail, SCALE, T, BV: tl.constexpr):
    h = tl.program_id(1)
    batch, head = h // 32, h % 32
    x = tl.program_id(0) * BV + tl.arange(0, BV)
    col = tl.arange(0, 64)[:, None] * 128 + x[None, :]
    base = batch * T * 32 + head
    h0 = tl.zeros([64, BV], tl.float32)
    h1 = tl.zeros([64, BV], tl.float32)
    for i in range(4):
        dest = H + ((batch * 5 + i) * 32 + head) * 16384 + col
        tl.store(dest, h0)
        tl.store(dest + 8192, h1)
        h0, h1 = _full(K, W, U, G, New, base, i, h0, h1, x, T)
        off = (batch * 4 + i) * 32 + head
        h0, h1 = _single(QT, KT, VT, GT, BT, Tail, off, h0, h1, x, SCALE, BV)
    dest = H + ((batch * 5 + 4) * 32 + head) * 16384 + col
    tl.store(dest, h0)
    tl.store(dest + 8192, h1)
    h0, h1 = _full(K, W, U, G, New, base, 4, h0, h1, x, T)
    # Only the two BF16 snapshots, at the start and end of text, are
    # consumed by the read-only action expert.
    tl.store(Last + h * 16384 + col, h0)
    tl.store(Last + h * 16384 + col + 8192, h1)


def solve(qk, v, weights, gates, choice):
    from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
    from fla.ops.common.chunk_o import chunk_fwd_o
    from fla.ops.utils.constant import RCP_LN2
    from fla.ops.utils import chunk_local_cumsum

    b, length, _, _ = v.shape
    t = length - 4

    def split(x):
        a, z = x.flatten(0, 1).split((b * t, b * 4))
        return a.unflatten(0, (b, t)), z

    q, qt = split(qk[0])
    k, kt = split(qk[1])
    v, vt = split(v)
    beta, bt = split(weights)
    g, gt = split(gates)
    g = chunk_local_cumsum(g, chunk_size=64, scale=RCP_LN2)
    w, u, _ = chunk_gated_delta_rule_fwd_intra(k=k, v=v, g=g, beta=beta, chunk_size=64)
    h = v.new_empty((b, 5, 32, 128, 128))
    new = torch.empty_like(v)
    last = v.new_empty((b, 32, 128, 128))
    tail = torch.empty_like(vt)
    bv, warps = {1: (16, 2), 2: (32, 4), 3: (32, 2), 4: (16, 1), 5: (64, 8)}[choice]
    _walk[(128 // bv, b * 32)](
        k, w, u, g, qt, kt, vt, gt, bt, h, new, last, tail, 128**-0.5, t, bv, num_warps=warps, num_stages=1
    )
    y = chunk_fwd_o(q=q, k=k, v=new, h=h, g=g, scale=128**-0.5, chunk_size=64)
    return (y, tail), last, h[:, 4].contiguous()
