"""BF16 CUDA fusions preserving native rounding on sm_120.

All launches use Torch's current stream and remain capturable. No CUDA context
or compiler is touched by importing this module.
"""

import ctypes as c
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def library():
    from .extensions import build

    target = build("native.cu")
    lib = c.CDLL(str(target))
    p, i, f = c.c_void_p, c.c_int, c.c_float
    lib.wrist_norm.argtypes = [p] * 7 + [i, f, p]
    lib.wrist_norm.restype = None
    lib.normal.argtypes = [p] * 7 + [i, f, p]
    lib.normgate.argtypes = [p] * 4 + [i, i, f, p]
    lib.gathered_normgate.argtypes = [p] * 6 + [i, i, f, p]
    lib.gathered_normgate.restype = None
    lib.silumul.argtypes = [p] * 3 + [i, i, i, p]
    lib.rotary.argtypes = [p] * 9 + [i, i, i, f, p, i]
    lib.vit_rotate.argtypes = [p] * 4 + [i, i, p]
    lib.resize_rgb.argtypes = [p] * 5 + [i] * 7 + [p]
    lib.resize_rgb.restype = None
    lib.gdn_params.argtypes = [p] * 5 + [i, p]
    lib.attention_gate.argtypes = [p] * 3 + [i, i, p, i]
    lib.gdn_params.restype = lib.attention_gate.restype = None
    lib.vit_rotate.restype = lib.rotary.restype = lib.normal.restype = lib.normgate.restype = (
        lib.silumul.restype
    ) = None
    return lib


def _ptr(t):
    return None if t is None else t.data_ptr()


def norm(x, layer, mod=None, update=None, prev=None):
    w = 4096 if mod is None else x.shape[-1]
    assert x.shape[-1] == w and x.is_contiguous()
    assert layer.weight.dtype == x.dtype == torch.bfloat16
    if mod is not None:
        # This function passes raw pointers to CUDA. Check every span before launch.
        if (
            not x.is_cuda
            or not x.is_contiguous()
            or x.dtype != torch.bfloat16
            or (w, x.shape[-2]) not in ((1024, 52), (1024, 56))
            or layer.weight.numel() != w
            or (update is None) != (prev is None)
            or (update is not None and update.shape != x.shape)
            or mod.numel() not in (2 * w, 3 * w)
            or (prev is not None and prev.numel() != 3 * w)
            or any(
                t.device != x.device or t.dtype != x.dtype or not t.is_contiguous()
                for t in (layer.weight, mod, update, prev)
                if t is not None
            )
        ):
            raise ValueError("Invalid action RMSNorm layout")
    assert update is None or (update.is_contiguous() and update.shape == x.shape and update.dtype == x.dtype)
    y = torch.empty_like(x)
    r = None if update is None else torch.empty_like(x)
    args = (
        x.data_ptr(),
        layer.weight.data_ptr(),
        _ptr(mod),
        _ptr(update),
        _ptr(prev),
        _ptr(r),
        y.data_ptr(),
        x.numel() // w,
        layer.eps,
        torch.cuda.current_stream().cuda_stream,
    )
    if w == 1024:
        library().wrist_norm(*args)
    else:
        library().normal(*args)
    return r, y


def gated_norm(x, z, norm):
    assert x.shape[-2:] == (32, 128) and x.is_contiguous() and z.shape == x.shape
    assert x.dtype == z.dtype == norm.weight.dtype == torch.bfloat16
    y = torch.empty_like(x)
    library().normgate(
        x.data_ptr(),
        z.data_ptr(),
        norm.weight.data_ptr(),
        y.data_ptr(),
        x.numel() // 128,
        z.stride(-3),
        norm.variance_epsilon,
        torch.cuda.current_stream().cuda_stream,
    )
    return y.flatten(-2)


def gathered_gate(x, z, norm, index):
    # Gather only the non-padding rows of the expanded prefix. Rows for
    # the output projection are image-first followed by packed text.
    x, tail = x if isinstance(x, tuple) else (x, None)
    assert x.shape[-2:] == z.shape[-2:] == (32, 128) and x.is_contiguous()
    assert x.dtype == z.dtype == norm.weight.dtype == torch.bfloat16
    assert index.numel() * 4096 == z.numel() and index.dtype == torch.int32
    y = x.new_empty(z.shape)
    library().gathered_normgate(
        x.data_ptr(),
        z.data_ptr(),
        norm.weight.data_ptr(),
        y.data_ptr(),
        index.data_ptr(),
        _ptr(tail),
        z.numel() // 128,
        z.stride(-3),
        norm.variance_epsilon,
        torch.cuda.current_stream().cuda_stream,
    )
    return y.flatten(-2)


def silu_mul(x, up):
    w = x.shape[-1]
    assert w % 1024 == 0 and x.stride() == up.stride() and x.dtype == up.dtype == torch.bfloat16
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    library().silumul(
        x.data_ptr(),
        up.data_ptr(),
        y.data_ptr(),
        x.numel() // w,
        w,
        x.stride(-2),
        torch.cuda.current_stream().cuda_stream,
    )
    return y


def qk_rope(qg, k, expert, rope, keep_qg=False, form=0):
    co, si = rope
    assert co.dtype == si.dtype == qg.dtype == k.dtype == torch.bfloat16
    assert co.shape[-1] == 64 and co.is_contiguous() and si.is_contiguous()
    q = qg.new_empty((*qg.shape[:-1], 16, 256))
    key = k.new_empty((*k.shape[:-1], 4, 256))
    gate = None if keep_qg else torch.empty_like(q)
    library().rotary(
        qg.data_ptr(),
        k.data_ptr(),
        expert.q_norm.weight.data_ptr(),
        expert.k_norm.weight.data_ptr(),
        co.data_ptr(),
        si.data_ptr(),
        q.data_ptr(),
        key.data_ptr(),
        _ptr(gate),
        qg.numel() // 8192,
        qg.stride(-2),
        k.stride(-2),
        expert.q_norm.eps,
        torch.cuda.current_stream().cuda_stream,
        form,
    )
    return q, key, (qg if keep_qg else gate.flatten(-2))


def key_rope(k, expert, rope):
    co, si = rope
    assert co.dtype == si.dtype == k.dtype == torch.bfloat16 and k.size(-1) == 1024
    assert co.shape[-1] == 64 and co.is_contiguous() and si.is_contiguous()
    key = k.new_empty((*k.shape[:-1], 4, 256))
    library().rotary(
        None,
        k.data_ptr(),
        None,
        expert.k_norm.weight.data_ptr(),
        co.data_ptr(),
        si.data_ptr(),
        None,
        key.data_ptr(),
        None,
        k.numel() // 1024,
        0,
        k.stride(-2),
        expert.k_norm.eps,
        torch.cuda.current_stream().cuda_stream,
        0,
    )
    return key


def vision_rope(qkv, rotary):
    n = qkv.shape[0]
    co, si = rotary
    dim = qkv.shape[1] // 48
    if dim not in (64, 72) or co.shape != (n, dim) or si.shape != (n, dim):
        raise ValueError("Unsupported 16-head vision rotary layout")
    assert qkv.shape == (n, 48 * dim) and qkv.is_contiguous() and qkv.dtype == torch.bfloat16
    assert co.dtype == si.dtype == torch.float32 and co.is_contiguous() and si.is_contiguous()
    parts = qkv.new_empty((2, n, 16, dim))
    library().vit_rotate(
        qkv.data_ptr(),
        co.data_ptr(),
        si.data_ptr(),
        parts.data_ptr(),
        n,
        dim,
        torch.cuda.current_stream().cuda_stream,
    )
    return parts[0], parts[1], qkv.view(n, 3, 16, dim)[:, 2]


def gdn_params(ba, neg_a, bias):
    assert ba.size(-1) == 64 and ba.is_contiguous() and ba.dtype == torch.bfloat16
    assert neg_a.numel() == bias.numel() == 32 and neg_a.dtype == bias.dtype == torch.float32
    beta = ba.new_empty((*ba.shape[:-1], 32))
    decay = torch.empty_like(beta, dtype=torch.float32)
    library().gdn_params(
        ba.data_ptr(),
        neg_a.data_ptr(),
        bias.data_ptr(),
        beta.data_ptr(),
        decay.data_ptr(),
        beta.numel(),
        torch.cuda.current_stream().cuda_stream,
    )
    return beta, decay


def attention_gate(y, qg, form=0):
    assert y.is_contiguous() and y.dtype == qg.dtype == torch.bfloat16 and qg.size(-1) == 8192
    out = y.new_empty((*y.shape[:-2], 4096))
    library().attention_gate(
        y.data_ptr(),
        qg.data_ptr(),
        out.data_ptr(),
        out.numel() // 4096,
        qg.stride(-2),
        torch.cuda.current_stream().cuda_stream,
        form,
    )
    return out
