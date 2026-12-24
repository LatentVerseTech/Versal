"""Remove the scalar bias copies in the CUDA slow-Conv3d fallback.

The kernel, temporal and spatial stride equal the complete input patch. Its
vol2col transform is an identity. Keep the original per-patch dot with beta=1
so the accumulator receives the BF16 bias before the output conversion.
"""

from copy import copy
import ctypes as ct
from functools import lru_cache
from types import MethodType
from weakref import WeakKeyDictionary

import torch


# A plan holds only strings and counts. No tensor, frame or model is retained.
_plans = WeakKeyDictionary()


def _batched(x, w, b):
    # [P,1,K] @ [P,K,O], using one shared projection matrix for all P images' patches.
    p, k = x.shape
    return torch.baddbmm(b.view(1, 1, -1), x.view(p, 1, k), w.t().expand(p, -1, -1)).squeeze(1)


def _column(x, w, b):
    p, k = x.shape
    return torch.baddbmm(b.view(1, -1, 1), w.expand(p, -1, -1), x.view(p, k, 1)).squeeze(-1)


def _per_patch(x, w, b):
    out = b.expand(x.shape[0], -1).clone()
    wt = w.t()
    for a, c in zip(x.split(1), out.split(1), strict=True):
        c.addmm_(a, wt)
    return out


@lru_cache(maxsize=1)
def _cublas():
    lib = ct.CDLL("libcublas.so.13")
    ptr, integer, stride = ct.c_void_p, ct.c_int, ct.c_longlong
    f = lib.cublasGemmStridedBatchedEx
    f.argtypes = [
        ptr,
        integer,
        integer,
        integer,
        integer,
        integer,
        ptr,
        ptr,
        integer,
        integer,
        stride,
        ptr,
        integer,
        integer,
        stride,
        ptr,
        ptr,
        integer,
        integer,
        stride,
        integer,
        integer,
        integer,
    ]
    f.restype = integer
    return f


def _nn(x, w, b):
    # cuBLAS column-major NN: [1,K] x [K,O] + a row of bias, K contiguous.
    # The output has unit leading dimension as in slow_conv3d's frame GEMV.
    p, k = x.shape
    n = w.shape[0]
    out = b.expand(p, -1).clone()
    one = ct.c_float(1.0)
    bf16, fp32, default = 14, 68, -1
    status = _cublas()(
        torch.cuda.current_blas_handle(),
        0,
        0,
        1,
        n,
        k,
        ct.byref(one),
        x.data_ptr(),
        bf16,
        1,
        k,
        w.data_ptr(),
        bf16,
        k,
        0,
        ct.byref(one),
        out.data_ptr(),
        bf16,
        1,
        n,
        p,
        fp32,
        default,
    )
    return out if not status else None


@lru_cache(maxsize=1)
def _batched_bf16():
    # Explicit TST GEMV keeps the projection on the GEMV implementation.
    # GEMM with a unit dimension may dispatch to a tensor-core GEMM instead.
    ptr, integer, stride = ct.c_void_p, ct.c_int, ct.c_longlong
    f = ct.CDLL("libcublas.so.13").cublasTSTgemvStridedBatched
    f.argtypes = [
        ptr,
        integer,
        integer,
        integer,
        ptr,
        ptr,
        integer,
        stride,
        ptr,
        integer,
        stride,
        ptr,
        ptr,
        integer,
        stride,
        integer,
    ]
    f.restype = integer
    return f


def _tst(x, w, b):
    count, k = x.shape
    n = w.shape[0]
    out = b.expand(count, -1).clone()
    one = ct.c_float(1.0)
    status = _batched_bf16()(
        torch.cuda.current_blas_handle(),
        1,
        k,
        n,
        ct.byref(one),
        w.data_ptr(),
        k,
        0,
        x.data_ptr(),
        1,
        k,
        ct.byref(one),
        out.data_ptr(),
        1,
        n,
        count,
    )
    return out if not status else None


def grouped_patch(patch, x, warp=False, fast_start=False):
    plan = getattr(patch, "_projection_plan", None)
    if plan is None:
        return patch(x)
    key = "tst-" + str(x.shape[0])
    w = patch.proj.weight.flatten(1)
    b = patch.proj.bias
    if warp:
        from . import dot

        name = ("tile-" if warp > 1 else "dot-") + str(x.shape[0])
        if name not in plan:
            if (
                fast_start
                and warp == 2
                and x.shape[0] % 8 == 0
                and x.shape[1] == 1536
                and w.shape == (1152, 1536)
                and b.shape == (1152,)
                and all(t.is_contiguous() and t.dtype == torch.bfloat16 for t in (x, w, b))
                and torch.__version__.startswith("2.9.0+cu128")
                and torch.cuda.get_device_capability(x.device) == (12, 0)
            ):
                # The native GEMV is row-independent. Calibrate the fixed
                # eight-row tile on one frame, not thousands of Python calls
                # every time the resident sees another worker count.
                if "tile8" not in plan:
                    sample = x[: min(len(x), 248)]
                    ref = _per_patch(sample, w, b)
                    plan["tile8"] = torch.equal(_native(patch, sample[:8]), ref[:8]) and torch.equal(
                        dot.run(sample, w, b, (8, 8)), ref
                    )
                if plan["tile8"]:
                    plan[name] = (8, 8)
                    return dot.run(x, w, b, plan[name])
            ref = grouped_patch(patch, x)
            plan[name] = dot.choose(x, w, b, ref, warp > 1)
            return ref
        if plan[name] is not None:
            return dot.run(x, w, b, plan[name])
    if key not in plan:
        p = x.size(0)
        if (
            p not in plan
            and torch.__version__.startswith("2.9.0+cu128")
            and torch.cuda.get_device_capability(x.device) == (12, 0)
        ):
            # slow_conv3d uses one GEMV per patch on this stack. The patch
            # count does not enter that GEMV. Avoid ~1.16M scalar copies on
            # the first call, retaining the same reference for every dot.
            ref = _per_patch(x, w, b)
            if torch.equal(ref[:8], _native(patch, x[:8])):
                plan[p] = "single_gemv"
            else:
                ref = patch(x)
        else:
            ref = patch(x)
        try:
            candidate = _tst(x, w, b)
        except AttributeError:
            candidate = None
        plan[key] = "tst" if candidate is not None and torch.equal(ref, candidate) else "original"
        return ref
    if plan[key] == "tst":
        y = _tst(x, w, b)
        if y is not None:
            return y
    return patch(x)


def _native(patch, x):
    return patch.proj(
        x.view(-1, patch.in_channels, patch.temporal_patch_size, patch.patch_size, patch.patch_size)
    ).view(-1, patch.embed_dim)


_IMPL = {"strided_gemv": _batched, "column_gemv": _column, "cublas_nn": _nn, "single_gemv": _per_patch}


def _project(patch, x):
    plan = patch._projection_plan
    w = patch.proj.weight.flatten(1)
    b = patch.proj.bias
    x = x.reshape(-1, w.shape[1]).to(w.dtype).contiguous()
    p = x.size(0)
    if p not in plan:
        # Use the entire first real input, once per shape, during graph warm-up.
        # On another cuDNN/torch build an unmatched projection stays native.
        ref = _native(patch, x)
        for name, method in _IMPL.items():
            y = method(x, w, b)
            if y is not None and torch.equal(ref, y):
                plan[p] = name
                break
        else:
            plan[p] = "conv3d"
        return ref
    key = plan[p]
    return _IMPL[key](x, w, b) if key in _IMPL else _native(patch, x)


def _replace(module, name, child):
    # Only copy the containers on the path to patch_embed. All parameters
    # are shared and all native entry points remain callable on the owner.
    result = copy(module)
    result._modules = module._modules.copy()
    setattr(result, name, child)
    return result


def projected_runner(source):
    if hasattr(source, "_vla_original"):
        return source
    model = source.model
    vision = model.vit_model
    tower = vision.vision_model
    orig = tower.patch_embed
    op = orig.proj
    shape = (orig.temporal_patch_size, orig.patch_size, orig.patch_size)
    if (
        op.kernel_size != shape
        or op.stride != shape
        or op.groups != 1
        or op.bias is None
        or any(op.padding)
        or op.dilation != (1, 1, 1)
        or op.weight.dtype != torch.bfloat16
    ):
        return source
    patch = copy(orig)
    patch._projection_plan = _plans.setdefault(orig, {})
    patch.forward = MethodType(_project, patch)
    fast = copy(source)
    fast._vla_original = source
    fast._vla_projection = patch._projection_plan
    fast.model = _replace(
        model, "vit_model", _replace(vision, "vision_model", _replace(tower, "patch_embed", patch))
    )
    return fast
