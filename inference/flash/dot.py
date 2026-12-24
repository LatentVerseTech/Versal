"""An ordered dot product for sm_120's 1x1536 GEMV projection."""

from functools import lru_cache
import ctypes as c
import torch


@lru_cache(maxsize=1)
def load():
    from .extensions import build

    target = build("dot.cu")
    fn = c.CDLL(str(target)).project
    fn.argtypes = [c.c_void_p] * 4 + [c.c_int, c.c_void_p] + [c.c_int] * 2
    fn.restype = None
    return fn


def run(x, w, b, config):
    y = x.new_empty((x.size(0), 1152))
    load()(
        x.data_ptr(),
        w.data_ptr(),
        b.data_ptr(),
        y.data_ptr(),
        len(x),
        torch.cuda.current_stream().cuda_stream,
        *config,
    )
    return y


def choose(x, w, b, ref, tiles):
    from .lt import elapsed_us

    if (
        w.shape != (1152, 1536)
        or x.shape[1] != 1536
        or b.shape != (1152,)
        or x.dtype != torch.bfloat16
        or not all(a.is_contiguous() and a.dtype == x.dtype for a in (x, w, b))
    ):
        return
    candidates = [(1, 1)]
    if tiles:
        candidates.extend([(2, 2), (2, 4), (4, 2), (4, 4), (4, 8), (8, 4), (8, 8), (8, 2), (16, 2)])
    scores = []
    for cfg in candidates:
        if len(x) % cfg[0] or not torch.equal(ref, run(x, w, b, cfg)):
            continue
        scores.append((elapsed_us(lambda: run(x, w, b, cfg)), cfg))
    if scores:
        return min(scores)[1]
