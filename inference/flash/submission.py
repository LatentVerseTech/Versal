"""One native CUDA launch from pinned input buffers through the last D2H.

Child graphs retain PyTorch ownership of intermediate storage. CUDA clones the
same step topology ten times. Its input index and the updated action buffer are
shared by the ten children and initialized on every request. There are no RNG
operations in a child graph. The caller supplies fresh noise on every replay.
"""

import ctypes as c
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def runtime():
    cuda = c.CDLL("libcudart.so.13")
    p = c.c_void_p
    node = c.POINTER(p)
    dim = c.c_size_t
    cuda.cudaGraphCreate.argtypes = [node, c.c_uint]
    cuda.cudaGraphAddChildGraphNode.argtypes = [node, p, node, dim, p]
    cuda.cudaGraphAddMemcpyNode1D.argtypes = [node, p, node, dim, p, p, dim, c.c_int]
    cuda.cudaGraphInstantiateWithFlags.argtypes = [node, p, c.c_ulonglong]
    cuda.cudaGraphDestroy.argtypes = [p]
    cuda.cudaGraphExecDestroy.argtypes = [p]
    cuda.cudaGraphUpload.argtypes = [p, p]
    cuda.cudaGraphLaunch.argtypes = [p, p]
    cuda.cudaGetErrorString.argtypes = [c.c_int]
    cuda.cudaGetErrorString.restype = c.c_char_p
    return cuda


def require(status):
    if status:
        raise RuntimeError("CUDA graph composition failed: " + runtime().cudaGetErrorString(status).decode())


class Submission:
    """One executable per plan. No changes to CUDA graph capture in the host application."""

    def __init__(self, inputs, stages, result, host):
        self.cuda = cuda = runtime()
        self.exec = c.c_void_p()
        graph = c.c_void_p()
        require(cuda.cudaGraphCreate(c.byref(graph), 0))
        try:
            heads = (c.c_void_p * len(inputs))()
            for i, (source, target) in enumerate(inputs):
                node = c.c_void_p()
                require(
                    cuda.cudaGraphAddMemcpyNode1D(
                        c.byref(node), graph, None, 0, target.data_ptr(), source.data_ptr(), source.nbytes, 1
                    )
                )
                heads[i] = node.value
            for stage in stages:
                node = c.c_void_p()
                require(
                    cuda.cudaGraphAddChildGraphNode(
                        c.byref(node), graph, heads, len(heads), stage.graph.raw_cuda_graph()
                    )
                )
                heads = (c.c_void_p * 1)(node.value)
            out = c.c_void_p()
            require(
                cuda.cudaGraphAddMemcpyNode1D(
                    c.byref(out), graph, heads, 1, host.data_ptr(), result.data_ptr(), result.nbytes, 2
                )
            )
            require(cuda.cudaGraphInstantiateWithFlags(c.byref(self.exec), graph, 0))
            require(cuda.cudaGraphUpload(self.exec, torch.cuda.current_stream().cuda_stream))
        finally:
            cuda.cudaGraphDestroy(graph)

    def replay(self):
        stream = torch.cuda.current_stream()
        require(self.cuda.cudaGraphLaunch(self.exec, stream.cuda_stream))
        stream.synchronize()

    def close(self):
        if self.exec:
            require(self.cuda.cudaGraphExecDestroy(self.exec))
            self.exec = None

    def __del__(self):
        if getattr(self, "exec", None):
            self.cuda.cudaGraphExecDestroy(self.exec)
