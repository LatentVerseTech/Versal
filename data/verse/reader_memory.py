"""Release unused native allocations at worker sample boundaries only.

Optionally recycles native reader handles, never live samples, RNG or cursors.
Unlike process-wide malloc tuning, this does not affect the training process.
"""
import ctypes
import gc
import json
import os
from pathlib import Path

_WORKER_MAINTENANCE = None


def worker_memory_maintenance():
    """One counter per worker process, shared across all source iterators."""
    global _WORKER_MAINTENANCE
    pid = os.getpid()
    if _WORKER_MAINTENANCE is None or _WORKER_MAINTENANCE[0] != pid:
        _WORKER_MAINTENANCE = (pid, ReaderMemoryMaintenance())
    return _WORKER_MAINTENANCE[1]


def rss_bytes():
    return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def release_unused_memory():
    before = rss_bytes()
    gc.collect()
    import pyarrow as pa
    pa.default_memory_pool().release_unused()
    libc = ctypes.CDLL(None)
    libc.malloc_trim.argtypes = [ctypes.c_size_t]
    libc.malloc_trim.restype = ctypes.c_int
    libc.malloc_trim(0)
    return before, rss_bytes()


class ReaderMemoryMaintenance:
    def __init__(self):
        self.interval = int(os.environ.get("UAM_VERSE_TRIM_EVERY", "0"))
        self.recycle_interval = int(os.environ.get("UAM_VERSE_RECYCLE_EVERY", "0"))
        self.recycle_rss = int(os.environ.get("UAM_VERSE_RECYCLE_RSS_MIB", "0")) * 2**20
        if min(self.interval, self.recycle_interval, self.recycle_rss) < 0:
            raise ValueError("worker memory settings must be nonnegative")
        if self.recycle_rss and not self.interval:
            raise ValueError("RSS-triggered recycle requires periodic maintenance")
        self.samples = 0
        if self.interval or self.recycle_interval:
            from torch.utils.data import get_worker_info
            if get_worker_info() is None:
                raise ValueError("Verse allocator maintenance is worker-only; use num_workers > 0")

    def after_sample(self):
        if not (self.interval or self.recycle_interval):
            return
        self.samples += 1
        scheduled_recycle = self.recycle_interval and self.samples % self.recycle_interval == 0
        if scheduled_recycle or (self.interval and self.samples % self.interval == 0):
            before, after = release_unused_memory()
            recycled = 0
            if scheduled_recycle or (self.recycle_rss and after > self.recycle_rss):
                from .reader import recycle_process_reader_resources
                recycled = recycle_process_reader_resources()
                _, after = release_unused_memory()
            print(
                "VERSE_WORKER_MEMORY "
                + json.dumps(
                    dict(
                        pid=os.getpid(),
                        samples=self.samples,
                        before_MiB=before / 2**20,
                        after_MiB=after / 2**20,
                        recycled_readers=recycled,
                    )
                ),
                flush=True,
            )
