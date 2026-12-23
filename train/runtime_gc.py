"""Bound full-GC pauses without changing tensor lifetime or training math."""
from contextlib import contextmanager
import gc
import os


@contextmanager
def preserve_gc_thresholds():
    """Restore process settings even when the training entrypoint raises."""
    original = gc.get_threshold()
    try:
        yield
    finally:
        if gc.get_threshold() != original:
            gc.set_threshold(*original)


class TrainingGarbageCollector:
    """Align generation-2 collection across distributed training ranks.

    Activate lazily after DataLoader workers start. Reference counting and
    automatic generation-0/1 GC remain enabled. Full GC is bounded by the
    step interval, rather than happening independently inside collectives.
    The caller must restore thresholds with ``preserve_gc_thresholds``.
    There is no CUDA cache flush, permanent object freeze or tensor detach.
    """

    def __init__(self, interval, synchronize):
        self.interval = int(interval)
        if self.interval < 0:
            raise ValueError("training GC interval must be non-negative")
        self.synchronize = synchronize
        self.started = False
        self.owner_pid = os.getpid()

    def step(self, step):
        if not self.interval or not gc.isenabled():
            return False
        if os.getpid() != self.owner_pid:
            raise RuntimeError("training GC policy must not run in a worker")
        first = not self.started
        if first:
            young, middle, _ = gc.get_threshold()
            gc.set_threshold(young, middle, 2**31 - 1)
            self.started = True
        if first or step % self.interval == 0:
            self.synchronize()
            gc.collect(2)
            return True
        return False
