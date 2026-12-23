"""Deterministic episode sampling and bounded-memory weighted float32 quantiles."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np


def sampling_policy(ratio: float, min_episodes: int = 128, seed: int = 42) -> dict:
    if not math.isfinite(ratio) or not 0 < ratio <= 1:
        raise ValueError("Statistics sample ratio must be in (0, 1]")
    if (type(min_episodes) is not int or type(seed) is not int
            or min_episodes < 1 or seed < 0):
        raise ValueError("Statistics min episodes must be positive and seed nonnegative")
    if ratio == 1:
        return {"mode": "all"}
    return dict(version=1, mode="episode_uniform", ratio=float(ratio),
                min_episodes=int(min_episodes), seed=int(seed),
                global_weighting="inverse_episode_inclusion",
                global_quantile="weighted_float32_inverted_cdf")


def select_episodes(lengths: dict[int, int], source_name: str, policy: dict | None):
    ids = np.asarray(sorted(lengths), dtype=np.int64)
    count = len(ids)
    if not count:
        raise ValueError(f"No episodes available for statistics: {source_name}")
    if policy is None or policy["mode"] == "all":
        return dict(lengths), None
    sample_count = min(count, max(policy["min_episodes"], math.ceil(count*policy["ratio"])))
    digest = hashlib.sha256(f"{policy['seed']}:{source_name}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:16], "little"))
    selected_ids = np.sort(rng.choice(ids, size=sample_count, replace=False)).tolist()
    selected = {int(i): lengths[int(i)] for i in selected_ids}
    metadata = dict(population_episodes=count, sampled_episodes=sample_count,
                    population_frames=sum(lengths.values()), sampled_frames=sum(selected.values()),
                    inclusion_weight=count/sample_count, episode_ids=selected_ids)
    return selected, metadata


def sampling_matches(statistics: dict, expected: dict | None) -> bool:
    """No requested policy lets training reuse either a full or approved sampled cache."""
    metadata = statistics.get("statistics_sampling")
    if metadata is None:
        return expected is None or expected == {"mode": "all"}
    if not isinstance(metadata, dict):
        return False
    try:
        policy = metadata["policy"]
        if policy != sampling_policy(policy["ratio"], policy["min_episodes"], policy["seed"]):
            return False
        if expected is not None and policy != expected:
            return False
        sources = metadata["sources"]
        if not isinstance(sources, dict) or not sources or set(sources) != set(statistics["source_slot_configs"]):
            return False
        for name, source in sources.items():
            if not isinstance(source, dict):
                return False
            population, count = source["population_episodes"], source["sampled_episodes"]
            if not (isinstance(population, int) and isinstance(count, int) and 0 < count <= population):
                return False
            if count != min(population, max(policy["min_episodes"], math.ceil(population*policy["ratio"]))):
                return False
            ids = source["episode_ids"]
            if (not isinstance(ids, list) or len(ids) != count
                    or any(type(i) is not int or i < 0 for i in ids)
                    or ids != sorted(set(ids))):
                return False
            if set(ids) & set(statistics.get("source_excluded_episode_ids", {}).get(name, [])):
                return False
            if not (isinstance(source["population_frames"], int)
                    and isinstance(source["sampled_frames"], int)
                    and 0 < source["sampled_frames"] <= source["population_frames"]):
                return False
            if not math.isclose(source["inclusion_weight"], population/count):
                return False
        return True
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return False


def _ordered_chunks(paths, chunk_items=1_048_576):
    for path in paths:
        if Path(path).stat().st_size % 4:
            raise ValueError(f"Invalid float32 statistics spool: {path}")
        with open(path, "rb") as stream:
            while True:
                values = np.fromfile(stream, dtype=np.float32, count=chunk_items)
                if not len(values):
                    break
                if not np.isfinite(values).all():
                    raise ValueError(f"Non-finite statistics spool: {path}")
                bits = values.view(np.uint32)
                # This unsigned ordering is monotonic for all finite float32s.
                yield np.where(bits & np.uint32(0x80000000), ~bits,
                               bits ^ np.uint32(0x80000000)).astype(np.uint32)


def weighted_spool_quantiles(parts_by_source: dict[int, list[str]], weights: list[float],
                             quantiles=(0.01, 0.99)) -> tuple[np.ndarray, int, float]:
    """Exact inverse-CDF of the weighted *sample*, not an exact population estimate.

    Two 16-bit radix histogram passes find the float32 order statistics without
    allocating/sorting an entire component or repeating samples N/n times.
    Integer source histograms are weighted only after accumulation, so changing
    the number of worker shards does not change floating-point summation order.
    """
    high = np.zeros(65536, dtype=np.float64)
    count = 0
    for source in sorted(parts_by_source):
        weight = float(weights[source])
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Statistics inclusion weights must be finite and positive")
        histogram = np.zeros(65536, dtype=np.int64)
        for keys in _ordered_chunks(parts_by_source[source]):
            histogram += np.bincount((keys >> 16).astype(np.int64), minlength=65536)
        count += int(histogram.sum())
        high += histogram*weight
    cumulative = high.cumsum()
    total = float(cumulative[-1])
    qs = np.asarray(quantiles, dtype=np.float64)
    if not count or np.any(~np.isfinite(qs)) or np.any(qs <= 0) or np.any(qs > 1):
        raise ValueError("Weighted quantiles require samples and probabilities in (0, 1]")
    targets = qs*total
    buckets = np.searchsorted(cumulative, targets, side="left")
    unique_buckets = sorted(set(buckets.tolist()))
    low = {bucket: np.zeros(65536, dtype=np.float64) for bucket in unique_buckets}
    for source in sorted(parts_by_source):
        histograms = {bucket: np.zeros(65536, dtype=np.int64) for bucket in unique_buckets}
        for keys in _ordered_chunks(parts_by_source[source]):
            upper = keys >> 16
            for bucket in unique_buckets:
                selected = keys[upper == bucket] & np.uint32(65535)
                histograms[bucket] += np.bincount(selected.astype(np.int64), minlength=65536)
        for bucket in unique_buckets:
            low[bucket] += histograms[bucket]*weights[source]
    result = []
    for bucket, target in zip(buckets, targets):
        preceding = cumulative[bucket-1] if bucket else 0.0
        tail = np.searchsorted(low[int(bucket)].cumsum(), target-preceding, side="left")
        # Round-off at the bucket's right boundary must not select an empty bin.
        tail = min(int(tail), int(np.flatnonzero(low[int(bucket)])[-1]))
        key = np.uint32((int(bucket) << 16) | tail)
        bits = key ^ np.uint32(0x80000000) if key & np.uint32(0x80000000) else ~key
        result.append(np.asarray(bits).view(np.float32).item())
    return np.asarray(result, dtype=np.float32), count, total
