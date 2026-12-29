"""Small, dependency-free helpers for latency and fp32-vs-int8 comparisons."""
from __future__ import annotations

import statistics
import time
from typing import Callable, Dict, List

import numpy as np


def latency_stats(fn: Callable[[], object], runs: int = 30, warmup: int = 3) -> Dict[str, float]:
    """Call `fn` repeatedly; return p50/p95/p99/mean in milliseconds."""
    for _ in range(warmup):
        fn()
    samples: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000)
    samples.sort()

    def pct(p: float) -> float:
        return samples[min(len(samples) - 1, int(round(p / 100 * (len(samples) - 1))))]

    return {"p50_ms": pct(50), "p95_ms": pct(95), "p99_ms": pct(99), "mean_ms": statistics.fmean(samples), "runs": runs}


def cosine_agreement(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Row-wise cosine similarity between two embedding matrices of the same texts."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    num = (a * b).sum(axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cos = num / np.where(den == 0, 1, den)
    return {"mean_cosine": float(cos.mean()), "min_cosine": float(cos.min())}


def topk_overlap(a: np.ndarray, b: np.ndarray, corpus: np.ndarray, k: int = 5) -> float:
    """
    Of the k nearest corpus items to each row of `a` vs `b`, what fraction agree?
    The number that actually matters for search quality (1.0 = identical rankings).
    """
    def top(q):
        return np.argsort(-(q @ corpus.T), axis=1)[:, :k]

    ta, tb = top(np.asarray(a)), top(np.asarray(b))
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(ta, tb)]))
