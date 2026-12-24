"""CompareEngine: metric registry, matrix cache, alignment factories."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from sglalign._types import AlignmentResult, MetricResult
from sglalign.contracts import CompareConfig, DefaultPolicy, Metric, CompositePolicy
from sglalign.metrics import default_metrics

ScoreFn = Callable[[Any, Any], float]

# Matrix construction (the single implementation)


def similarity_matrix(source: Sequence[Any], target: Sequence[Any],
                      score: ScoreFn, n_workers: int | None = None) -> np.ndarray:
    """Dense similarity matrix; the only implementation."""
    n, m = len(source), len(target)
    mat = np.zeros((n, m), dtype=np.float64)
    if n == 0 or m == 0:
        return mat

    if n_workers is not None and n_workers >= 2 and m >= n_workers:
        chunk = max(1, m // n_workers)
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = {}
            for i, s1 in enumerate(source):
                for start in range(0, m, chunk):
                    end = min(start + chunk, m)
                    futures[(i, start)] = pool.submit(
                        _score_chunk, s1, list(target[start:end]), score)
            for (i, start), fut in futures.items():
                end = min(start + chunk, m)
                mat[i, start:end] = fut.result()
        return mat

    for i, s1 in enumerate(source):
        mat[i] = [score(s1, s2) for s2 in target]
    return mat


def _score_chunk(si: Any, chunk: list[Any], score: ScoreFn) -> np.ndarray:
    return np.array([score(si, sj) for sj in chunk], dtype=np.float64)

# Engine


class CompareEngine:
    """Registry, cache and factories for pairwise comparison."""

    def __init__(self, config: CompareConfig | None = None,
                 metrics: Iterable[Metric] | None = None,
                 policy: CompositePolicy | None = None) -> None:
        self.config = config or CompareConfig()
        self.policy = policy or DefaultPolicy()
        self._metrics: dict[str, Metric] = {}
        for metric in default_metrics().values():
            self.register(metric)
        if metrics is not None:
            for metric in metrics:
                self.register(metric)
        self._cache: OrderedDict[tuple[str, tuple, tuple], np.ndarray] = OrderedDict()
        self._hits = 0
        self._misses = 0

    # -- registry ---------------------------------------------------------

    def register(self, metric: Metric) -> None:
        if not getattr(metric, "name", None):
            raise ValueError("metric must expose a non-empty 'name'")
        if not hasattr(metric, "score"):
            raise TypeError(f"metric {metric.name!r} must implement score(a, b)")
        self._metrics[metric.name] = metric

    def metric(self, name: str = "hybrid") -> Metric:
        try:
            return self._metrics[name]
        except KeyError:
            raise KeyError(
                f"unknown metric {name!r}; registered: {sorted(self._metrics)}"
            ) from None

    @property
    def metric_names(self) -> list[str]:
        return sorted(self._metrics)

    # -- scoring ----------------------------------------------------------

    def sim(self, a: Any, b: Any, metric: str = "hybrid") -> float:
        """Scalar similarity through the composite policy."""
        return self.policy.combine(self.metric(metric)(a, b), {})

    def explain(self, a: Any, b: Any, metric: str = "hybrid") -> MetricResult:
        """Structured similarity, including intermediate channels."""
        return self.metric(metric)(a, b)

    def score_fn(self, metric: str = "hybrid") -> ScoreFn:
        """A plain float callable suitable for DP kernels."""
        return self.metric(metric).score

    # -- matrices ---------------------------------------------------------

    def matrix(self, source: Sequence[Any], target: Sequence[Any],
               metric: str = "hybrid",
               n_workers: int | None = None) -> np.ndarray:
        """Cached similarity matrix.  The returned array must not be mutated."""
        key = (metric, _signature(source), _signature(target))
        cached = self._cache.get(key)
        if cached is not None:
            self._hits += 1
            self._cache.move_to_end(key)
            return cached
        self._misses += 1
        mat = similarity_matrix(source, target, self.score_fn(metric),
                                self.config.n_workers if n_workers is None else n_workers)
        self._cache[key] = mat
        while len(self._cache) > self.config.max_cache_entries:
            self._cache.popitem(last=False)
        return mat

    # -- alignment --------------------------------------------------------

    def align(self, seq1: Sequence[Any], seq2: Sequence[Any], *,
              metric: str = "hybrid", linear: bool | None = None,
              config: CompareConfig | None = None) -> AlignmentResult:
        """Global alignment through the registered metric.

        Delegates to :class:`sglalign.aligner.Aligner` (lazily imported to keep the
        kernel free of a hard dependency on the aligner implementation).
        """
        from sglalign.aligner import Aligner

        cfg = config or self.config
        aligner = Aligner(gap_open=cfg.gap_open, gap_extend=cfg.gap_extend,
                          mm_th=cfg.mm_th, n_workers=cfg.n_workers)
        return aligner.align(seq1, seq2, self.score_fn(metric), linear=linear)

    def aligner(self, config: CompareConfig | None = None, **overrides: Any):
        """Build a configured :class:`Aligner` (lazily imported)."""
        from sglalign.aligner import Aligner

        cfg = (config or self.config).with_(**overrides)
        return Aligner(gap_open=cfg.gap_open, gap_extend=cfg.gap_extend,
                       mm_th=cfg.mm_th, n_workers=cfg.n_workers)

    # -- diagnostics ------------------------------------------------------

    def clear(self) -> None:
        self._cache.clear()

    def stats(self) -> dict[str, int]:
        return {"cache_hits": self._hits, "cache_misses": self._misses,
                "cache_entries": len(self._cache),
                "metrics": len(self._metrics)}

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return (f"CompareEngine(metrics={self.metric_names}, "
                f"cache={len(self._cache)}, policy={self.policy.name!r})")


def _signature(seq: Sequence[Any]) -> tuple:
    """Hashable, order-sensitive identity of a sequence."""
    return tuple(seq)


__all__ = ["CompareEngine", "similarity_matrix", "ScoreFn"]
