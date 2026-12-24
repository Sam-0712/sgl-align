"""Registered comparison channels: hybrid, bag, char_eq."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import math
from typing import Any, Iterable

import numpy as np

from sglalign._types import MetricResult, SimilarityResult

# Default char-set overlap threshold for the fast pre-filter.
_DEF_CHAR_TH = 0.1

#: Order-profile thresholds, exposed for documentation and tests.
REORDER_BANDS: tuple[tuple[float, str], ...] = (
    (0.15, "none"),
    (0.40, "local"),
    (0.70, "block"),
    (1.01, "global"),
)

# Elementary order statistics


def char_overlap(x: str, y: str) -> float:
    """Cheap gate: ``|set(x) & set(y)| / min(|set(x)|, |set(y)|)``."""
    if not x or not y:
        return 0.0
    sx, sy = set(x), set(y)
    den = min(len(sx), len(sy))
    return len(sx & sy) / den if den > 0 else 0.0


def complexity(s: str) -> float:
    """Character complexity ``C(s) = |set(s)| / |s|``."""
    return len(set(s)) / len(s) if len(s) > 0 else 0.0


def lis_length(values: Iterable[int]) -> int:
    """Length of the longest strictly increasing subsequence (O(n log n))."""
    tails: list[int] = []
    for num in values:
        lo, hi = 0, len(tails)
        while lo < hi:
            mid = (lo + hi) // 2
            if tails[mid] < num:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(tails):
            tails.append(num)
        else:
            tails[lo] = num
    return len(tails)


def aligned_positions(x: str, y: str) -> list[int]:
    """Positions in ``y`` of the characters of ``x``, consumed left to right."""
    ypos: dict[str, list[int]] = {}
    for i, ch in enumerate(y):
        ypos.setdefault(ch, []).append(i)
    ptr = {ch: 0 for ch in ypos}
    out: list[int] = []
    for ch in x:
        if ch in ypos and ptr[ch] < len(ypos[ch]):
            out.append(ypos[ch][ptr[ch]])
            ptr[ch] += 1
    return out


def order_ratio(x: str, y: str) -> float:
    """Order agreement ``ROC(x, y) = LIS(indices) / |indices|`` in ``[0, 1]``."""
    ix = aligned_positions(x, y)
    return 0.0 if not ix else lis_length(ix) / len(ix)


def inversion_stats(x: str, y: str) -> tuple[float, int]:
    """Return ``(1 - ROC, descending-run count)``."""
    ix = aligned_positions(x, y)
    if not ix:
        return 0.0, 0
    rho = 1.0 - lis_length(ix) / len(ix)
    runs = 0
    for a, b in zip(ix, ix[1:]):
        if b < a:
            runs += 1
    return rho, runs


def classify_reorder(rho: float, runs: int = 0) -> str:
    """Reporting label: none / local / block / global."""
    for threshold, label in REORDER_BANDS:
        if rho < threshold:
            if label == "none":
                return "none"
            if label == "local":
                return "local" if runs > 1 else "block"
            return label
    return "global"


def multiset_dice(x: str, y: str) -> float:
    """Order-invariant multiset Dice over characters."""
    if not x and not y:
        return 1.0
    if not x or not y:
        return 0.0
    cx, cy = Counter(x), Counter(y)
    inter = sum((cx & cy).values())
    return 2.0 * inter / (len(x) + len(y))

# Legacy hybrid similarity (numerically frozen)


def _safe_div(a: float, b: float) -> float:
    return a / b if b != 0.0 else 0.0


def _dice_pos(x: str, y: str, n: int) -> tuple[float, list[int], list[int]]:
    gx = [x[i:i + n] for i in range(len(x) - n + 1)] if len(x) >= n else []
    gy = [y[i:i + n] for i in range(len(y) - n + 1)] if len(y) >= n else []
    cx: dict[str, list[int]] = {}
    cy: dict[str, list[int]] = {}
    for i, g in enumerate(gx):
        cx.setdefault(g, []).append(i)
    for i, g in enumerate(gy):
        cy.setdefault(g, []).append(i)
    ov = 0
    px: list[int] = []
    py: list[int] = []
    for g in cx:
        if g in cy:
            c = min(len(cx[g]), len(cy[g]))
            ov += c
            px.extend(cx[g][:c])
            py.extend(cy[g][:c])
    return _safe_div(2.0 * ov, len(gx) + len(gy)), px, py


def _dispersion(positions: list[int], text_len: int) -> float:
    if len(positions) <= 1:
        return 0.5
    std = float(np.std(positions, ddof=0))
    return min(std / (text_len / 2.0 + 1e-9), 1.0)


def _weights(order: int) -> list[float]:
    if order <= 1:
        return [1.0]
    w = [1.0 / (k * math.log(k + 1)) for k in range(1, order + 1)]
    total = sum(w)
    return [v / total for v in w] if total > 0 else [1.0 / order] * order


def _lcs_ratio(x: str, y: str) -> float:
    n, m = len(x), len(y)
    if n * m == 0:
        return 0.0
    prev = [0] * (m + 1)
    for i in range(1, n + 1):
        cur = [0] * (m + 1)
        xi = x[i - 1]
        for j in range(1, m + 1):
            cur[j] = prev[j - 1] + 1 if xi == y[j - 1] else max(prev[j], cur[j - 1])
        prev = cur
    return (2.0 * prev[m]) / (n + m)


@lru_cache(maxsize=4096)
def _cached(x: str, y: str) -> tuple[float, ...]:
    return compute_raw(x, y)


def compute_raw(x: str, y: str) -> tuple[float, ...]:
    """Hybrid similarity plus intermediate channels (12-tuple)."""
    if not x or not y:
        return (0.0,) * 12

    n_min = min(len(x), len(y))
    n_max = max(len(x), len(y))
    alphabet = len(set(x) | set(y))
    cplx = (complexity(x) + complexity(y)) / 2.0
    order = max(1, n_min.bit_length() - 1)
    w = _weights(order)

    dice_sum = 0.0
    all_px: list[int] = []
    all_py: list[int] = []
    match_cnt = 0
    log_len = (math.log(len(x) + 1) + math.log(len(y) + 1)) / 2.0 + 1.0

    for i, k in enumerate(range(1, order + 1)):
        ds, px, py = _dice_pos(x, y, k)
        dice_sum += w[i] * ds
        if k == 1:
            match_cnt = len(px)
        if k <= log_len:
            all_px.extend(px)
            all_py.extend(py)

    lcs = _lcs_ratio(x, y)
    roc = order_ratio(x, y)

    ln_min = math.log(n_min + 1)
    ln_ctx = math.log(n_max + alphabet + 1)
    sr = _safe_div(ln_min, ln_ctx) * cplx
    base = dice_sum * (1.0 - sr) + lcs * sr

    if all_px and all_py:
        dx = _dispersion(all_px, len(x))
        dy = _dispersion(all_py, len(y))
        dc = 1.0 - abs(dx - dy)
    else:
        dc = 0.0

    er = 1.0 / (alphabet + 1.0)
    cf = _safe_div(match_cnt / n_min - er, 1.0 - er)
    dw = max(0.0, cf) * cplx
    lr = roc ** (1.0 / (cplx + 1e-9))
    gm = _safe_div(ln_min, math.log(n_max + 1))
    lp = (n_min / n_max) ** gm

    final = lp * lr * (base + dc * dw) / (1.0 + dw)
    return (final, dice_sum, lcs, roc, cplx, cplx,
            order, sr, lr, lp, dc, cf)

# Metric implementations


class HybridMetric:
    """The order-sensitive hybrid similarity channel (``name="hybrid"``)."""

    name = "hybrid"
    invariant = False

    def __init__(self, char_th: float = _DEF_CHAR_TH) -> None:
        self.char_th = char_th

    def score(self, a: Any, b: Any) -> float:
        if self.char_th > 0.0 and char_overlap(a, b) < self.char_th:
            return 0.0
        return round(float(_cached(a, b)[0]), 4)

    def __call__(self, a: Any, b: Any) -> MetricResult:
        if self.char_th > 0.0 and char_overlap(a, b) < self.char_th:
            return MetricResult(score=0.0, channels={"gated": 1.0})
        r = _cached(a, b)
        return MetricResult(
            score=round(float(r[0]), 4),
            channels={
                "dice": r[1], "lcs": r[2], "roc": r[3],
                "complexity": r[4], "struct_ratio": r[7],
                "logic_reward": r[8], "len_penalty": r[9],
                "dispersion": r[10], "confidence": r[11],
                "n_gram_order": float(r[6]),
            },
        )

    def detail(self, a: str, b: str) -> SimilarityResult:
        """Full :class:`SimilarityResult`, including order-analysis channels."""
        rho, runs = inversion_stats(a, b)
        if self.char_th > 0.0 and char_overlap(a, b) < self.char_th:
            return SimilarityResult(
                score=0.0, dice_score=0.0, lcs_score=0.0, roc_score=0.0,
                complexity_a=0.0, complexity_b=0.0, n_gram_order=0,
                n_gram_weights={}, logic_reward=0.0, len_penalty=0.0,
                dispersion_consistency=0.0, struct_ratio=0.0, confidence=0.0,
                bag_score=round(multiset_dice(a, b), 4),
                reorder_ratio=round(rho, 4),
                reorder_kind=classify_reorder(rho, runs),
            )
        r = _cached(a, b)
        cpx = complexity(a)
        cpy = complexity(b)
        order = int(r[6])
        w = _weights(order)
        return SimilarityResult(
            score=round(r[0], 4), dice_score=round(r[1], 4),
            lcs_score=round(r[2], 4), roc_score=round(r[3], 4),
            complexity_a=round(cpx, 4), complexity_b=round(cpy, 4),
            n_gram_order=order,
            n_gram_weights={k + 1: round(v, 4) for k, v in enumerate(w)},
            logic_reward=round(r[8], 4), len_penalty=round(r[9], 4),
            dispersion_consistency=round(r[10], 4),
            struct_ratio=round(r[7], 4), confidence=round(r[11], 4),
            bag_score=round(multiset_dice(a, b), 4),
            reorder_ratio=round(rho, 4),
            reorder_kind=classify_reorder(rho, runs),
        )


class BagMetric:
    """Order-invariant multiset Dice channel (``name="bag"``)."""

    name = "bag"
    invariant = True

    def score(self, a: Any, b: Any) -> float:
        return round(multiset_dice(a, b), 4)

    def __call__(self, a: Any, b: Any) -> MetricResult:
        if not a and not b:
            return MetricResult(score=1.0, channels={"matched": 0.0})
        if not a or not b:
            return MetricResult(score=0.0, channels={"matched": 0.0})
        cx, cy = Counter(a), Counter(b)
        inter = sum((cx & cy).values())
        return MetricResult(
            score=round(2.0 * inter / (len(a) + len(b)), 4),
            channels={
                "matched": float(inter),
                "len_ratio": min(len(a), len(b)) / max(len(a), len(b)),
            },
        )


class CharEqMetric:
    """Indicator equality channel (``name="char_eq"``), used by char diffs."""

    name = "char_eq"
    invariant = True

    def score(self, a: Any, b: Any) -> float:
        return 1.0 if a == b else 0.0

    def __call__(self, a: Any, b: Any) -> MetricResult:
        return MetricResult(score=self.score(a, b))


class FunctionMetric:
    """Adapter for a plain ``f(a, b) -> float`` callable."""

    invariant = False

    def __init__(self, name: str, fn) -> None:
        if not callable(fn):
            raise TypeError("fn must be callable")
        self.name = name
        self._fn = fn

    def score(self, a: Any, b: Any) -> float:
        return float(self._fn(a, b))

    def __call__(self, a: Any, b: Any) -> MetricResult:
        return MetricResult(score=self.score(a, b))


#: Channels registered by :func:`default_metrics`.
def default_metrics() -> dict[str, Any]:
    return {
        HybridMetric.name: HybridMetric(),
        BagMetric.name: BagMetric(),
        CharEqMetric.name: CharEqMetric(),
    }


def cache_clear() -> None:
    _cached.cache_clear()


def cache_info():
    return _cached.cache_info()


__all__ = [
    "HybridMetric", "BagMetric", "CharEqMetric", "default_metrics",
    "compute_raw", "multiset_dice", "order_ratio", "inversion_stats",
    "classify_reorder", "lis_length", "aligned_positions", "char_overlap",
    "complexity", "REORDER_BANDS", "cache_clear", "cache_info",
]
