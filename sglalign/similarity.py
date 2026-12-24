"""Hybrid similarity facade over sglalign.metrics."""

from __future__ import annotations

from sglalign._types import SimilarityResult
from sglalign.metrics import (
    _DEF_CHAR_TH,
    HybridMetric,
    cache_clear as cacheclear,
    cache_info as cacheinfo,
    multiset_dice,
    order_ratio,
)

__all__ = [
    "hybrid_similarity", "hybriddetail", "SimilarityResult",
    "cacheclear", "cacheinfo", "multiset_dice", "order_ratio",
]


def hybrid_similarity(x: str, y: str,
                      char_th: float = _DEF_CHAR_TH) -> float:
    """Scalar similarity in [0, 1] using the default character-set gate."""
    return HybridMetric(char_th).score(x, y)


def hybriddetail(x: str, y: str,
                 char_th: float = _DEF_CHAR_TH) -> SimilarityResult:
    """Structured similarity including the order-analysis channels."""
    return HybridMetric(char_th).detail(x, y)
