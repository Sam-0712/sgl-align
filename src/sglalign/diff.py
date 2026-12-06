"""Sentence-level diff facade."""

from __future__ import annotations

from typing import Any, Callable, Optional

from sglalign._types import AlignedPair, CharDiff, DiffBlock, RichDiffResult
from sglalign.chardiff import CharLevelAligner, chardiff, char_similarity
from sglalign.plugins.render import sentence_blocks

SimilarityFunc = Callable[[Any, Any], float]

# Legacy private name.
_char_sim = char_similarity

__all__ = [
    "CharLevelAligner", "chardiff", "char_similarity", "richdiff",
    "SimilarityFunc", "DiffBlock", "CharDiff",
]


def richdiff(
    alignment_result: list[AlignedPair],
    similarity_func: Optional[SimilarityFunc] = None,
    anchor_threshold: float = 0.80,
    **kwargs: Any,
) -> RichDiffResult:
    """Render aligned pairs into sentence-level blocks."""
    return sentence_blocks(alignment_result, similarity_func,
                           anchor_threshold, moves=kwargs.get("moves"))
