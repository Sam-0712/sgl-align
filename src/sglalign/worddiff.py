"""Word-level alignment facade over the word pipeline."""

from __future__ import annotations

from typing import Optional

from sglalign._types import WordDiffBlock, WordDiffResult
from sglalign.contracts import CompareConfig
from sglalign.kernel import CompareEngine
from sglalign.pipeline import Document, Pipeline, RunContext
from sglalign.plugins.align import AlignPlugin
from sglalign.plugins.render import (
    WordRenderPlugin, detect_word_moves, detect_word_moves_exact, word_blocks,
    _char_diff,
)
from sglalign.plugins.segment import (
    Segmenter, WordSegmentPlugin, default_word_segmenter, split_punctuation,
)

# Deprecated aliases.
_default_segment = default_word_segmenter
_split_punct = split_punctuation
_detect_word_moves = detect_word_moves_exact
_merge_pairs = word_blocks

__all__ = ["word_align", "Segmenter", "default_word_segmenter", "word_blocks"]


def word_align(
    src: str,
    tgt: str,
    *,
    segmenter: Optional[Segmenter] = None,
    gap_open: float = -1.5,
    gap_extend: float = -0.2,
    mm_th: float = 0.5,
    detect_moves: bool = False,
    move_mode: str = "exact",
) -> WordDiffResult:
    """Align two texts at word level.

    ``move_mode="exact"`` (default) reproduces the 5.x detector; ``"bag"``
    matches moved blocks by order-invariant similarity and ignores punctuation.
    """
    seg: Segmenter = segmenter or default_word_segmenter
    sw = seg(src) if src else []
    tw = seg(tgt) if tgt else []

    if not sw and not tw:
        return WordDiffResult(blocks=[])
    if not sw:
        return WordDiffResult(blocks=[
            WordDiffBlock("insert", None, tgt, [], tw, _char_diff(None, tgt))])
    if not tw:
        return WordDiffResult(blocks=[
            WordDiffBlock("delete", src, None, sw, [], _char_diff(src, None))])

    cfg = CompareConfig(gap_open=gap_open, gap_extend=gap_extend, mm_th=mm_th)
    engine = CompareEngine(cfg)
    pipeline = Pipeline([
        WordSegmentPlugin(),
        AlignPlugin(linear=False),
        WordRenderPlugin(detect_moves=detect_moves, move_mode=move_mode),
    ], name="word")
    art = pipeline.run(
        Document(src, tgt, "word"),
        RunContext(engine=engine, config=cfg, segmenter=seg))
    return art.blocks
