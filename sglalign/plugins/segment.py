"""Sentence and word segmentation stages."""

from __future__ import annotations

import re
from typing import Callable

from sglalign._types import Segments
from sglalign.contracts import ArtifactKind, PluginSpec

Segmenter = Callable[[str], list[str]]

#: Characters that always become standalone tokens.
SEP_PUNCT_RE = re.compile(
    r'[\u3000-\u303f'   # CJK punctuation
    r'\uff00-\uffef'    # full-width forms
    r'.,!?;:"\'\(\)\[\]\{\}]+'
)


def split_punctuation(words: list[str]) -> list[str]:
    """Split punctuation glued to word boundaries into its own tokens."""
    out: list[str] = []
    for w in words:
        for part in re.split(f'({SEP_PUNCT_RE.pattern})', w):
            if part:
                out.append(part)
    return out


def default_word_segmenter(text: str) -> list[str]:
    """jieba segmentation with English-run preservation."""
    jieba = _get_jieba()
    words = jieba.lcut(text)
    out: list[str] = []
    buf = ""
    for w in words:
        if w.isspace():
            if buf:
                out.append(buf)
                buf = ""
            continue
        if re.fullmatch(r'[a-zA-Z0-9]+', w):
            buf += w
        else:
            if buf:
                out.append(buf)
                buf = ""
            out.append(w)
    if buf:
        out.append(buf)
    return split_punctuation(out)


_jieba = None


def _get_jieba():
    """Lazy import so jieba stays an optional dependency."""
    global _jieba
    if _jieba is None:
        try:
            import jieba as _j
        except ImportError:
            raise ImportError(
                "jieba is required for word alignment.  "
                "Install with: pip install jieba") from None
        _j.setLogLevel(20)
        _jieba = _j
    return _jieba


class SentenceSegmentPlugin:
    """Split the raw document into sentences."""

    spec = PluginSpec(
        name="segment.sentence",
        requires=frozenset(),
        produces=frozenset({ArtifactKind.SEGMENTS}),
    )

    def run(self, ctx, art, doc) -> None:  # noqa: D102 - see class docstring
        from sglalign.segmentation import splitsents

        art.segments = Segments(splitsents(doc.source), splitsents(doc.target),
                                "sentence")


class WordSegmentPlugin:
    """Split the raw document into jieba tokens."""

    spec = PluginSpec(
        name="segment.word",
        requires=frozenset(),
        produces=frozenset({ArtifactKind.SEGMENTS}),
    )

    def run(self, ctx, art, doc) -> None:
        seg: Segmenter = ctx.segmenter or default_word_segmenter
        art.segments = Segments(seg(doc.source), seg(doc.target), "word")


__all__ = [
    "SentenceSegmentPlugin", "WordSegmentPlugin",
    "default_word_segmenter", "split_punctuation", "SEP_PUNCT_RE", "Segmenter",
]
