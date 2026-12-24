"""Character-level diff alignment."""

from __future__ import annotations

from sglalign._types import CharDiff
from sglalign.aligner import Aligner


def char_similarity(c1: str, c2: str) -> float:
    """Binary metric: 1.0 on equality, 0.0 otherwise."""
    return 1.0 if c1 == c2 else 0.0


class CharLevelAligner:
    """Character-level diff alignment with symmetric gap penalties."""

    def __init__(self, gap_open: float = -0.8, gap_extend: float = -0.8,
                 mm_th: float = 0.1) -> None:
        self.aligner = Aligner(gap_open=gap_open, gap_extend=gap_extend,
                               mm_th=mm_th, linear=False)

    def align_chars(self, text1: str, text2: str) -> list[CharDiff]:
        """Align two strings, emitting merged ``delete...insert`` clusters."""
        if not text1:
            return [CharDiff(None, c, "insert") for c in text2]
        if not text2:
            return [CharDiff(c, None, "delete") for c in text1]

        raw = self.aligner.align(list(text1), list(text2), char_similarity).pairs
        refined: list[CharDiff] = []
        i, n = 0, len(raw)

        while i < n:
            p = raw[i]
            if p.source and p.target and p.source == p.target:
                refined.append(CharDiff(p.source, p.target, "equal"))
                i += 1
                continue

            orig: list[str] = []
            rew: list[str] = []
            while i < n:
                cp = raw[i]
                if cp.source and cp.target and cp.source == cp.target:
                    break
                if cp.source:
                    orig.append(cp.source)
                if cp.target:
                    rew.append(cp.target)
                i += 1
            for c in orig:
                refined.append(CharDiff(c, None, "delete"))
            for c in rew:
                refined.append(CharDiff(None, c, "insert"))

        return refined


def chardiff(text1: str, text2: str) -> list[CharDiff]:
    """Convenience wrapper over :class:`CharLevelAligner`."""
    return CharLevelAligner().align_chars(text1, text2)


__all__ = ["CharLevelAligner", "chardiff", "char_similarity"]
