"""Diff rendering: sentence blocks and word blocks."""

from __future__ import annotations

import re
from typing import Any, Optional

from sglalign._types import (
    AlignedPair, CharDiff, DiffBlock, RichDiffResult,
    WordDiffBlock, WordDiffResult,
)
from sglalign.chardiff import CharLevelAligner
from sglalign.contracts import ArtifactKind, PluginSpec

_CJK_OR_WORD = re.compile(r'[\w\u4e00-\u9fff]')


def _is_content(text: Optional[str]) -> bool:
    """``False`` for pure punctuation / whitespace tokens."""
    return bool(text) and bool(_CJK_OR_WORD.search(text or ""))

# Sentence level


def sentence_blocks(pairs: list[AlignedPair], similarity_func=None,
                    anchor_threshold: float = 0.80,
                    moves=None) -> RichDiffResult:
    """Build sentence-level blocks; optional ``MovesResult`` enables move blocks."""
    ca = CharLevelAligner()
    move_map = {m.source_index: m for m in moves.moves} if moves else {}

    def anchor(s1, s2) -> bool:
        if not s1 or not s2:
            return False
        return s1 == s2 or (similarity_func is not None
                            and similarity_func(s1, s2) >= anchor_threshold)

    blocks: list[DiffBlock] = []
    i, n = 0, len(pairs)
    src_cursor = 0

    while i < n:
        p = pairs[i]
        si = src_cursor
        if p.source is not None:
            src_cursor += 1

        # 1. moved anchor -> explicit move block
        if move_map and p.source and p.target and si in move_map:
            ev = move_map[si]
            chars = ([CharDiff(c, c, "equal") for c in p.source]
                     if p.source == p.target else ca.align_chars(p.source, p.target))
            blocks.append(DiffBlock("move", p.source, p.target, chars,
                                    source_idx=ev.source_index,
                                    target_idx=ev.target_index))
            i += 1
            continue

        # 2. anchor
        if anchor(p.source, p.target):
            if p.source is not None and p.target is not None:
                if p.source == p.target:
                    blocks.append(DiffBlock(
                        "equal", p.source, p.target,
                        [CharDiff(c, c, "equal") for c in p.source]))
                else:
                    blocks.append(DiffBlock(
                        "modify", p.source, p.target,
                        ca.align_chars(p.source, p.target)))
            i += 1
            continue

        # 3. non-anchor cluster
        orig: list[str] = []
        rew: list[str] = []
        while i < n:
            cp = pairs[i]
            if anchor(cp.source, cp.target):
                break
            if cp.source:
                orig.append(cp.source)
                src_cursor += 1
            if cp.target:
                rew.append(cp.target)
            i += 1

        full_orig = "".join(orig)
        full_rew = "".join(rew)
        if full_orig and full_rew:
            blocks.append(DiffBlock("modify", full_orig, full_rew,
                                    ca.align_chars(full_orig, full_rew)))
        elif full_orig:
            blocks.append(DiffBlock("delete", full_orig, None,
                                    [CharDiff(c, None, "delete") for c in full_orig]))
        elif full_rew:
            blocks.append(DiffBlock("insert", None, full_rew,
                                    [CharDiff(None, c, "insert") for c in full_rew]))

    return RichDiffResult(blocks=blocks)


class SentenceRenderPlugin:
    """Render aligned sentence pairs into blocks."""

    spec = PluginSpec(
        name="render.sentence",
        requires=frozenset({ArtifactKind.ALIGNMENT}),
        produces=frozenset({ArtifactKind.BLOCKS}),
    )

    def __init__(self, emit_moves: bool = True, **overrides: Any) -> None:
        self.emit_moves = emit_moves
        self.overrides = overrides

    def run(self, ctx, art, doc) -> None:
        alignment = art.require(ArtifactKind.ALIGNMENT)
        cfg = ctx.cfg()
        if self.overrides:
            cfg = cfg.with_(**self.overrides)
        moves = art.get(ArtifactKind.MOVES) if self.emit_moves else None
        art.blocks = sentence_blocks(
            alignment.pairs, ctx.engine.score_fn("hybrid"),
            anchor_threshold=cfg.anchor_th, moves=moves)

# Word level


def char_diff(src: Optional[str], tgt: Optional[str]) -> list[CharDiff]:
    if src is None:
        return [CharDiff(None, c, "insert") for c in (tgt or "")]
    if tgt is None:
        return [CharDiff(c, None, "delete") for c in src]
    return CharLevelAligner().align_chars(src, tgt)


def _classify(p: AlignedPair) -> str:
    if p.state == "match" and not p.is_gap:
        return "equal" if p.source == p.target else "modify"
    if p.is_gap:
        if p.source and not p.target:
            return "delete"
        if p.target and not p.source:
            return "insert"
        return "gap"
    return "gap"


def word_blocks(pairs: list[AlignedPair]) -> list[WordDiffBlock]:
    """Token-level block merging (numerically identical to the legacy logic)."""
    blocks: list[WordDiffBlock] = []
    i, n = 0, len(pairs)

    while i < n:
        p = pairs[i]
        kind = _classify(p)

        if kind in ("equal", "modify"):
            if p.source == p.target:
                blocks.append(WordDiffBlock("equal", p.source, p.target,
                                            [p.source], [p.target], None))
            elif p.source and p.target:
                blocks.append(WordDiffBlock("modify", p.source, p.target,
                                            [p.source], [p.target],
                                            char_diff(p.source, p.target)))
            i += 1
            continue

        if p.is_gap:
            has_del = bool(p.source)
            has_ins = bool(p.target)
            j = i + 1
            while j < n:
                cp = pairs[j]
                cp_kind = _classify(cp)
                if cp_kind in ("equal", "modify"):
                    break
                if cp.is_gap:
                    if cp.source:
                        has_del = True
                    if cp.target:
                        has_ins = True
                j += 1

            if has_del and has_ins:
                src_words: list[str] = []
                tgt_words: list[str] = []
                for k in range(i, j):
                    cp = pairs[k]
                    if cp.source:
                        src_words.append(cp.source)
                    if cp.target:
                        tgt_words.append(cp.target)
                src_text = "".join(src_words)
                tgt_text = "".join(tgt_words)
                blocks.append(WordDiffBlock("modify", src_text, tgt_text,
                                            src_words, tgt_words,
                                            char_diff(src_text, tgt_text)))
                i = j
            else:
                while i < j:
                    cp = pairs[i]
                    if _classify(cp) in ("equal", "modify"):
                        break
                    if cp.is_gap:
                        if cp.source and not cp.target:
                            blocks.append(WordDiffBlock(
                                "delete", cp.source, None, [cp.source], [],
                                char_diff(cp.source, None)))
                        elif cp.target and not cp.source:
                            blocks.append(WordDiffBlock(
                                "insert", None, cp.target, [], [cp.target],
                                char_diff(None, cp.target)))
                    i += 1
        else:
            if p.source:
                blocks.append(WordDiffBlock("delete", p.source, None,
                                            [p.source], [],
                                            char_diff(p.source, None)))
            if p.target:
                blocks.append(WordDiffBlock("insert", None, p.target,
                                            [], [p.target],
                                            char_diff(None, p.target)))
            i += 1

    return blocks


def detect_word_moves_exact(blocks: list[WordDiffBlock]) -> list[WordDiffBlock]:
    """5.x detector: pair blocks whose text is exactly equal."""
    result: list[WordDiffBlock] = []
    deletes: list[tuple[int, WordDiffBlock]] = []
    inserts: list[tuple[int, WordDiffBlock]] = []

    for block in blocks:
        if block.block_type == "delete":
            matched = False
            if inserts:
                for idx, ins_block in inserts:
                    if (ins_block.target is not None and block.source is not None
                            and ins_block.target == block.source):
                        result[idx] = WordDiffBlock(
                            "move", block.source, ins_block.target,
                            block.source_words, ins_block.target_words,
                            ins_block.char_diffs)
                        inserts.remove((idx, ins_block))
                        matched = True
                        break
            if not matched:
                deletes.append((len(result), block))
                result.append(block)
        elif block.block_type == "insert":
            matched = False
            if deletes:
                for idx, del_block in deletes:
                    if (del_block.source is not None and block.target is not None
                            and del_block.source == block.target):
                        result[idx] = WordDiffBlock(
                            "move", del_block.source, block.target,
                            del_block.source_words, block.target_words,
                            block.char_diffs)
                        deletes.remove((idx, del_block))
                        matched = True
                        break
            if not matched:
                inserts.append((len(result), block))
                result.append(block)
        else:
            result.append(block)

    return result


def detect_word_moves(blocks: list[WordDiffBlock], score_fn=None,
                      move_th: float = 0.30) -> list[WordDiffBlock]:
    """Pair delete/insert blocks by bag similarity (moved + edited included).

    Pure punctuation never becomes a move; pairing is global greedy on
    similarity rather than first-come-first-served.
    """
    deletes = [(k, b) for k, b in enumerate(blocks) if b.block_type == "delete"
               and _is_content(b.source)]
    inserts = [(k, b) for k, b in enumerate(blocks) if b.block_type == "insert"
               and _is_content(b.target)]
    if not deletes or not inserts:
        return blocks

    if score_fn is None:
        from sglalign.metrics import multiset_dice

        score_fn = lambda a, b: multiset_dice(a or "", b or "")  # noqa: E731

    cands = []
    for dk, db in deletes:
        for ik, ib in inserts:
            s = score_fn(db.source or "", ib.target or "")
            if s >= move_th:
                cands.append((s, dk, ik))
    cands.sort(key=lambda t: (-t[0], t[1], t[2]))

    removed: set[int] = set()
    used_d: set[int] = set()
    used_i: set[int] = set()
    for s, dk, ik in cands:
        if dk in used_d or ik in used_i:
            continue
        used_d.add(dk)
        used_i.add(ik)
        db, ib = blocks[dk], blocks[ik]
        blocks[dk] = WordDiffBlock("move", db.source, ib.target,
                                   db.source_words, ib.target_words,
                                   db.char_diffs)
        removed.add(ik)
    return [b for k, b in enumerate(blocks) if k not in removed]


class WordRenderPlugin:
    """Render aligned word pairs, optionally detecting moves."""

    spec = PluginSpec(
        name="render.word",
        requires=frozenset({ArtifactKind.ALIGNMENT}),
        produces=frozenset({ArtifactKind.BLOCKS}),
    )

    def __init__(self, detect_moves: bool = False, move_mode: str = "exact",
                 **overrides: Any) -> None:
        if move_mode not in ("exact", "bag"):
            raise ValueError(f"move_mode must be 'exact' or 'bag', got {move_mode!r}")
        self.detect_moves = detect_moves
        self.move_mode = move_mode
        self.overrides = overrides

    def run(self, ctx, art, doc) -> None:
        alignment = art.require(ArtifactKind.ALIGNMENT)
        blocks = word_blocks(alignment.pairs)
        if self.detect_moves:
            if self.move_mode == "exact":
                blocks = detect_word_moves_exact(blocks)
            else:
                cfg = ctx.cfg()
                if self.overrides:
                    cfg = cfg.with_(**self.overrides)
                blocks = detect_word_moves(blocks, ctx.engine.score_fn("bag"),
                                           cfg.move_th)
        art.blocks = WordDiffResult(blocks=blocks)


__all__ = [
    "sentence_blocks", "word_blocks", "char_diff",
    "detect_word_moves",
    "detect_word_moves_exact",
    "SentenceRenderPlugin", "WordRenderPlugin",
]
