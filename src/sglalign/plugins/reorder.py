"""Reordering detection: backbone, residual, events."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from sglalign._types import (
    AlignedPair, AlignmentResult, MoveEvent, MoveGroup, MovesResult,
)
from sglalign.contracts import ArtifactKind, CompareConfig, PluginSpec

#: Above this residual size the assignment falls back to greedy matching.
_HUNGARIAN_LIMIT = 240

# Step 1 -- monotone backbone


def monotone_backbone(bag: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """Maximum-weight monotone matching; ties break diagonal-first, then up."""
    n, m = bag.shape
    if n == 0 or m == 0:
        return []
    dp = np.zeros((n + 1, m + 1), dtype=np.float64)
    for i in range(1, n + 1):
        row = bag[i - 1]
        prev = dp[i - 1]
        cur = dp[i]
        for j in range(1, m + 1):
            best = prev[j] if prev[j] > cur[j - 1] else cur[j - 1]
            w = row[j - 1]
            if w >= threshold:
                diag = prev[j - 1] + w
                if diag > best:
                    best = diag
            cur[j] = best

    pairs: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        w = bag[i - 1, j - 1]
        if w >= threshold and abs(dp[i, j] - (dp[i - 1, j - 1] + w)) < 1e-12:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif abs(dp[i, j] - dp[i - 1, j]) < 1e-12:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs

# Step 2 -- residual assignment


def _hungarian_min(cost: np.ndarray) -> list[int]:
    """Minimum-cost assignment for a square matrix (Jonker-Volgenant style).

    Returns ``assign`` with ``assign[row] = col``.
    """
    n = cost.shape[0]
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    inf = float("inf")
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            for j in range(1, n + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assign = [-1] * n
    for j in range(1, n + 1):
        if p[j] != 0:
            assign[p[j] - 1] = j - 1
    return assign


def residual_match(bag: np.ndarray, backbone: Sequence[tuple[int, int]],
                   cfg: CompareConfig) -> list[tuple[int, int, float]]:
    """Match leftover source/target elements; returns ``(i, j, weight)``."""
    n, m = bag.shape
    used_s = {i for i, _ in backbone}
    used_t = {j for _, j in backbone}
    src = [i for i in range(n) if i not in used_s]
    tgt = [j for j in range(m) if j not in used_t]
    if not src or not tgt:
        return []

    scale = float(max(n, m)) or 1.0
    k = len(src)
    L = len(tgt)
    size = max(k, L)
    weight = np.zeros((size, size), dtype=np.float64)
    for a, i in enumerate(src):
        for b, j in enumerate(tgt):
            b_ij = float(bag[i, j])
            if b_ij >= cfg.move_th:
                weight[a, b] = b_ij - cfg.position_penalty * abs(i - j) / scale

    if size <= _HUNGARIAN_LIMIT:
        wmax = float(weight.max()) if size else 0.0
        cost = wmax - weight
        assign = _hungarian_min(cost)
        chosen = [(a, assign[a]) for a in range(k) if assign[a] >= 0 and assign[a] < L]
    else:
        flat = [(float(weight[a, b]), a, b)
                for a in range(k) for b in range(L) if weight[a, b] > 0.0]
        flat.sort(key=lambda t: (-t[0], t[1], t[2]))
        used_a: set[int] = set()
        used_b: set[int] = set()
        chosen = []
        for w, a, b in flat:
            if a in used_a or b in used_b:
                continue
            used_a.add(a)
            used_b.add(b)
            chosen.append((a, b))

    return [(src[a], tgt[b], float(weight[a, b]))
            for a, b in chosen if weight[a, b] > 1e-12]

# Step 3 -- events and groups


def _components(pairs: list[tuple[int, int]]) -> list[list[int]]:
    """Connected components of the inversion graph over matched pairs."""
    k = len(pairs)
    parent = list(range(k))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a in range(k):
        ia, ja = pairs[a]
        for b in range(a + 1, k):
            ib, jb = pairs[b]
            if ia < ib and ja > jb or ia > ib and ja < jb:
                union(a, b)

    buckets: dict[int, list[int]] = {}
    for idx in range(k):
        buckets.setdefault(find(idx), []).append(idx)
    return [members for members in buckets.values() if len(members) >= 2]


def _group_kind(src_idx: list[int], tgt_idx: list[int]) -> str:
    """Classify a permutation group: swap / rotation / block_move / mixed."""
    if len(src_idx) == 2:
        return "swap"
    ordered = sorted(zip(src_idx, tgt_idx))
    srcs = [i for i, _ in ordered]
    tgts = [j for _, j in ordered]
    if tgts == srcs:
        return "mixed"
    if tgts == srcs[1:] + srcs[:1] or tgts == srcs[-1:] + srcs[:-1]:
        return "rotation"
    breaks = sum(1 for a, b in zip(tgts, tgts[1:]) if b != a + 1)
    return "block_move" if breaks == 1 else "mixed"


def _document_kind(ratio: float, groups: list[MoveGroup]) -> str:
    if not groups or ratio < 1e-9:
        return "none"
    if ratio >= 0.70:
        return "global"
    if len(groups) == 1 and groups[0].kind in ("rotation", "block_move"):
        return "block"
    if len(groups) == 1 and groups[0].kind == "swap":
        return "local"
    return "local"


def _move_mass(src: Sequence[str], moved: set[int]) -> float:
    total = sum(len(s) for s in src)
    if total == 0:
        return 0.0
    return sum(len(src[i]) for i in moved) / total

# Plugin


class ReorderPlugin:
    """Emit ``ALIGNMENT`` and ``MOVES``."""

    def __init__(self, match_metric: str = "bag", edit_metric: str = "hybrid",
                 **overrides: Any) -> None:
        self.match_metric = match_metric
        self.edit_metric = edit_metric
        self.overrides = overrides
        self.spec = PluginSpec(
            name="reorder",
            requires=frozenset({ArtifactKind.SEGMENTS}),
            produces=frozenset({ArtifactKind.ALIGNMENT, ArtifactKind.MOVES}),
        )

    def run(self, ctx, art, doc) -> None:
        segments = art.require(ArtifactKind.SEGMENTS)
        src, tgt = segments.source, segments.target
        cfg = ctx.cfg()
        if self.overrides:
            cfg = cfg.with_(**self.overrides)

        engine = ctx.engine
        bag = engine.matrix(src, tgt, self.match_metric)
        backbone = monotone_backbone(bag, cfg.backbone_th)
        residual = residual_match(bag, backbone, cfg)
        matched = [(i, j) for i, j in backbone] + [(i, j) for i, j, _ in residual]

        moves, groups, stats = self._analyse(
            engine, cfg, src, tgt, bag, backbone, residual)
        alignment = self._build_alignment(
            engine, cfg, src, tgt, matched, moves, groups, stats)

        art.moves = stats
        art.alignment = alignment

    # -- internals --------------------------------------------------------

    def _analyse(self, engine, cfg, src, tgt, bag, backbone, residual):
        n, m = len(src), len(tgt)
        all_pairs = [(i, j) for i, j in backbone] + [(i, j) for i, j, _ in residual]
        comps = _components(all_pairs)

        groups: list[MoveGroup] = []
        pair_to_group: dict[tuple[int, int], int] = {}
        for gid, members in enumerate(comps):
            idx = [all_pairs[k] for k in members]
            src_idx = [i for i, _ in idx]
            tgt_idx = [j for _, j in idx]
            kind = _group_kind(src_idx, tgt_idx)
            disp = float(np.mean([abs(j - i) for i, j in idx]) / max(n, m)) if idx else 0.0
            groups.append(MoveGroup(gid, src_idx, tgt_idx, kind, round(disp, 6)))
            for pair in idx:
                pair_to_group[pair] = gid

        moves: list[MoveEvent] = []
        for i, j, w in residual:
            content = float(bag[i, j])
            edit = float(engine.sim(src[i], tgt[j], self.edit_metric))
            moves.append(MoveEvent(
                source_index=i, target_index=j,
                content_similarity=round(content, 4),
                edit_similarity=round(edit, 4),
                displacement=j - i,
                direction="forward" if j > i else "backward",
                source=src[i], target=tgt[j],
                group=pair_to_group.get((i, j)),
                modified=bool(content >= 0.5 and edit + 0.20 < content),
            ))
        moves.sort(key=lambda e: e.source_index)

        n_matched = len(all_pairs)
        ratio = 0.0 if n_matched == 0 else 1.0 - len(backbone) / n_matched
        moved_src = {e.source_index for e in moves}
        stats = MovesResult(
            moves=moves, groups=groups,
            reorder_ratio=round(ratio, 4),
            n_backbone=len(backbone), n_matched=n_matched,
            move_mass=round(_move_mass(src, moved_src), 4),
            kind=_document_kind(ratio, groups),
        )
        return moves, groups, stats

    def _build_alignment(self, engine, cfg, src, tgt, matched, moves, groups,
                         stats):
        n, m = len(src), len(tgt)
        mmap = {i: j for i, j in matched}
        mtgt = {j for _, j in matched}
        moved_src = {e.source_index for e in moves}
        pairs: list[AlignedPair] = []
        si = tj = 0
        while si < n or tj < m:
            if si < n and si in mmap:
                j = mmap[si]
                while tj < j:
                    if tj not in mtgt:
                        pairs.append(AlignedPair(None, tgt[tj], 0.0, True, "insert"))
                    tj += 1
                s = float(engine.sim(src[si], tgt[j], self.edit_metric))
                state = "match" if s >= cfg.mm_th else "mismatch"
                pairs.append(AlignedPair(src[si], tgt[j], s, False, state,
                                         is_shuffled=si in moved_src))
                si += 1
                tj = max(tj, j + 1)
            elif si < n:
                pairs.append(AlignedPair(src[si], None, 0.0, True, "delete"))
                si += 1
            else:
                if tj not in mtgt:
                    pairs.append(AlignedPair(None, tgt[tj], 0.0, True, "insert"))
                tj += 1

        return AlignmentResult(
            pairs=pairs,
            score=sum(p.similarity for p in pairs if not p.is_gap),
            n_source=n, n_target=m,
            source_seqs=list(src), target_seqs=list(tgt),
            shuffle_groups=_legacy_groups(groups) or None,
            gap_open=cfg.gap_open, gap_extend=cfg.gap_extend,
            mismatch_threshold=cfg.mm_th,
            moves=stats,
        )


def _legacy_groups(groups: list[MoveGroup]):
    from sglalign._types import ShuffleGroup

    return [ShuffleGroup(list(g.source_indices), list(g.target_indices))
            for g in groups]


__all__ = [
    "ReorderPlugin", "monotone_backbone", "residual_match",
]
