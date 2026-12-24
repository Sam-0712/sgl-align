"""Change Magnitude Index stage."""

from __future__ import annotations

from sglalign._types import AlignmentResult, CMIResult
from sglalign.contracts import ArtifactKind, PluginSpec


def _safe_div(a: float, b: float) -> float:
    return a / b if b != 0.0 else 0.0


def _order_channels(alignment: AlignmentResult) -> tuple[float, int, float]:
    """Return ``(cmi_order, n_moves, move_mass)`` from the alignment."""
    moves = alignment.moves
    if moves is not None:
        return (float(moves.reorder_ratio), len(moves.moves),
                float(moves.move_mass))

    shuffled = [p for p in alignment.pairs if p.is_shuffled and p.source]
    if not shuffled:
        return 0.0, 0, 0.0
    total = sum(len(p.source or "") for p in alignment.pairs if p.source) or 1
    mass = sum(len(p.source or "") for p in shuffled) / total
    matched = sum(1 for p in alignment.pairs if not p.is_gap) or 1
    return len(shuffled) / matched, len(shuffled), mass


def compute_cmi(
    alignment: AlignmentResult,
    *,
    source_sent_to_para: list[int] | None = None,
    target_sent_to_para: list[int] | None = None,
) -> CMIResult:
    """Single-direction CMI at document / paragraph / sentence granularity."""
    go = abs(alignment.gap_open)
    ge = abs(alignment.gap_extend)

    pairs = alignment.pairs
    n = len(pairs)

    costs: list[float] = []
    i = 0
    total_edit = 0.0
    total_max = 0.0
    match_sum = 0.0
    gap_sum = 0.0
    n_match = 0
    n_gap = 0
    cost_src_para: list[int | None] = []
    cost_tgt_para: list[int | None] = []
    src_pos = 0
    tgt_pos = 0

    while i < n:
        pair = pairs[i]

        if pair.is_gap:
            j = i
            while j < n and pairs[j].is_gap:
                j += 1
            run_len = j - i

            raw = go + (run_len - 1) * ge
            per_elem = raw / run_len
            norm = per_elem / (go + ge) if (go + ge) > 0 else 1.0

            for k in range(run_len):
                gpair = pairs[i + k]
                costs.append(norm)
                total_edit += norm
                total_max += 1.0
                gap_sum += norm
                n_gap += 1
                if (gpair.source is not None and source_sent_to_para is not None
                        and src_pos < len(source_sent_to_para)):
                    cost_src_para.append(source_sent_to_para[src_pos])
                    src_pos += 1
                else:
                    cost_src_para.append(None)
                if (gpair.target is not None and target_sent_to_para is not None
                        and tgt_pos < len(target_sent_to_para)):
                    cost_tgt_para.append(target_sent_to_para[tgt_pos])
                    tgt_pos += 1
                else:
                    cost_tgt_para.append(None)
            i = j
        else:
            cost = 1.0 - pair.similarity
            costs.append(cost)
            total_edit += cost
            total_max += 1.0
            match_sum += cost
            n_match += 1
            if (pair.source is not None and source_sent_to_para is not None
                    and src_pos < len(source_sent_to_para)):
                cost_src_para.append(source_sent_to_para[src_pos])
                src_pos += 1
            else:
                cost_src_para.append(None)
            if (pair.target is not None and target_sent_to_para is not None
                    and tgt_pos < len(target_sent_to_para)):
                cost_tgt_para.append(target_sent_to_para[tgt_pos])
                tgt_pos += 1
            else:
                cost_tgt_para.append(None)
            i += 1

    cmi_doc = _safe_div(total_edit, total_max)

    cmi_paras: list[float] = []
    n_paras = 0

    if source_sent_to_para is not None:
        n_paras = max(source_sent_to_para) + 1 if source_sent_to_para else 0
        para_costs: dict[int, tuple[float, int]] = {}
        for idx, para_idx in enumerate(cost_src_para):
            if para_idx is None:
                continue
            c, cnt = para_costs.get(para_idx, (0.0, 0))
            para_costs[para_idx] = (c + costs[idx], cnt + 1)
        for pi in sorted(para_costs):
            c, cnt = para_costs[pi]
            cmi_paras.append(round(_safe_div(c, cnt), 4))
    elif target_sent_to_para is not None:
        n_paras = max(target_sent_to_para) + 1 if target_sent_to_para else 0
        para_costs = {}
        for idx, para_idx in enumerate(cost_tgt_para):
            if para_idx is None:
                continue
            c, cnt = para_costs.get(para_idx, (0.0, 0))
            para_costs[para_idx] = (c + costs[idx], cnt + 1)
        for pi in sorted(para_costs):
            c, cnt = para_costs[pi]
            cmi_paras.append(round(_safe_div(c, cnt), 4))

    order, n_moves, mass = _order_channels(alignment)

    return CMIResult(
        cmi_document=round(cmi_doc, 4),
        cmi_paragraphs=cmi_paras,
        n_paragraphs=n_paras,
        cmi_sentences=[round(c, 4) for c in costs],
        n_pairs=n,
        direction="a_to_b",
        total_edit_cost=round(total_edit, 4),
        total_max_cost=round(total_max, 4),
        match_cost_sum=round(match_sum, 4),
        gap_cost_sum=round(gap_sum, 4),
        n_match_pairs=n_match,
        n_gap_pairs=n_gap,
        gap_open=alignment.gap_open,
        gap_extend=alignment.gap_extend,
        cmi_content=round(cmi_doc, 4),
        cmi_order=round(order, 4),
        n_moves=n_moves,
        move_mass=round(mass, 4),
    )


def merged_cmi(
    alignment_ab: AlignmentResult,
    alignment_ba: AlignmentResult,
    *,
    source_sent_to_para: list[int] | None = None,
    target_sent_to_para: list[int] | None = None,
) -> CMIResult:
    """Arithmetic mean of the two directional CMIs (order channels included)."""
    ab = compute_cmi(alignment_ab,
                     source_sent_to_para=source_sent_to_para,
                     target_sent_to_para=target_sent_to_para)
    ba = compute_cmi(alignment_ba,
                     source_sent_to_para=target_sent_to_para,
                     target_sent_to_para=source_sent_to_para)

    doc = round((ab.cmi_document + ba.cmi_document) / 2.0, 4)

    n_para_ab = len(ab.cmi_paragraphs)
    n_para_ba = len(ba.cmi_paragraphs)
    merged_paras: list[float] = []
    if n_para_ab > 0 and n_para_ba > 0:
        for i in range(min(n_para_ab, n_para_ba)):
            merged_paras.append(
                round((ab.cmi_paragraphs[i] + ba.cmi_paragraphs[i]) / 2.0, 4))
    elif n_para_ab > 0:
        merged_paras = ab.cmi_paragraphs
    else:
        merged_paras = ba.cmi_paragraphs

    merged_sents: list[float] = []
    for i in range(min(len(ab.cmi_sentences), len(ba.cmi_sentences))):
        merged_sents.append(
            round((ab.cmi_sentences[i] + ba.cmi_sentences[i]) / 2.0, 4))

    return CMIResult(
        cmi_document=doc,
        cmi_paragraphs=merged_paras,
        n_paragraphs=len(merged_paras),
        cmi_sentences=merged_sents,
        n_pairs=len(merged_sents),
        direction="merged",
        total_edit_cost=round((ab.total_edit_cost + ba.total_edit_cost) / 2.0, 4),
        total_max_cost=round((ab.total_max_cost + ba.total_max_cost) / 2.0, 4),
        match_cost_sum=round((ab.match_cost_sum + ba.match_cost_sum) / 2.0, 4),
        gap_cost_sum=round((ab.gap_cost_sum + ba.gap_cost_sum) / 2.0, 4),
        n_match_pairs=min(ab.n_match_pairs, ba.n_match_pairs),
        n_gap_pairs=min(ab.n_gap_pairs, ba.n_gap_pairs),
        gap_open=alignment_ab.gap_open,
        gap_extend=alignment_ab.gap_extend,
        cmi_content=round((ab.cmi_content + ba.cmi_content) / 2.0, 4),
        cmi_order=round((ab.cmi_order + ba.cmi_order) / 2.0, 4),
        n_moves=max(ab.n_moves, ba.n_moves),
        move_mass=round(max(ab.move_mass, ba.move_mass), 4),
    )


def build_para_sent_map(text: str) -> tuple[list[str], list[int]]:
    """Split ``text`` into sentences annotated with paragraph indices."""
    from sglalign.segmentation import splitparas, splitsents

    paras = splitparas(text)
    all_sents: list[str] = []
    indices: list[int] = []
    for pi, para in enumerate(paras):
        sents = splitsents(para)
        all_sents.extend(sents)
        indices.extend([pi] * len(sents))
    return all_sents, indices


class MeasurePlugin:
    """Compute :class:`CMIResult` from an alignment artifact."""

    spec = PluginSpec(
        name="measure",
        requires=frozenset({ArtifactKind.ALIGNMENT}),
        produces=frozenset({ArtifactKind.MEASURES}),
    )

    def __init__(self, source_sent_to_para: list[int] | None = None,
                 target_sent_to_para: list[int] | None = None) -> None:
        self.source_sent_to_para = source_sent_to_para
        self.target_sent_to_para = target_sent_to_para

    def run(self, ctx, art, doc) -> None:
        alignment = art.require(ArtifactKind.ALIGNMENT)
        art.measures = compute_cmi(
            alignment,
            source_sent_to_para=self.source_sent_to_para,
            target_sent_to_para=self.target_sent_to_para)


__all__ = ["compute_cmi", "merged_cmi", "build_para_sent_map", "MeasurePlugin"]
