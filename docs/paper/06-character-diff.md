# 06 -- Character-level diff

Implementation: `sglalign/chardiff.py` (`CharLevelAligner`, `chardiff`).
Facade: `sglalign.diff`.

## 1. Alignment

Needleman-Wunsch over characters with the binary metric

$$
\sigma(c_1,c_2) = \begin{cases} 1 & c_1 = c_2\\ 0 & \text{otherwise}\end{cases}
$$

and symmetric gap penalties `gap_open = gap_extend = -0.8`,
`mm_th = 0.1`. Symmetric penalties are used deliberately: at character level a
gap and a substitution are equally cheap, which keeps the cost model simple and
avoids the aligner inventing long gaps to explain a short substitution.

## 2. Cluster merging

A naive backtrace interleaves operations: `ABC -> XYZ` becomes
`[-A][+X][-B][+Y][-C][+Z]`. The renderer instead merges runs:

```
i = 0
while i < n:
    if equal: emit equal; i += 1; continue
    collect source chars and target chars until the next equal
    emit all deletes, then all inserts
```

producing `[-ABC][+XYZ]`. The internal char alignment is preserved in the block's
`chars` list for callers that need it.

## 3. Sentence-level block merging

The renderer (`sentence_blocks`) works on the *aligned pairs*:

1. **Anchor** -- pair with $s = t$, or $\sigma(s,t) \ge \theta_a$ (default 0.80).
   Identical anchors become `equal`; non-identical become `modify` with a char
   diff.
2. **Non-anchor cluster** -- consecutive non-anchors are collected, concatenated,
   and emitted as one `modify` (both sides non-empty), one `delete`, or one
   `insert`.
3. **Move** (6.0.0) -- if a `MovesResult` is supplied and the pair's source index
   appears in it, the pair is emitted as a `move` block carrying `source_idx` and
   `target_idx`.

Without a `MovesResult` the output is identical to 5.x. This is how the renderer
gains reordering awareness without changing default behaviour (contract C2/C3).

## 4. Parameters

| symbol | code | default |
| --- | --- | --- |
| $\theta_a$ | `anchor_th` | $0.80$ |
| $g_o = g_e$ | `char_gap_open`, `char_gap_extend` | $-0.8$ |
| $\tau$ | `char_mm_th` | $0.1$ |

Note that the anchor threshold is configurable through `CompareConfig`, while the
character penalties are currently fixed in `CharLevelAligner.__init__`;
`CompareConfig` carries defaults for them so that a future kernel wiring can
replace the literals without changing call sites.

## 5. Complexity

$O(L_1 L_2)$ time and space for strings of length $L_i$ (full matrix, needed for
backtracking), plus $O(L_1 + L_2)$ for the merge pass.
