# 04 -- Word-level alignment

Implementation: `sglalign/plugins/segment.py`, `sglalign/plugins/render.py`
(`word_blocks`, `detect_word_moves`).
Facade: `sglalign.worddiff.word_align`.

The pipeline is explicit:

```
segment.word  ->  align (full matrix)  ->  render.word [-> detect_word_moves]
```

## 1. Segmentation

Default segmenter (`default_word_segmenter`):

1. jieba `lcut` on Chinese text;
2. maximal runs of `[A-Za-z0-9]` are concatenated into one token (jieba splits
   Latin text per character);
3. CJK punctuation, full-width forms and ASCII punctuation are split into
   standalone tokens by `SEP_PUNCT_RE`.

A caller-supplied `segmenter: str -> list[str]` replaces steps 1--3 entirely;
`word_align(..., segmenter=...)` and `RunContext.segmenter` are the two entry
points, and the latter wins inside a pipeline (invariant I1: no stage invents its
own segmentation).

Segmentation is **not** a plugin parameter but a run context field, because every
word-level stage needs the same tokens.

## 2. Alignment

The same Needleman-Wunsch kernel as chapter 02, with
$\sigma = $ `hybrid` and parameters `gap_open=-1.5, gap_extend=-0.2, mm_th=0.5`.
The higher mismatch threshold reflects the fact that two unrelated *words* are
far more likely than two unrelated *sentences* to score above a low bound.

The full matrix (`linear=False`) is used because rendering needs the exact
backtrace, and word counts are small ($\le$ a few hundred).

## 3. Block merging

Aligned pairs are merged into `WordDiffBlock`s by five cases:

| condition | block |
| --- | --- |
| identical tokens | `equal` (one block per token) |
| matched, different tokens | `modify` (one block, with char diff) |
| consecutive deletes, no equals interleaved | individual `delete` blocks |
| consecutive inserts, no equals interleaved | individual `insert` blocks |
| alternating deletes and inserts | one merged `modify` block |

The merged case exists because the DP sometimes represents a single substitution
as alternating insert/delete pairs; concatenating the run and diffing characters
restores the intended "these words changed" reading.

## 4. Move detection

Two detectors exist. `detect_word_moves_exact` is the 5.x rule and remains the
default (`move_mode="exact"`); it pairs blocks whose text is exactly equal.
`detect_word_moves` implements the improved rule below and is selected with
`move_mode="bag"` (`word_align`, `word_pipeline`, `WordRenderPlugin`).

It pairs `delete` blocks with `insert` blocks, with three differences from the
5.x detector:

1. **Matching by $B$, not equality.** A token that moved *and* was lightly
   edited still qualifies: the pairing score is
   $B(\text{delete source}, \text{insert target}) \ge \tau_m$, computed with the
   kernel's `bag` channel. Exact equality is the special case $B = 1$.
2. **Punctuation is excluded.** A block is a move candidate only if it contains
   at least one word character (`[\w\u4e00-\u9fff]`). Otherwise `，` and `而且`
   were reported as moved while the actual content was reported as
   delete+insert.
3. **Global pairing.** Candidates are sorted by descending score (ties by block
   index) and consumed once each, rather than first-come-first-served over the
   block list. Optimality is not claimed -- this is a greedy matching on a
   complete bipartite candidate set -- but it is order-independent and stable.

### Definition 4.1 (paired move)

For a matched pair of blocks $(d, i)$:

$$
\text{move}(d,i) \;=\; \bigl(\text{source}=d.\text{source},\;
\text{target}=i.\text{target},\;
\text{words}=d.\text{source\_words} \to i.\text{target\_words}\bigr)
$$

The target side supplies the target words, the source side keeps its position in
the output; the insert block is removed.

### Complexity

Candidate construction $O(D \cdot I)$ bag evaluations (cached through the engine),
sorting $O(D I \log(D I))$.

## 5. Parameters

| symbol | code | default |
| --- | --- | --- |
| $g_o$ | `gap_open` | $-1.5$ |
| $g_e$ | `gap_extend` | $-0.2$ |
| $\tau$ | `mm_th` | $0.5$ |
| $\tau_m$ | `move_th` (from `CompareConfig`) | $0.3$ |
| -- | `move_mode` | `"exact"` ($B$ rule: `"bag"`) |

## 6. Known limitations

1. Segmentation instability across boundaries (`先` vs `先去`) creates spurious
   `modify` blocks. A character-level second pass over candidate blocks would
   mitigate this; not implemented.
2. `detect_moves` is opt-in (`False` by default) so that 5.x output is preserved
   for callers who did not ask for moves (contract C2).
3. Moves are detected within the *merged block list*, so a token moved across a
   large edited region may still be missed if the intervening text also changed
   enough to break the block structure.
