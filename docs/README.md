# sgl-align documentation

`Structure-Gated Lexical Similarity` -- a text comparison toolkit for Chinese
texts, organised as **one comparison kernel plus five plugins**.

Version 6.0.0.

This directory holds the *published* documentation: the algorithm specification
and the interface contracts that ship with the code. Development notes
(migration log, test harness description, research archive) live under
`docs/dev/`, which is not tracked by Git.

---

## Reading paths

| If you want to... | Read |
| --- | --- |
| understand the layer structure and the invariants | [`architecture.md`](architecture.md) |
| use the kernel directly | [`architecture.md`](architecture.md) |
| add a similarity channel | [`contracts.md`](contracts.md#extending-metrics) |
| add a pipeline stage | [`contracts.md`](contracts.md#extending-plugins) |
| understand *how reordering is detected* | [`paper/03-reordering.md`](paper/03-reordering.md) |
| check a formula | [`paper/00-notation.md`](paper/00-notation.md) then the chapter |

## Formal chapters

| Chapter | Subject | Implementation |
| --- | --- | --- |
| [`paper/00-notation.md`](paper/00-notation.md) | symbols and conventions | -- |
| [`paper/01-hybrid-similarity.md`](paper/01-hybrid-similarity.md) | the hybrid score $F(x,y)$ | `sglalign/metrics.py` |
| [`paper/02-global-alignment.md`](paper/02-global-alignment.md) | NW, affine gaps, Myers-Miller | `sglalign/aligner.py` |
| [`paper/03-reordering.md`](paper/03-reordering.md) | backbone, residual matching, move events | `sglalign/plugins/reorder.py` |
| [`paper/04-word-alignment.md`](paper/04-word-alignment.md) | segmentation and token diffs | `sglalign/plugins/{segment,align,render}.py` |
| [`paper/05-change-magnitude.md`](paper/05-change-magnitude.md) | CMI and its order decomposition | `sglalign/plugins/measure.py` |
| [`paper/06-character-diff.md`](paper/06-character-diff.md) | character diff and cluster merging | `sglalign/chardiff.py` |

## Interface contracts

[`contracts.md`](contracts.md) states the obligations of every layer:
`CompareConfig` validation, metric post-conditions, artifact ownership, plugin
lifecycle, invariants I1--I4, and the recipes for adding a metric or a stage.

## Development notes (not tracked)

`docs/dev/` is excluded from the repository. It contains the migration log, the
testing strategy and the superseded material under `docs/dev/archive/`. Those
documents are working notes, not part of the published specification.

## Conventions used throughout

* **Scores** are always in $[0,1]$ unless a formula states otherwise.
* **Indices** are 0-based in code, 1-based in equations; a mapping note is given
  wherever it could confuse.
* **Complexity** is reported as time / space per call, with $n = |S|$,
  $m = |T|$ the sequence lengths.
* **Determinism**: every algorithm fixes its tie-breaking rule explicitly; no
  result depends on dictionary or set iteration order.
* **Comment policy**: source files carry one-line summaries only; the reasoning
  lives here, in the chapters above.
