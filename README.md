# Structure-Gated Lexical Similarity

A text comparison toolkit for Chinese texts, built around one comparison kernel
and five plugins. Pure Python with NumPy acceleration.

Version **6.0.0** -- the public 5.x function names and signatures are preserved;
modules live under `sglalign`.

---

## Install

```bash
pip install -e .             # from a checkout, at the repository root
pip install jieba            # optional: only needed for word-level alignment
```

NumPy is installed as a dependency; `jieba` stays optional. The package sits at
the repository root (flat layout, no `src/` wrapper), so from a checkout
`import sglalign` also works without installing anything.

## Quick start

### Similarity

```python
from sglalign import hybrid_similarity, hybriddetail

hybrid_similarity("我把苹果吃了", "苹果被我吃了")        # 0.6164  (order-sensitive)
hybriddetail("我把苹果吃了", "苹果被我吃了").bag_score   # 0.8333  (order-invariant)
```

`hybrid_similarity` answers *"same text, same order?"*; `bag_score` answers
*"same material, rearranged?"*. They are deliberately separate numbers.

### Kernel

```python
from sglalign import CompareEngine

engine = CompareEngine()                     # defaults == 5.x defaults
engine.sim(a, b)                             # hybrid
engine.sim(a, b, "bag")                      # order-invariant channel
engine.matrix(X, Y, "bag")                   # cached matrix for matching stages
engine.align(X, Y, metric="hybrid")          # AlignmentResult
engine.stats()                               # cache hits / misses
```

### Pipelines

```python
from sglalign.plugins import reorder_pipeline, run

src = "今天天气很好。我们去了公园。晚上吃了火锅。然后回家睡觉。"
tgt = "然后回家睡觉。今天天气很好。我们去了公园。晚上吃了火锅。"
art = run(reorder_pipeline(), src, tgt)

art.moves.summary()   # {'n_moves': 1, 'n_groups': 1, 'reorder_ratio': 0.25, 'kind': 'block'}
art.blocks.summary()  # {'equal': 3, 'modify': 0, 'delete': 0, 'insert': 0, 'move': 1}
```

Presets: `sentence_pipeline()`, `reorder_pipeline()`,
`word_pipeline(detect_moves=..., move_mode="exact"|"bag")`.

### Legacy calls

The 5.x function names and signatures are unchanged; only the module paths
moved (`sglsim -> similarity`, `sglalign -> aligner`, `sgldiff -> diff`,
`sgltext -> segmentation`, `sglword -> worddiff`, `sglcmi -> magnitude`).

```python
from sglalign import Aligner, hybrid_similarity, splitsents
from sglalign.diff import richdiff
from sglalign.worddiff import word_align

words = word_align("夏日的余温尚未散尽", "夏天的余热尚未散尽")
```

## What is inside

| layer | contents |
| --- | --- |
| kernel | `CompareEngine`: metric registry, matrix cache, alignment factories |
| metrics | `hybrid` (order-sensitive), `bag` (order-invariant), `char_eq` |
| contracts | `CompareConfig`, `Metric`, `Artifacts`, `Plugin` |
| plugins | `segment`, `align`, `reorder`, `render`, `measure` |
| facades | `similarity`, `aligner`, `diff`, `segmentation`, `worddiff`, `magnitude` |

## Documentation

* [`docs/README.md`](docs/README.md) -- index and reading paths
* [`docs/architecture.md`](docs/architecture.md) -- layers, invariants, data flow
* [`docs/contracts.md`](docs/contracts.md) -- protocol obligations, extension guide
* [`docs/paper/`](docs/paper/) -- formal chapters (similarity, alignment,
  reordering, word alignment, change magnitude, character diff)

Development notes (migration log, test harness, research archive) are kept
locally under `docs/dev/`, which is not tracked.

## Reordering detection

The 6.0.0 headline change: a three-step decomposition (monotone backbone,
residual assignment, inversion-graph grouping) that reports *which* units moved,
in *which* direction, with *what* confidence, and never flags a unit that stayed
put. Formal statement: [`docs/paper/03-reordering.md`](docs/paper/03-reordering.md).

It is available through `reorder_pipeline()` and through
`Aligner.reorderalign(..., modern=True)`; the default `reorderalign` keeps the
historical behaviour.

## Licence

MIT -- see [`LICENSE`](LICENSE).
