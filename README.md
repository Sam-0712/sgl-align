# Structure-Gated Lexical Similarity

A text comparison toolkit for Chinese texts, built around one comparison kernel
and five plugins. Pure Python with NumPy acceleration.

Version **6.0.0** -- the 5.x API is preserved, including the old `core.*`
import paths.

---

## Install

```bash
pip install numpy
pip install jieba            # only needed for word-level alignment
```

The package root is `src/`, so either add it to `PYTHONPATH` or run from a
checkout:

```bash
export PYTHONPATH=src         # PowerShell: $env:PYTHONPATH="src"
```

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

All 5.x entry points still work unchanged:

```python
from sglalign import Aligner, hybrid_similarity, splitsents
from sglalign.diff import richdiff
from sglalign.worddiff import word_align

words = word_align("夏日的余温尚未散尽", "夏天的余热尚未散尽")
```

The historical module names remain importable through a shim, so
`from core.sglsim import hybrid_similarity` and `from core.sglword import
word_align` keep working. New code should import `sglalign.*`.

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
