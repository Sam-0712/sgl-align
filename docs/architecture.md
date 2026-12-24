# Architecture

The toolkit is organised around a single question -- *"how similar are these two
unit of text?"* -- and everything else is a consumer of the answer.

```
                    +-------------------------------+
                    |          pipelines            |   explicit compositions
                    |  sentence / reorder / word    |
                    +---------------+---------------+
                                    |
                    +---------------v---------------+
                    |           plugins             |   segment / align / reorder
                    |  (pure stages, no globals)    |   render / measure
                    +---------------+---------------+
                                    |  artifacts only
                    +---------------v---------------+
                    |         contracts             |   Metric, Plugin, Artifacts,
                    |                               |   CompareConfig, policies
                    +---------------+---------------+
                                    |
                    +---------------v---------------+
                    |      kernel + metrics         |   CompareEngine, channels
                    |   cache / registry / DP core   |   hybrid / bag / char_eq
                    +---------------+---------------+
                                    |
                    +---------------v---------------+
                    |           _types              |   frozen data contracts
                    +-------------------------------+
```

Dependency arrows point **downwards only**. Facades (`similarity`, `aligner`,
`diff`, `worddiff`, `magnitude`, `segmentation`) sit beside the diagram as the
public surface and import from the layers, not the other way round.

## Package layout

The package lives at the repository root -- a flat layout with no `src/` wrapper.

```
sglalign/              implementation
  _types.py            data contracts
  contracts.py         configuration and protocols
  kernel.py            CompareEngine
  metrics.py           hybrid / bag / char_eq
  pipeline.py          Document / RunContext / Pipeline
  similarity.py        facade: hybrid similarity       (was sglsim)
  aligner.py           facade: Needleman-Wunsch        (was sglalign)
  diff.py              facade: sentence rendering      (was sgldiff)
  segmentation.py      paragraph / sentence splitting  (was sgltext)
  worddiff.py          facade: word alignment          (was sglword)
  magnitude.py         facade: change magnitude        (was sglcmi)
  chardiff.py          character diff
  plugins/             segment, align, reorder, render, measure
```

## Layers

### `sglalign/_types.py` -- data contracts

Frozen or plain dataclasses with `to_dict` / `to_json`. No behaviour beyond
serialisation and two derived quantities (`MovesResult.summary`,
`CMIResult.decomposed`). Adding a field is allowed if it has a default; removing
or renaming one is a breaking change.

### `sglalign/contracts.py` -- runtime contracts

* `CompareConfig` -- every numeric knob, validated in `__post_init__`.
  Functional updates via `with_(**changes)`.
* `Metric` / `CompositePolicy` -- protocols (see `contracts.md`).
* `ArtifactKind` / `Artifacts` -- the six typed slots stages may fill.
* `PluginSpec` / `Plugin` -- declarative stage descriptions plus
  `validate_plugins()`.

### `sglalign/kernel.py` -- `CompareEngine`

The single entry point for pairwise comparison:

```python
from sglalign import CompareEngine

engine = CompareEngine()                       # default config == 5.x defaults
engine.sim(a, b)                               # scalar, composite policy applied
engine.sim(a, b, "bag")                        # order-invariant channel
engine.explain(a, b)                           # MetricResult with channels
engine.matrix(X, Y, "bag")                     # cached dense matrix
engine.align(X, Y, metric="hybrid")            # AlignmentResult
```

Guarantees:

1. **One matrix per `(metric, source, target)`.** The cache is a bounded LRU;
   `stats()` reports hits and misses. Stages that need the full matrix (reorder,
   word-move detection) share one allocation. The DP itself calls
   `score_fn(metric)` per cell, so its repeated evaluations are covered by the
   per-pair LRU in `metrics`, not by this matrix cache.
2. **One parameter set.** `CompareConfig` is the only source of gap penalties,
   thresholds and worker counts. Stages derive variants instead of hard-coding.
3. **One scalar per metric.** `sim` applies the engine's `CompositePolicy`
   (identity by default), so replacing a metric never silently changes another
   metric's number.

### `sglalign/metrics.py` -- channels

| name | invariant | definition | used by |
| --- | --- | --- | --- |
| `hybrid` | no | $F(x,y)$, chapter 01 | alignment, scoring, CMI |
| `bag` | yes | multiset Dice $B(x,y)$, chapter 03 | reordering, word moves |
| `char_eq` | yes | indicator equality | character diff |

`FunctionMetric` promotes an arbitrary `f(a, b) -> float` to a channel; it is
what keeps `Aligner.reorderalign(seq1, seq2, sim)` backwards compatible.

Order-invariant channels are deliberately **not** folded into the composite
score: `hybrid` remains the published similarity, and `bag` exists to answer a
different question ("same material, different order?") without contaminating it.

### `sglalign/pipeline.py` -- composition

`Document` (raw pair + granularity), `RunContext` (engine, config, segmenter)
and `Pipeline` (validated stage list). `Pipeline.run` threads an `Artifacts`
container through the stages:

| artifact | produced by | consumed by |
| --- | --- | --- |
| `SEGMENTS` | `segment.sentence` / `segment.word` | align, reorder |
| `SCORES` | (kernel cache, optional) | -- |
| `ALIGNMENT` | `align` or `reorder` | render, measure |
| `MOVES` | `reorder` | render, measure |
| `BLOCKS` | `render.*` | caller |
| `MEASURES` | `measure` | caller |

Validation happens **before** execution: unique stage names, no unsatisfiable
`requires`, no stage that overwrites an artifact it does not declare.

### `sglalign/plugins/` -- stages

```python
from sglalign.plugins import sentence_pipeline, reorder_pipeline, word_pipeline, run
from sglalign import Document, RunContext, CompareEngine

art = run(reorder_pipeline(), source_text, target_text)
art.alignment   # AlignmentResult, with .moves populated
art.moves       # MovesResult: events, groups, reorder_ratio, kind
art.blocks      # RichDiffResult, including `move` blocks
```

Presets correspond to the three historical entry points; `measure` is opt-in so
that default outputs stay identical to 5.x.

## Invariants

**I1 -- configuration unity.** A stage reads parameters only from
`RunContext.config` (possibly via `with_`). No stage defines a fallback gap
penalty of its own.

**I2 -- metric neutrality.** Any stage that consumes similarity does so through
`ctx.engine`, never by importing `hybrid_similarity`. This is what allows `bag`
to be swapped in for matching without touching the renderer.

**I3 -- artifact isolation.** Stages communicate only through `Artifacts`; a
plugin never imports another plugin. Facade modules may import plugins, never
the reverse.

**I4 -- compatibility.** Public 5.x function signatures, return types and
default-parameter behaviour are preserved. Additive fields are allowed; see
`dev/migration.md`.

## Why this shape

The pre-6.0.0 code computed similarity matrices inside `reorderalign`, again row
by row inside the DP, and instantiated four differently-parameterised aligners.
Reordering detection was a method on the aligner, so "detect a transpose"
required touching the NW implementation. Splitting kernel / contracts / plugins
turns those couplings into one-way data dependencies, which is what makes the
reordering rewrite in chapter 03 possible without editing the aligner.
