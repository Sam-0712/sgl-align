# Contracts and extension guide

This document states the obligations that the kernel, the stages and the data
types impose on each other, and the recipes for extending them.

---

## 1. `CompareConfig`

Immutable; validated in `__post_init__` by `validate()`.

| check | rationale |
| --- | --- |
| `gap_open <= 0`, `gap_extend <= 0` | a positive penalty would reward gaps |
| `gap_extend >= gap_open` | extending may not be dearer than opening, else long gaps are never chosen and one structural edit fragments into many |
| thresholds $\in [0,1]$ | they are compared against similarity values |
| `position_penalty >= 0` | the surcharge must penalise, not reward, displacement |
| `max_cache_entries >= 1` | a zero-capacity cache is a bug, not a configuration |
| `n_workers is None or >= 1` | `0` workers is meaningless |

`with_(**changes)` is the only sanctioned way to derive a variant. It
re-validates, so an invalid derivation fails at the call site, not later inside
a DP.

**Obligation.** No stage may hard-code a numeric default that belongs to this
class. If a stage needs a different value, it derives one with `with_`.

---

## 2. `Metric`

```python
class Metric(Protocol):
    name: str
    invariant: bool
    def score(self, a, b) -> float
    def __call__(self, a, b) -> MetricResult
```

**Post-conditions**

1. $0 \le \text{score}(a,b) \le 1$.
2. $\text{score}(a,b) = \text{score}(b,a)$.
3. `invariant=True` implies $\text{score}(\pi a, b) = \text{score}(a,b)$ for any
   permutation $\pi$ of the elements of $a$ (and symmetrically for $b$).
4. `__call__` returns a `MetricResult` whose `score` equals `score(a,b)`; the
   `channels` dict is diagnostic only.
5. No hidden state that depends on call order. (`HybridMetric`'s LRU is keyed by
   the argument pair and is therefore order-independent in effect.)

**Obligation.** Stages request metrics by name through the engine; importing a
concrete metric function is a violation of invariant I2.

### Extending metrics

```python
from sglalign import MetricResult, CompareEngine

class LengthRatio:
    name = "len_ratio"
    invariant = True
    def score(self, a, b):
        if not a and not b:
            return 1.0
        return min(len(a), len(b)) / max(len(a), len(b))
    def __call__(self, a, b):
        return MetricResult(score=self.score(a, b), channels={"n": float(len(a))})

engine = CompareEngine(metrics=[LengthRatio()])
engine.sim("abc", "abcde", "len_ratio")      # 0.6
```

Registering under an existing name replaces that channel -- useful for
experiments, dangerous in production; the engine does not warn.

---

## 3. `CompositePolicy`

```python
class CompositePolicy(Protocol):
    name: str
    def combine(self, primary: MetricResult, aux: Mapping[str, MetricResult]) -> float
```

`DefaultPolicy` returns `clamp01(primary.score)`. This is a **hard requirement**
for default behaviour: the published similarity is the metric's own number, and
any non-identity default policy would move every dependent result (chapter 05's
CMI, chapter 04's block types, the reorder classifier).

A custom policy is allowed but must be passed explicitly:
`CompareEngine(policy=MyPolicy())`.

---

## 4. `Artifacts`

Six slots: `SEGMENTS`, `SCORES`, `ALIGNMENT`, `MOVES`, `BLOCKS`, `MEASURES`.

**Obligations**

1. A stage writes only slots listed in its `spec.produces`.
2. A stage reads only slots listed in `spec.requires` (or optional ones it
   documents, e.g. the renderer's optional `MOVES`).
3. `Artifacts.require` raises `LookupError` on a missing slot; pipelines are
   validated up front, so a `LookupError` at run time means a stage bypassed the
   declared graph.
4. Artifacts are **not** copied or mutated by the runner; a stage returning a new
   object replaces the slot.

**Current producers**

| slot | producers | consumers |
| --- | --- | --- |
| `SEGMENTS` | `segment.sentence`, `segment.word` | align, reorder |
| `SCORES` | -- (kernel cache is authoritative) | -- |
| `ALIGNMENT` | `align`, `reorder` | render.*, measure |
| `MOVES` | `reorder` | render.sentence, measure (optional) |
| `BLOCKS` | `render.sentence`, `render.word` | caller |
| `MEASURES` | `measure` | caller |

---

## 5. `Plugin`

```python
spec.spec  -> PluginSpec(name, requires, produces)
plugin.run(ctx, art, doc) -> None
```

**Post-conditions**

1. Effects are confined to `art`. No module-level mutation, no file or network
   access, no reliance on wall-clock time.
2. The stage is idempotent for a given `(ctx, doc)` pair.
3. `run` does not raise for empty inputs; empty sequences yield empty artifacts
   (this is why `align`/`reorder` accept $n=0$ or $m=0$).
4. A stage may not assume the order of *unrelated* stages, only that `requires`
   are satisfied.

**Validation** (`validate_plugins`) fails before execution on:

| condition | error |
| --- | --- |
| empty plugin list | `ValueError` |
| duplicate stage name | `ValueError` |
| a `requires` artifact not produced earlier | `ValueError` listing it |
| `requires ∩ produces ≠ ∅` | `ValueError` at `PluginSpec` construction |

### Extending plugins

```python
from sglalign import ArtifactKind, PluginSpec

class AlignBandedPlugin:
    spec = PluginSpec(
        name="align.banded",
        requires=frozenset({ArtifactKind.SEGMENTS}),
        produces=frozenset({ArtifactKind.ALIGNMENT}))

    def __init__(self, band=32):
        self.band = band

    def run(self, ctx, art, doc):
        seg = art.require(ArtifactKind.SEGMENTS)
        art.alignment = ctx.engine.align(
            seg.source, seg.target, metric="hybrid")
```

Then compose: `Pipeline([SentenceSegmentPlugin(), AlignBandedPlugin(), SentenceRenderPlugin()])`.

The only structural rule: a stage that needs reordering information must consume
`MOVES` and declare it in `requires`; it must not recompute matches itself.

---

## 6. Determinism and reproducibility

* Every DP tie-break is fixed and documented (chapters 02 and 03).
* Every greedy sort uses an explicit secondary and tertiary key.
* No stage iterates a `set` or `dict` to build an ordered output.
* `AlignmentResult` carries its own `gap_open` / `gap_extend` /
  `mismatch_threshold`, and `CMIResult` carries the penalties it used, so a
  measurement can be re-derived from the artifact without knowing the config
  that produced it.

---

## 7. Error semantics

| situation | behaviour |
| --- | --- |
| unknown metric name | `KeyError` listing registered names |
| missing required artifact | `LookupError` naming the slot |
| invalid config combination | `ValueError` at construction/first derivation |
| absent optional artifact (e.g. `MOVES` in the renderer) | silently degraded output (no `move` blocks) |
| empty input | empty artifact, no exception |

The last two are deliberate: an optional capability must never force a caller to
construct artifacts it does not care about.

---

## 8. Versioning

* Types may gain fields with defaults (minor).
* Function signatures may gain keyword-only parameters with defaults (minor).
* Removing or renaming a field/slot, or changing a default that alters output, is
  a major change and requires a documented compatibility note.
