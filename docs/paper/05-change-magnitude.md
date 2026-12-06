# 05 -- Change Magnitude Index (CMI)

Implementation: `sglalign/plugins/measure.py` (`compute_cmi`, `merged_cmi`,
`MeasurePlugin`).
Facade: `sglalign.magnitude`.

CMI maps an alignment to a scalar in $[0,1]$: $0$ = identical, $1$ = maximally
different. It exists because an alignment path says *which* units correspond but
not *how much* the text moved.

## 1. Per-pair cost

**Match / mismatch** with similarity $\sigma$:

$$
c = 1 - \sigma
$$

**Gap run of length $k$** with the aligner's own penalties:

$$
C_{\text{gap}} = \lvert g_o\rvert + (k-1)\lvert g_e\rvert,
\qquad
c_{\text{per}} = \frac{C_{\text{gap}}}{k},
\qquad
\tilde c = \frac{c_{\text{per}}}{\lvert g_o\rvert + \lvert g_e\rvert}
$$

A single-unit gap costs $\lvert g_o\rvert/(\lvert g_o\rvert+\lvert g_e\rvert)
\approx 0.88$; longer runs cost less per unit, encoding the linguistic fact that
one contiguous deletion is one edit, not $k$.

Penalties are read from the `AlignmentResult` (chapter 02, section 5), never from
globals -- so a measurement is reproducible from the artifact alone.

## 2. Aggregation

$$
\mathrm{CMI}_{\text{doc}} = \frac{1}{N}\sum_{i=1}^{N} c_i
\qquad N = \text{number of aligned pairs}
$$

**Paragraph CMI** aggregates the same $c_i$ by paragraph membership of the source
unit; **sentence CMI** is $c_i$ itself.

### Directional asymmetry

The alignment score is symmetric, so $\mathrm{CMI}_{\text{doc}}$ is identical in
both directions. Paragraph CMI can differ when a paragraph contains gaps, because
a gap's cost is attributed to the side that owns the unit.
`merged_cmi` averages the two directions:

$$
\mathrm{CMI}_{\text{merged}} = \frac{\mathrm{CMI}_{A\to B} + \mathrm{CMI}_{B\to A}}{2}
$$

## 3. Order decomposition (additive, 6.0.0)

Content cost and order cost are different questions, and the legacy scalar
conflates them: a fully transposed paragraph has $\mathrm{CMI}_{\text{doc}} = 0$
if the pairs match perfectly, while a paragraph whose order is only partly
disrupted can score high through mismatched pairs.

Two additive channels are therefore recorded (they do **not** change
`cmi_document`):

$$
\mathrm{CMI}_{\text{content}} = \mathrm{CMI}_{\text{doc}},
\qquad
\mathrm{CMI}_{\text{order}} = \rho \quad (\text{chapter 03})
$$

with $\rho$ taken from the `MOVES` artifact when present, and estimated from the
shuffled pairs otherwise ($\rho = \lvert\{\text{moved}\}\rvert / \lvert\{\text{matched}\}\rvert$).

A combined reading is available explicitly:

$$
\mathrm{CMI}_{\text{combined}}(w) = 1 - (1-\mathrm{CMI}_{\text{content}})(1 - w\,\mathrm{CMI}_{\text{order}}),
\qquad w \in [0,1]
$$

$w = 0$ recovers the historical document CMI exactly; $w = 1$ makes a pure
transposition count as fully changed. The caller chooses $w$; no default is
imposed, because the right blend is a task-dependent judgement.

Additional additive fields: `n_moves`, `move_mass`.

## 4. API

| call | output |
| --- | --- |
| `compute_cmi(alignment, source_sent_to_para=...)` | `CMIResult`, `direction="a_to_b"` |
| `merged_cmi(ab, ba, ...)` | `CMIResult`, `direction="merged"` |
| `CMIResult.decomposed(w)` | combined scalar |
| `MeasurePlugin(...)` | fills `MEASURES` in a pipeline |

`build_para_sent_map(text)` returns `(sentences, paragraph_index_per_sentence)`
for paragraph-level aggregation.

## 5. Properties

1. $\mathrm{CMI}_{\text{doc}} \in [0,1]$ and is 0 iff every pair is identical and
   no gaps exist.
2. $\mathrm{CMI}_{\text{doc}}$ is direction-invariant (chapter 02 symmetry).
3. $\mathrm{CMI}_{\text{order}} = 0$ whenever the alignment is monotone
   (Proposition 6.1 of chapter 03).
4. `decomposed(0.0)` equals `cmi_document` up to floating-point rounding
   (asserted by the acceptance suite).

## 6. Known limitation

Per-pair costs are averaged unweighted, so one extensively rewritten long
sentence contributes the same as one lightly edited short sentence. A
length-weighted variant (weights $=\lvert s_i\rvert$) would be a natural
extension; it is not implemented because changing the aggregation would break
comparability with 5.x.
