# 03 -- Reordering detection

Implementation: `sglalign/plugins/reorder.py` (`ReorderPlugin`, `monotone_backbone`,
`residual_match`).
Facade: `sglalign.aligner.Aligner.reorderalign`.

This chapter is the algorithmic core of version 6.0.0: the previous
implementation could not distinguish *"this unit moved"* from *"everything after
it shifted"*, and could not see a non-adjacent inversion at all. Both defects
follow from one design error -- using an order-sensitive score to detect order
changes. The stage below separates the two questions.

---

## 1. Problem statement

Given aligned unit sequences $S = (s_1,\dots,s_n)$, $T = (t_1,\dots,t_m)$, find

1. the part of $S$ whose order was **preserved** (the backbone),
2. a matching for the **rest**, allowing moved and lightly rewritten units,
3. a partition of the moved units into **events** and **groups**.

The stage must never report a unit as moved if it stayed on the backbone, and it
must report a unit that genuinely changed position even when that position is far
away and not adjacent to its original one.

### 1.1 The two similarity channels

$$
B(x,y) = \frac{2 \sum_{c} \min(\#_x(c), \#_y(c))}{\lvert x\rvert + \lvert y\rvert}
\qquad \text{(order-invariant)}
$$

$$
F(x,y) \qquad \text{(order-sensitive, chapter 01)}
$$

$B$ answers *"same material?"*; $F$ answers *"same material in the same order?"*.
Matching is driven by $B$; only the classification of an individual event uses
$F$. This is the decisive change: the old code matched on $F$, so a transposed
unit scored low and fell through the threshold into delete+insert.

---

## 2. Step 1 -- monotone backbone

### Definition 2.1 (monotone matching)

A set $\mathcal{B} \subseteq \{1..n\} \times \{1..m\}$ is monotone iff for all
$(i,j), (i',j') \in \mathcal{B}$ with $i < i'$ we have $j < j'$.

### Definition 2.2 (maximum-weight monotone matching)

$$
\mathcal{B}^\ast \;=\; \arg\max_{\mathcal{B} \text{ monotone}}
\sum_{(i,j) \in \mathcal{B}:\, B_{ij} \ge \tau_b} B_{ij}
$$

### Algorithm 2.1

$$
D[i,j] = \max\Bigl(D[i-1,j],\; D[i,j-1],\;
   D[i-1,j-1] + B_{ij}\,[B_{ij} \ge \tau_b]\Bigr), \quad D[0,\cdot]=D[\cdot,0]=0
$$

Backtracking from $(n,m)$:

1. if $B_{ij} \ge \tau_b$ and $\lvert D[i,j] - (D[i-1,j-1]+B_{ij})\rvert < 10^{-12}$
   -- take the diagonal;
2. else if $\lvert D[i,j] - D[i-1,j]\rvert < 10^{-12}$ -- move up;
3. else -- move left.

**Tie-breaking rationale.** Diagonal-first maximises the number of anchors.
Up-before-left makes the *later* source unit the one that appears to have moved
forward, which matches the intuitive reading of $S = (a,b),\, T = (b,a)$:
"$b$ moved in front of $a$", not "$a$ moved behind $b$". Any consistent rule is
acceptable; this one is fixed so results are reproducible.

**Correctness.** The DP considers exactly the three ways a monotone matching can
end at $(i,j)$; by induction on $i+j$ it returns the maximum of Definition 2.2.

**Complexity.** $O(nm)$ time, $O(nm)$ space (the full table is kept because
backtracking needs it; for very long documents a two-row variant with Hirschberg
splitting would apply, which is not yet implemented).

**Range of $\tau_b$.** Default $\tau_b = 0.3$. Lower values admit noise anchors;
higher values push more material into the residual stage, which is bounded by the
assignment cost, so $\tau_b$ behaves as a speed/recall dial rather than a
correctness switch.

---

## 3. Step 2 -- residual assignment

Let $U_S = \{1..n\} \setminus \pi_S(\mathcal{B})$ and
$U_T = \{1..m\} \setminus \pi_T(\mathcal{B})$ be the unused indices.

### Definition 3.1 (assignment weight)

$$
w_{ij} = B_{ij} - \lambda\,\frac{\lvert i - j\rvert}{\max(n,m)}
\quad\text{for } (i,j) \in U_S \times U_T,\; B_{ij} \ge \tau_m
$$

The second term is a **displacement surcharge**: it keeps a moved unit from being
paired with a coincidental match far away, while still preferring the nearest
occurrence of identical content (relevant for repeated sentences).

### Algorithm 3.1

$$
\mathcal{R} = \arg\max_{\text{injective } \mathcal{R} \subseteq U_S \times U_T}
\sum_{(i,j) \in \mathcal{R}} w_{ij}
$$

solved by Hungarian assignment on the padded square matrix of size
$\max(\lvert U_S\rvert, \lvert U_T\rvert)$; pairs assigned to a padding column
carry weight $0$ and are discarded.

**Optimality.** Hungarian returns the exact optimum of Definition 3.1 for
$\lvert U_S\rvert, \lvert U_T\rvert \le 240$. Above that bound the
implementation falls back to greedy matching (descending $w$, ties by ascending
indices), which is **explicitly not optimal**; the bound exists because the
$O(k^3)$ cost would dominate the $O(nm)$ matrix for large residuals.

**Why a bipartite assignment and not a second DP.** A moved unit may travel
backwards *and* another forwards; no monotone structure survives in the residual,
so the order constraint has to be dropped entirely -- which is exactly what
"moved" means.

**Complexity.** Weight construction $O(\lvert U_S\rvert \lvert U_T\rvert)$;
assignment $O(k^3)$ with $k = \max(\lvert U_S\rvert,\lvert U_T\rvert) \le 240$
in exact mode.

---

## 4. Step 3 -- events and groups

Let $\mathcal{M} = \mathcal{B} \cup \mathcal{R}$.

### Definition 4.1 (inversion graph)

$\mathcal{I} = (\mathcal{M}, E)$ with

$$
E = \bigl\{ \{(i,j),(i',j')\} \;:\; (i<i' \land j>j') \lor (i>i' \land j<j') \bigr\}
$$

### Definition 4.2 (move group)

A group is a connected component of $\mathcal{I}$ of size $\ge 2$. Components of
size 1 are not groups: nothing changed order around them.

### Algorithm 4.1 (grouping)

Union-find over $\mathcal{M}$ with all inverse pairs added, then collect
components of size $\ge 2$. Cost $O(\lvert \mathcal{M}\rvert^2)$.

### Definition 4.3 (move event)

For every residual pair $(i,j) \in \mathcal{R}$:

| field | definition |
| --- | --- |
| `source_index`, `target_index` | $i$, $j$ |
| `content_similarity` | $B_{ij}$ |
| `edit_similarity` | $F(s_i, t_j)$ |
| `displacement` | $j - i$ |
| `direction` | `forward` if $j > i$ else `backward` |
| `group` | component id, or `None` if isolated |
| `modified` | $B_{ij} \ge 0.5 \ \land\ F_{ij} + 0.2 < B_{ij}$ |

`modified` captures "moved *and* rewritten": the content survived the move but
the wording did not, so $F$ sits materially below $B$.

### Definition 4.4 (group kind)

For a group with source indices $\pi_S$ and target indices $\pi_T$, sorted by
source index:

| kind | condition |
| --- | --- |
| `swap` | $\lvert \pi_S\rvert = 2$ |
| `rotation` | the target sequence is a one-step cyclic shift of the source sequence |
| `block_move` | the induced permutation has exactly one ascending-run break |
| `mixed` | otherwise |

---

## 5. Summary measures

$$
\rho = 1 - \frac{\lvert\mathcal{B}\rvert}{\lvert\mathcal{M}\rvert},
\qquad
\mu = \frac{\sum_{i \in \pi_S(\mathcal{R})} \lvert s_i\rvert}{\sum_{i} \lvert s_i\rvert}
$$

* $\rho \in [0,1]$ -- share of matched units that left the backbone. $\rho = 0$
  means the alignment is fully monotone.
* $\mu \in [0,1]$ -- share of source characters carried by moved units; the
  length-weighted counterpart of $\rho$.
* `kind` (document level): `none` if no group; `global` if $\rho \ge 0.7$;
  `block` for a single non-swap group; `local` otherwise. It is a **reporting
  label**, never an input to a score.

---

## 6. Guarantees

**Proposition 6.1 (backbone immunity).** A unit matched on the backbone is never
reported as moved.

*Proof.* Move events are generated only from $\mathcal{R}$ (Definition 4.3), and
$\mathcal{B} \cap \mathcal{R} = \emptyset$ by construction of $U_S, U_T$. $\square$

This is the property the 5.x implementation violated: it derived "shuffled" from
`tseq[k] != sorted(tseq)[k]`, i.e. from *displacement* rather than *inversion*,
so an insertion or a single relocation flagged every downstream unit.

**Proposition 6.2 (non-adjacent inversions are found).** Any two matched units
with $i<i'$ and $j>j'$ lie in a common component, hence in a group.

*Proof.* Such a pair is an edge of $\mathcal{I}$ by Definition 4.1; union-find
merges exactly the endpoints of every edge. $\square$

This fixes the second 5.x defect: grouping required the "bad" indices to form a
*contiguous run* and a run of length $\ge 2$, so
`苹果、香蕉、橘子 → 橘子、香蕉、苹果` produced `bad = [0, 4]`, two singleton
runs, and no group at all.

**Proposition 6.3 (alignment totality).** The constructed pair list covers every
source and target unit exactly once.

*Proof.* The construction walks $S$ in order, emitting pending unmatched targets
before each anchor, then trailing unmatched targets; $\mathcal{R}$ is injective
and disjoint from $\mathcal{B}$, so no index is emitted twice. $\square$

---

## 7. Relationship to the previous implementation

The legacy rule and the decomposition coexist. `reorderalign(..., modern=False)`
(default) runs the greedy rule unchanged, so existing callers observe identical
output; `modern=True` and `reorder_pipeline()` use this chapter.

| aspect | legacy (`modern=False`) | decomposition (`modern=True`) |
| --- | --- | --- |
| matching score | $F$ (order-sensitive) | $B$ (order-invariant) |
| matching rule | global greedy on raw similarity | monotone backbone + Hungarian residual |
| affected set | every element whose index shifted | only residual matches |
| group detection | contiguous "bad" runs of length $\ge 2$ | union-find over the inversion graph |
| move classification | none | direction, displacement, kind, `modified` |
| isolated move | impossible to express | `group = None` |
| cost | $O(nm\log nm)$ greedy sort | $O(nm) + O(k^3)$ |
| reported fields | `is_shuffled`, `shuffle_groups` | plus `moves` (events, groups, $\rho$, $\mu$, kind) |

`is_shuffled` and `shuffle_groups` are populated on both paths; under
`modern=True` their meaning is "left the backbone" rather than "index shifted".

---

## 8. Known limitations

1. **Repeated units.** If the same sentence appears several times, the backbone
   picks the earliest consistent pairing. Pairings that differ only by which
   duplicate is "the anchor" are indistinguishable under Definition 2.2; the
   displacement surcharge makes the residual prefer the nearest occurrence, but
   the anchor choice remains arbitrary among equals.
2. **Swap plus rewrite below $\tau_m$.** A unit that moved *and* was rewritten
   beyond $\tau_m$ of $B$ is unrecoverable as a move; it is reported as a
   deletion and an insertion. Lowering $\tau_m$ recovers such pairs at the cost
   of spurious matches.
3. **Function-word substitutions.** `把 → 被` inside a reordered clause becomes
   delete+insert at the token level, because no move candidate reaches
   $B \ge \tau_m$. Representing "move + substitute" as one event would require a
   compound event type; not implemented.
4. **Grouping cost** is $O(\lvert\mathcal{M}\rvert^2)$; for documents with more
   than a few thousand units the component pass dominates. A sweep-line over the
   target index would reduce it to $O(k \log k)$.
5. **Backbone memory** is $O(nm)$; Hirschberg splitting of Algorithm 2.1 is the
   standard remedy and is not implemented.
