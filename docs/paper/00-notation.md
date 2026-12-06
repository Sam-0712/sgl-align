# 00 -- Notation and conventions

## Symbols

| Symbol | Meaning |
| --- | --- |
| $x, y$ | unit strings (a detector pair); $x$ is the **source**, $y$ the **target** |
| $n, m$ | lengths: $n = \lvert x\rvert$, $m = \lvert y\rvert$ |
| $S, T$ | sequences of units, $S = (s_1,\dots,s_n)$, $T = (t_1,\dots,t_m)$ |
| $\Sigma$ | joint alphabet, $\Sigma = \mathrm{set}(x) \cup \mathrm{set}(y)$ |
| $G_k(\cdot)$ | multiset of character $k$-grams |
| $C(s)$ | character complexity, $C(s) = \lvert \mathrm{set}(s)\rvert / \lvert s\rvert$ |
| $\sigma(a,b)$ | element similarity, $\sigma \in [0,1]$ |
| $\tau$ | mismatch threshold (`mm_th`) |
| $g_o, g_e$ | gap open / gap extend penalties, both $\le 0$ |
| $B_{ij}$ | order-invariant similarity of units $i, j$ |
| $\mathcal{B}$ | monotone backbone (a set of index pairs) |
| $\mathcal{R}$ | residual matching (index pairs plus weights) |
| $\mathcal{I}$ | inversion graph |
| $\rho$ | reorder ratio, $\rho = 1 - \lvert\mathcal{B}\rvert/\lvert\mathcal{M}\rvert$ |
| $\lambda$ | displacement surcharge (`position_penalty`) |
| $\tau_b, \tau_m$ | backbone / move thresholds |
| $\mu$ | moved character mass (`move_mass`) |

## Conventions

* **Index base.** Equations are 1-based, code is 0-based; wherever the mapping
  matters the text says so explicitly.
* **Ranges.** Scores and ratios lie in $[0,1]$. Penalties are non-positive.
* **Tie-breaking** is always specified. The rules used are:
  - maximum-weight selection: keep the first candidate in scanning order;
  - DP backtracking: diagonal, then vertical, then horizontal (see chapter 02);
  - monotone backbone: diagonal first (maximises anchors), then vertical
    (see chapter 03);
  - greedy assignment fallback: descending weight, then ascending source index,
    then ascending target index.
* **Determinism.** No result depends on `dict`/`set` iteration order. Every
  accumulator is a list or an explicitly sorted structure.
* **Rounding.** Type-level serialisation rounds to 4 decimals; internal
  computation never rounds.

## Notation for functions

$$
F(x,y) \;\; \text{hybrid similarity} \qquad
B(x,y) \;\; \text{bag similarity} \qquad
\mathrm{ROC}(x,y) \;\; \text{order agreement}
$$

$$
D_k(x,y) \;\; k\text{-gram Dice} \qquad
\delta(\cdot) \;\; \text{position dispersion} \qquad
\Delta \;\; \text{dispersion consistency}
$$

## Complexity notation

Reported as $(\text{time};\ \text{space})$ per call unless stated otherwise.
$c$ denotes the LRU entry bound of the matrix cache, so cached use costs
$O(1)$ per lookup after an $O(nm)$ fill.

## Cross-references

| Chapter | Depends on |
| --- | --- |
| 01 hybrid similarity | 00 |
| 02 global alignment | 00, 01 (as $\sigma$) |
| 03 reordering | 00, 02 ($\sigma$), 01 ($F$ as edit score) |
| 04 word alignment | 00, 01, 02, 06 |
| 05 change magnitude | 00, 02, 03 |
| 06 character diff | 00, 02 |
