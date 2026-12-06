# 02 -- Global alignment (Needleman-Wunsch with affine gaps)

Implementation: `sglalign/sglalign.py::Aligner`.

## 1. Problem

Given $S = (s_1,\dots,s_n)$ and $T = (t_1,\dots,t_m)$ and a symmetric element
similarity $\sigma$, find

$$
\max \; \sum_{(i,j) \in \mathcal{A}} \sigma(s_i, t_j) \;+\; \sum_{\text{gaps}} \left(g_o + (k-1) g_e\right)
$$

over alignments $\mathcal{A}$ that preserve order. A linear gap penalty
fragments one structural edit into many small gaps; the affine form charges a
single open plus a cheap extend, so a deleted run of $k$ units costs
$g_o + k g_e$ rather than $k g_o$.

## 2. Recurrences

Three matrices: $M$ (aligned), $X$ (source deleted), $Y$ (target inserted).

$$
\text{sc}(i,j) = \begin{cases}\sigma(s_i,t_j) & \sigma \ge \tau\\ 1.5\,g_o & \text{otherwise}\end{cases}
$$

$$
\begin{aligned}
M[i,j] &= \max\{M[i-1,j-1], X[i-1,j-1], Y[i-1,j-1]\} + \text{sc}(i,j)\\
X[i,j] &= \max\{M[i-1,j] + g_o,\; X[i-1,j] + g_e\}\\
Y[i,j] &= \max\{M[i,j-1] + g_o,\; Y[i,j-1] + g_e\}
\end{aligned}
$$

$$
M[0,0] = 0,\quad X[i,0] = g_o + (i-1)g_e,\quad Y[0,j] = g_o + (j-1)g_e
$$

The combined cell is $C[i,j] = \max\{M,X,Y\}$; the alignment score is $C[n,m]$.

**Why $1.5 g_o$ for mismatches.** A sub-threshold pair must be *worse* than a
gap run of length one, otherwise the DP pairs unrelated units to collect noise.
With $g_o = -1.5$, a mismatch costs $-2.25$ versus $-1.5$ for an opened gap.

**Vectorisation.** $M$ and $X$ update in NumPy; $Y$ has a column dependency
($Y[i,j]$ depends on $Y[i,j-1]$ and $M[i,j-1]$) and is filled by an inner loop:

```python
yrow[j] = max(M[i, j-1] + g_o, yrow[j-1] + g_e)
```

## 3. Linear space (Myers-Miller)

Full matrices cost $O(nm)$ memory. The default path keeps three row vectors
($O(m)$) and recurses:

1. split $S$ at $i_{\text{mid}} = i_1 + \lfloor (i_2-i_1)/2 \rfloor$;
2. forward vectors for $S[i_1:i_{\text{mid}}]$ vs $T[j_1:j_2]$;
3. backward vectors for the reversed right halves;
4. pick $j^\ast = \arg\max_j \; \text{fwd}[j] + \text{rev}[j]$ and the entering
   state $s^\ast \in \{M,X,Y\}$ achieving it;
5. recurse left $[i_1,i_{\text{mid}}] \times [j_1,j^\ast]$ and right
   $[i_{\text{mid}},i_2] \times [j^\ast,j_2]$ with the continuity state.

Small subproblems ($n=1$ or $m=1$) fall back to an exact submatrix DP with the
forced entry/exit state, which is what preserves optimality at the boundaries.

**Tie-breaking in `_mm`.** Candidates are visited in the fixed order
$M, X, Y$ and the *first* strictly greater value wins
(`if v > best`), so ties resolve to $M$. This is deterministic and documented
because a different rule can change which of two equal-scoring alignments is
reported.

## 4. Forward-backward matrix

For diagnostics:

$$
\mathrm{FB}[i,j] = C_{\text{fwd}}[i,j] + C_{\text{rev}}[i,j] - C_{\text{total}}
$$

Cells on an optimal path have $\mathrm{FB} \approx 0$; off-path cells are
negative. Used by visualisers to highlight the alignment corridor.

## 5. API

| call | space | matrices returned |
| --- | --- | --- |
| `align(...)` | $O(\min(n,m))$ | no |
| `align(..., linear=False)` | $O(nm)$ | $C, M, X, Y$, path |
| `alignfb(...)` | $O(nm)$ | plus `fb_matrix` |
| `with_matrices(...)` | $O(nm)$ | $C, M, X, Y$ |

All three carry `gap_open`, `gap_extend`, `mismatch_threshold` on the result, so
downstream measurement (chapter 05) reconstructs costs from the artifact itself
rather than from global defaults (invariant I1).

## 6. Parameter summary

| symbol | code | default | domain |
| --- | --- | --- | --- |
| $g_o$ | `gap_open` | $-1.5$ | $\le 0$ |
| $g_e$ | `gap_extend` | $-0.2$ | $\le 0$, $g_e \ge g_o$ |
| $\tau$ | `mm_th` | $0.2$ | $[0,1]$ |
| workers | `n_workers` | `None` | $\ge 2$ or `None` |

`CompareConfig` validates $g_e \ge g_o$: an extension more expensive than an
opening would make long gaps impossible and silently reintroduce fragmentation.

## 7. Complexity

| variant | time | space |
| --- | --- | --- |
| full | $O(nm)$ | $O(nm)$ |
| linear | $O(nm)$ | $O(\min(n,m) + \log n)$ |
| forward-backward | $O(nm)$ | $O(nm)$ |

Parallel mode splits the target axis and writes results back in place; it is
only worthwhile when $m \gg$ process start-up cost, which the kernel decides via
`max(1, m // n_workers)` and a guard $m \ge n_{\text{workers}}$.

## 8. Where similarity enters

The aligner accepts a bare callable. In the kernel it is always
`engine.score_fn(metric)`, i.e. a `Metric.score`. Nothing inside the DP knows
which channel is in use -- this is what lets the reordering stage align on the
order-invariant `bag` channel without touching this file (invariant I2).
