# 01 -- Hybrid similarity $F(x,y)$

Implementation: `sglalign/metrics.py::HybridMetric`, `compute_raw`.
Public facade: `sglalign.similarity.hybrid_similarity`.

## 1. Definition

$$
F(x,y) \;=\; \ell_p \cdot \ell_r \cdot \frac{S_{\text{base}} + \Delta\, w_{\text{disp}}}{1 + w_{\text{disp}}}
$$

with the components below. $F$ is symmetric in $x,y$, lies in $[0,1]$, and is
the **only** similarity that any published number in this library is derived
from.

### 1.1 Character-set gate

$$
\mathrm{ov}(x,y) = \frac{\lvert \mathrm{set}(x) \cap \mathrm{set}(y)\rvert}{\min(\lvert \mathrm{set}(x)\rvert, \lvert \mathrm{set}(y)\rvert)}
$$

If $\mathrm{ov}(x,y) < \theta_{\text{ch}}$ (default $0.1$), $F = 0$ and no matrix
is allocated. Cost: $O(n + m)$. This removes the majority of unrelated pairs
before any quadratic work.

### 1.2 Weighted $n$-gram Dice

$$
K = \max\!\left(1, \lfloor \log_2(\min(n,m)) \rfloor - 1\right), \qquad
D_k(x,y) = \frac{2\,\lvert G_k(x) \cap G_k(y)\rvert}{\lvert G_k(x)\rvert + \lvert G_k(y)\rvert}
$$

with multiset intersection. Weights decay sub-Zipfian:

$$
w_k = \frac{1}{k \ln(k+1)}, \qquad
\bar w_k = \frac{w_k}{\sum_{i=1}^{K} w_i}, \qquad
S_{\text{dice}} = \sum_{k=1}^{K} \bar w_k D_k(x,y)
$$

$k = 1$ therefore carries roughly three times the weight of $k = 4$: character
tolerance dominates, higher orders prevent drift.

### 1.3 Longest common subsequence

$$
\mathrm{LCS}(x,y) = \frac{2\,\lvert \mathrm{LCS}(x,y)\rvert}{n + m}
$$

Computed by row-wise DP with two rows, $O(nm)$ time and $O(\min(n,m))$ space.

### 1.4 Order agreement (ROC)

Given $y$, record every occurrence position of each character. Scanning $x$
left to right yields an index sequence $\mathbf{i}$. Then

$$
\mathrm{ROC}(x,y) = \frac{\mathrm{LIS}(\mathbf{i})}{\lvert \mathbf{i}\rvert}
$$

with LIS in $O(n \log n)$ (patience sorting). $\mathrm{ROC} \to 1$ means shared
characters keep their relative order.

### 1.5 Dispersion consistency

For the matched positions $\mathbf{p}_x, \mathbf{p}_y$ collected from the $k=1$
pass (extended to orders $k \le \log(\bar n)+1$):

$$
\delta(\mathbf{p}, L) = \min\!\left(\frac{\sigma(\mathbf{p})}{L/2}, 1\right), \qquad
\Delta = 1 - \lvert \delta_x - \delta_y\rvert
$$

Localised edits cluster (small $\delta$); structural reorganisation scatters
(large $\delta$). $\Delta \approx 1$ when both sides are similarly localised or
similarly scattered.

### 1.6 Structural ratio and base blend

$$
r_s = \frac{\ln(\min(n,m)+1)}{\ln(\max(n,m) + \lvert\Sigma\rvert + 1)} \cdot \frac{C(x) + C(y)}{2},
\qquad
S_{\text{base}} = S_{\text{dice}}(1 - r_s) + \mathrm{LCS}\, r_s
$$

Small $r_s$ (short, low-complexity) $\Rightarrow$ Dice dominates. Large $r_s$
(long, rich vocabulary) $\Rightarrow$ sequence structure dominates.

### 1.7 Dispersion reward

With $m_1$ the number of 1-gram matches, $n_{\min} = \min(n,m)$ and
$\varepsilon_r = 1/(\lvert\Sigma\rvert + 1)$:

$$
c_f = \max\!\left(0, \frac{m_1/n_{\min} - \varepsilon_r}{1 - \varepsilon_r}\right),
\qquad
w_{\text{disp}} = c_f \cdot \frac{C(x) + C(y)}{2}
$$

The reward $\Delta w_{\text{disp}}$ can lift the base score only when the match
count exceeds the random-draw baseline, and the denominator normalises it so it
cannot dominate.

### 1.8 Logic reward and length penalty

$$
\ell_r = \mathrm{ROC}^{\,1/(C_{\text{mean}} + \varepsilon)},
\qquad
\ell_p = \left(\frac{n_{\min}}{n_{\max}}\right)^{\ln(n_{\min}+1)/\ln(n_{\max}+1)}
$$

$\ell_r$ penalises disorder; the exponent relaxes the penalty for high-complexity
texts. $\ell_p$ is a sublinear damping factor so that a short fragment may still
match a longer text ($5{:}20 \Rightarrow \ell_p \approx 0.56$, not $0.25$).

## 2. Properties

1. **Symmetry.** Every term is symmetric in $x,y$; the cache key is unordered in
   practice because callers pass pairs, but `_cached` keys are ordered and the
   function is called in a fixed direction per stage.
2. **Range.** All components lie in $[0,1]$ and $\ell_p, \ell_r \le 1$, hence
   $F \in [0,1]$.
3. **Monotone in order.** For fixed multisets, $F$ is non-decreasing in
   $\mathrm{ROC}$.

## 3. Order sensitivity is deliberate

For a pure transposition, $S_{\text{dice}}$ is near 1 while $\mathrm{ROC}$ drops,
so $F$ drops sharply:

| pair | $F$ | $B$ (chapter 03) |
| --- | --- | --- |
| 他不但成绩好，而且乐于助人 / 他不但乐于助人，而且成绩好 | 0.430 | 1.00 |
| 因为下雨，所以比赛取消了 / 比赛取消了，因为下雨 | 0.316 | 0.91 |
| 今天天气很好，我们去公园散步 / 今天天气很差，我们在家休息 | 0.667 | 0.59 |

This is intentional: $F$ answers "is this the same text, in the same order?".
Answering "is this the same material, rearranged?" is the job of the
order-invariant channel $B$ (chapter 03); mixing the two into one number would
destroy the discriminating power of both. Consequently $F$ is **unchanged**
in 6.0.0 (contract C2).

## 4. Parameter summary

| symbol | code | default | domain |
| --- | --- | --- | --- |
| $\theta_{\text{ch}}$ | `char_th` | 0.1 | $[0,1]$ |
| $\varepsilon$ | `1e-9` | $10^{-9}$ | -- |
| cache size | `lru_cache(maxsize=4096)` | 4096 | $\ge 1$ |

## 5. Complexity

| quantity | time | space |
| --- | --- | --- |
| gate | $O(n+m)$ | $O(\lvert\Sigma\rvert)$ |
| Dice, all orders | $O(K(n+m))$ | $O(n+m)$ |
| LCS | $O(nm)$ | $O(\min(n,m))$ |
| ROC | $O(n \log n)$ | $O(n)$ |
| total | $O(nm)$ | $O(n+m)$ |

The LRU cache makes repeated evaluation of the same pair $O(1)$ after the first
call; `sglalign.metrics.cache_info()` exposes hit statistics.

## 6. Extended output

`hybriddetail` returns `SimilarityResult`, which additionally carries the
order-analysis channels:

| field | meaning |
| --- | --- |
| `bag_score` | $B(x,y)$ |
| `reorder_ratio` | $\rho = 1 - \mathrm{ROC}$ |
| `reorder_kind` | `none` / `local` / `block` / `global` (reporting label) |

These are additive and never enter $F$ (contract C3).
