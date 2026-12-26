| Arm | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged |
|---|---|---|---|---|---|
| dense | 10 | 63.65 ± 0.32 | [63.43, 63.88] | 67 | 0 |
| wht2_tern_w256 | 10 | 59.92 ± 0.31 | [59.70, 60.14] | 71 | 0 |
| wht2_tern_w512 | 10 | 59.80 ± 0.42 | [59.51, 60.10] | 72 | 0 |
| wht2_tern_w1024 | 10 | 62.07 ± 0.26 | [61.88, 62.25] | 73 | 0 |
| lowrank_w1024 | 10 | 21.24 ± 0.53 | [20.86, 21.62] | 67 | 0 |

Gap of the width-256 ternary WHT head to the dense head: G = +3.73 pp (E000030: 3.90 pp). Fraction of the gap recovered by the 4x head: 0.58.

Confirmatory (one-sided Welch-Satterthwaite, Holm over 2)

| Test | estimate (pp) | 95% CI (two-sided) | df | p (raw, one-sided) | p (Holm) | result |
|---|---|---|---|---|---|---|
| T1 recovery: W4 - 0.5 D - 0.5 W1 > 0 | +0.28 | [+0.06, +0.51] | 21.3 | 0.008232 | 0.008232 | rejected: shown |
| T2 W4 - low-rank > 1.0 pp | +40.83 | [+40.42, +41.23] | 13.0 | 9.775e-25 | 1.955e-24 | rejected: shown |

H1 (both T1 and T2): **supported**

Exploratory (uncorrected)

- 2x head recovery contrast W2 - 0.5 D - 0.5 W1 = -1.98 pp (one-sided p = 1); fraction of the gap recovered by the 2x head: -0.03

| Comparison | Δ (pp) | 95% CI | Cohen's d | p (raw, two-sided) |
|---|---|---|---|---|
| wht2_tern_w512 - wht2_tern_w256 | -0.12 | [-0.47, +0.23] | -0.32 | 0.4876 |
| wht2_tern_w1024 - wht2_tern_w256 | +2.15 | [+1.88, +2.42] | +7.51 | 3.28e-12 |
| wht2_tern_w1024 - wht2_tern_w512 | +2.26 | [+1.93, +2.60] | +6.50 | 2.979e-10 |
| wht2_tern_w1024 - dense | -1.59 | [-1.86, -1.31] | -5.47 | 6.043e-10 |
| lowrank_w1024 - wht2_tern_w256 | -38.68 | [-39.10, -38.26] | -88.61 | 3.078e-26 |
| lowrank_w1024 - dense | -42.41 | [-42.83, -41.99] | -96.59 | 4.327e-27 |
