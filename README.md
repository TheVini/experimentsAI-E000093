# E000093 — Does widening the ternary Walsh-Hadamard head close its accuracy gap to the dense head on CIFAR-100? Zero-padding to 2x and 4x width

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000093 |
| Techniques | ACDC-style Walsh-Hadamard head (learned diagonals), ternary weights (BitNet b1.58 absmean), head width scaling by zero padding, parameter-matched low-rank head, one-sided Welch contrasts with Holm, independent tuning draws per arm |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered two-test design with a gap measured in the same experiment, equal tuning budget per arm (12 independent trials of 3 tuning seeds) and 10 seeds: widening the ternary Walsh-Hadamard head to 1024 recovers 58% of the dense-head gap (62.07% against 59.92% and 63.65%), with a recovery contrast of +0.28 pp [+0.06, +0.51]; Shows that the recovery needs a large expansion: 2x width recovers nothing (-0.12 pp [-0.47, +0.23]) and 4x recovers about 2.2 of the 3.7 pp, so a practitioner who wants the ternary structured head to approach the dense one must pay for a 4x wider classifier input; Exposes that a rank-2 low-rank head is a degenerate baseline (21.24%), which prevents over-reading the +40.8 pp comparison / − The recovery is narrow (contrast +0.28 pp, lower limit +0.06) and the 4x head is still 1.59 pp below the dense head; with 10 seeds and 12 tuning trials the half-gap threshold is close to the estimate; The low-rank comparison is uninformative: rank 2 at width 1024 is a two-dimensional bottleneck that reaches 21.24%, so it cannot show that the structured head beats a competent low-rank head; a higher rank or a tuned low-rank width was not tested; Widening enlarges the full-precision classifier (102 500 weights at 1024 against 25 700) and the transform is run as a dense matmul, so the total parameters and the measured seconds do not show a saving; one CNN trunk, CIFAR-100, AdamW, one ternary scheme |
| Potential benefits | Indicates that the accuracy gap of a ternary Walsh-Hadamard head can be reduced by widening it fourfold, at the price of a larger classifier, and that doubling the width is not enough |
| Processing time | 01:46:07 |
| Conclusion | H1 is supported by the pre-registered rule, but only the first half is informative. T1 (recovery): the gap of the width-256 ternary Walsh-Hadamard head to the dense head measured here is G = 3.73 pp (dense 63.65% against 59.92%; E000030: 3.90 pp); the 4x head (width 1024) reaches 62.07%, recovering 58% of the gap; the contrast acc(4x) - 0.5 acc(dense) - 0.5 acc(1x) = +0.28 pp, 95% CI [+0.06, +0.51], Holm p = 0.008, so more than half of the gap is recovered, narrowly. T2 (low rank): the 4x head beats the rank-2 low-rank head by +40.83 pp [+40.42, +41.23] (Holm p < 1e-23), but the rank-2 head reaches only 21.24% [20.86, 21.62] because a rank-2 map passes two numbers per layer, so this comparison is trivial and the low-rank head is not a useful baseline (my expectation that it would be a strong baseline was wrong). Exploratory: the 2x head (width 512) recovers nothing (59.80% against 59.92%, difference -0.12 pp [-0.47, +0.23], fraction -0.03); the 4x head is still 1.59 pp [1.31, 1.86] below the dense head (Cohen's d -5.47); no run diverged (50 final runs). The tuning is noisy: the best tuned validation accuracy of the 512-wide head (55.61%) was higher than that of the 256-wide head (54.03%), but the test accuracies are equal. |
| Concluded on | 2026-12-26 |
| Fields that may benefit | structured layers, quantization |
| Relevance at conclusion | 2.48 |
| Relevance at last commit | 2.48 |
| DOI (Zenodo) | [10.5281/zenodo.25664480](https://doi.org/10.5281/zenodo.25664480) (all versions); v1.0.0: [10.5281/zenodo.25664481](https://doi.org/10.5281/zenodo.25664481) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000093](https://huggingface.co/datasets/Vigomba/experimentsAI-E000093) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-26 · ERS at conclusion: 2.48 · ERS at last commit: 2.48 · Total processing time: 01:46:06 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · New experiment (queue of 2026-12-25) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000093` before the first tuning run.

## 1. Intention and hypothesis

E000030 found that the ternary ACDC-style Walsh-Hadamard head (`D3·H·D2·H·D1`, ternary diagonals, 768 head weights per two layers at width 256) loses 3.90 pp of CIFAR-100 test accuracy against a full-precision dense head (`wht2_tern` 58.49% against `dense` 62.40%), 3.2 times the CIFAR-10 loss (E000013, 1.21 pp). A structured layer with few parameters can be made wider cheaply: zero-padding the 128 trunk features to 512 or 1024 and keeping both head layers that wide adds only 3 diagonals of that width per layer, while the cost is a larger classifier input. Whether the width recovers the loss is open; the ACDC paper [1] tested replacing dense layers in image recognition networks, not a ternary version, and the searches of 2026-12-25 found evidence that widening offsets the loss of low-bit weights for other models (wide residual networks with one bit per weight [2]; a width-scaling question for binary-hybrid vision transformers [3]) but nothing that combines ternary Walsh-Hadamard layers with width.

- **Arms (5):** `dense` (Linear 128-256-256, full precision, the reference of E000030); `wht2_tern_w256` (the `wht2_tern` of E000030, W1); `wht2_tern_w512` (both layers 512 wide, 128 features zero-padded to 512; W2, 2x); `wht2_tern_w1024` (zero-padded to 1024, 4x; W4); `lowrank_w1024` (rank-2 factorised layers Linear(d, 2) then Linear(2, 1024) at width 1024, full precision, 12 544 head parameters against 12 288 for W4, both counted with biases and batch-normalization parameters; L). The convolutional trunk, the classifier (100 outputs, full precision, input width = head width), the optimizer and the schedule are as in E000030. The low-rank arm is full precision, which favours it; a ternary low-rank head is not tested.
- **Training and tuning:** AdamW with OneCycle (15% warm-up), batch 256, bf16, CIFAR-100 with crop-and-flip; **12 independent random-search trials per arm** (own random stream per arm; lr log-U[3e-4, 1e-2], weight decay log-U[1e-5, 0.1], head-initialization multiplier log-U[0.1, 3]), 15 epochs on the 45k/5k split with seed 1000, the best 3 trials re-run with seeds 1001 and 1002 (each with its own validation split), winner by mean validation accuracy over the 3 seeds; **10 final seeds** (0 to 9) with 30 epochs on the full training set and last-epoch test accuracy; a diverged run is scored 1% (chance). 5 arms × (18 tuning + 10 final) = 140 runs.
- **Gap and recovery (fixed now):** G = acc(dense) − acc(W1), measured in this experiment (E000030 measured 3.90 pp).
- **Confirmatory family (2 tests, Holm, one-sided Welch-Satterthwaite):** **T1 recovery:** contrast c = acc(W4) − 0.5·acc(dense) − 0.5·acc(W1), H0: c ≤ 0 (W4 recovers at most half of G); rejecting shows more than half of the gap is recovered; if G ≤ 0 the test is void. **T2 low rank:** acc(W4) − acc(L), H0: difference ≤ 1.0 pp. **H1** is supported if both are rejected at Holm-adjusted α = 0.05 (and G > 0); otherwise *not supported* (each test reported as shown or not shown).
- **Exploratory (uncorrected):** the same recovery contrast for the 2x head, the fraction of the gap recovered by each head, Welch differences between all arms (W2 − W1, W4 − W1, W4 − W2, W4 − dense, L − W1, L − dense), seconds per run, divergences.
- **Expectation written before the run:** widening a structured head with ternary diagonals should help substantially because the head is the bottleneck of the 3.90 pp loss (the width-256 ternary dense head loses nothing, E000030), so I expect the 4x head to recover more than half of the gap; I am less sure that it beats the low-rank head by more than 1 pp, because a full-precision rank-2 head is a strong baseline at the same width (the classifier input is the same). I regard the joint H1 as more likely than not but not certain; the queue note calls partial novelty (the setting).
- **Disclosure:** before this plan I read the results of E000030 and E000038 (the dense, ternary and WHT heads at width 256 and the low-rank-plus-Hadamard comparison); I ran no accuracy-producing run of the new arms except a 1-epoch speed test of each arm (logged, counted, not used for any decision), and tested the analysis on synthetic data only.
- **Literature (two real searches, 2026-12-25):** the ACDC layer replaces dense layers with diagonal matrices and a fast transform at O(N) parameters and O(N log N) operations [1]; no source applies ACDC- or Hadamard-style layers to ternary weights (ternary networks such as FATNN are studied without them); wide residual networks with one bit per weight gain most on CIFAR-100 (about 3% test error) [2] and a binary-hybrid vision transformer study asks whether more width offsets the loss from quantization, calling it under-explored [3]; no study widens a ternary Walsh-Hadamard head on CIFAR-100.

## 2. Methodology

### 2.1 Data
CIFAR-100 (50 000 training and 10 000 test images, 100 fine classes, per-channel normalization with CIFAR-100 statistics), random crop with reflect padding of 4 and horizontal flip on the GPU. Tuning uses a fixed 45 000/5 000 split (permutation seed 12345 for the tuning seed 1000, 12346 and 12347 for the others); the test set only in final runs.

### 2.2 Models
The trunk of E000030 (conv 64-64-128-128 with batch normalization, ReLU and max-pooling after blocks 2 to 4, global average pooling), a head of two layers `Layer → BatchNorm → ReLU` of the arm's kind and width and a full-precision linear classifier. `Layer` is `Linear` (dense), the ACDC-style layer `D3·H·D2·H·D1` with the fixed orthonormal Walsh-Hadamard matrix H and ternary (absmean, straight-through estimator) diagonals applied to the zero-padded features, or the rank-2 factorization. The WHT layer is a dense matmul by H on the GPU in these runs; its analytic cost is n·log2 n additions.

### 2.3 Reproduce
```bash
cd experiments/E000093-widening-wht-head-cifar100
uv sync --frozen && bash scripts/reproduce.sh
```
CIFAR-100 is downloaded on first use (about 161 MB).

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 50 final runs (10 seeds in each of 5 arms), 0 diverged; tuned configurations in `configs/best_*.yaml`.

### 3.1 Accuracy by arm, confirmatory tests and exploratory comparisons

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


**Reading by the pre-registered rule:** T1 is rejected (the 4x head recovers more than half of the gap: contrast +0.28 pp, Holm p = 0.008) and T2 is rejected (the 4x head beats the low-rank head by far more than 1 pp), so H1 is **supported**. The two halves are not equally informative: the recovery is narrow (lower limit +0.06 pp) and the low-rank comparison is trivial (the rank-2 head reaches 21.24%). The expectation written before the run (the 4x head recovers more than half; less sure it beats the low-rank head by 1 pp because a full-precision rank-2 head is a strong baseline) was right on the first half and wrong on the second: the low-rank head is not strong at all.

### 3.2 Exploratory comparisons (uncorrected)
- The 2x head (width 512) recovers none of the gap: 59.80% against 59.92% (-0.12 pp [-0.47, +0.23]), fraction -0.03; the 4x head gains 2.15 pp over the 1x head and 2.26 pp over the 2x head (d +7.51 and +6.50).
- The 4x head is 1.59 pp [1.31, 1.86] below the dense head (d -5.47): the gap is reduced from 3.73 to 1.59 pp but not closed.
- Tuning: tuned validation accuracy (mean of 3 tuning seeds): dense 59.98, 1x 54.03, 2x 55.61, 4x 56.95, low-rank 17.37; the 2x head looked better than the 1x head in tuning (+1.6 pp) but not on the test set, which shows the noise of 12-trial tuning.

#### Exploratory and unexpected findings
- A rank-2 factorised head at width 1024 passes only two numbers through each layer and collapses to 21.24% accuracy; it was designed as a parameter-matched baseline (12 544 against 12 288 head parameters) and turned out not to be a competent comparison.
- The width gain is non-linear: nothing at 2x and +2.15 pp at 4x, so the capacity limit of the structured head is not a simple function of the zero-padded width.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 final seeds vary the initialization, the order of the training batches and the augmentation draws; the training set and the test set are the fixed CIFAR-100 sets (there is no new data per seed), so the intervals do not cover other training subsets or other test sets. The tuning seeds vary the initialization and the 5 000-image validation split.
- **Tuning.** Every arm has its own 12 independent random-search trials and 3 tuning seeds (an independent draw per arm), so the tuning budget is equal; with 12 trials the tuned optimum is noisy, and tuning is done at 15 epochs while the final runs use 30, so a configuration that suits 15 epochs may not suit 30; the width-1024 arms are tuned in their own search.
- **Gap measured in the same experiment.** The recovery is defined against the gap G of this experiment, not against the 3.90 pp of E000030; G can differ from 3.90 pp because of the new tuning protocol.
- **Low-rank baseline.** Full precision, rank 2 and the same width, so it has a larger classifier input than the width-256 arms; it is a comparison at the same head width and about the same number of head weights, not at the same total parameter count (the classifier of the 1024-wide arms has 102 500 weights against 25 700).
- **Parameter count and cost.** Widening the head enlarges the classifier (full precision); the ternary head weights stay few but the total model grows; the analytic cost counts n·log2 n additions for the transform, but the measured seconds per run use a dense matmul and are not a cost claim.
- **Multiple comparisons.** Two confirmatory tests with Holm; everything else is exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Scope.** One CNN trunk, CIFAR-100, widths 256, 512 and 1024, one ternary scheme, AdamW; no other dataset and no larger trunk.
- **Results-time caveats.** The recovery contrast is close to zero (lower limit +0.06 pp); the rank-2 low-rank comparison is uninformative because that head is a two-dimensional bottleneck; the tuning is noisy (the 2x head looks better than the 1x head on validation and not on test); widening also enlarges the full-precision classifier.

### 3.5 Findings registered
- **F-176 (positive):** the fourfold-wide ternary Walsh-Hadamard head recovers 58% of the gap to the dense head (contrast +0.28 pp [+0.06, +0.51]).
- **F-177 (negative):** the twofold-wide head recovers nothing and the fourfold head stays 1.59 pp below the dense head.
- **F-178 (null):** the rank-2 low-rank head reaches only 21.24%; the comparison is satisfied but uninformative.

## 4. Paper draft

**Abstract.** A ternary ACDC-style Walsh-Hadamard head loses several points of CIFAR-100 accuracy against a dense head, and widening is a cheap way to add capacity to a structured layer. We zero-padded the 128 trunk features to 512 or 1024 before the head, tuned each of five arms with 12 independent trials of 3 tuning seeds and trained 10 seeds each: the dense head (63.65%), the ternary head at widths 256, 512 and 1024 (59.92%, 59.80%, 62.07%) and a rank-2 low-rank head at width 1024 (21.24%). The pre-registered claim is supported: the 4x head recovers 58% of the 3.73 pp gap (recovery contrast +0.28 pp, 95% CI [+0.06, +0.51]) and beats the low-rank head by +40.8 pp, although the latter comparison is trivial because a rank-2 head is a two-dimensional bottleneck. The 2x head recovers nothing, and the 4x head remains 1.59 pp below the dense head. Scope is one CNN, CIFAR-100, AdamW and one ternary scheme.

**Discussion.** Widening the ternary Walsh-Hadamard head fourfold recovers more than half of the CIFAR-100 gap to the dense head, but twofold does nothing and even the fourfold head stays 1.6 pp below it; the structured head needs a large expansion and a larger classifier. The low-rank comparison shows only that a rank-2 head is a two-dimensional bottleneck. The result holds for one CNN trunk, one optimizer and 10 seeds with a recovery interval that reaches +0.06 pp.

**Conclusion.** The pre-registered claim is supported: the 4x head recovers 58% of the gap and beats the low-rank head, the latter trivially.

## 5. Relevance score

Both dates: 2026-12-26. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; the searches found the ACDC layer and widening for other low-bit models separately and nothing combining them with ternary diagonals on CIFAR-100, scored 2.5; E: anchor 3 is |d| >= 0.5 with p < 0.05 or equivalence and anchor 5 needs 10 seeds and 2+ datasets; 10 seeds and clear width effects but a narrow recovery contrast, a trivial second test and one dataset, scored 3.0; A: "gain only in a narrow toy setting" = 1 and "10% gain on a standard benchmark" = 3, guidance with no gain over the dense head, scored 1.5; C: "active topic" = 3, scored 3.0). Hand computation: 0.25·2.5 + 0.25·3.0 + 0.15·3.0 + 0.10·1.25 + 0.15·1.5 + 0.10·3.0 = 0.625 + 0.750 + 0.450 + 0.125 + 0.225 + 0.300 = 2.475. ERS = **2.48** (N 2.5, E 3.0, R 3.0, T 1.25, A 1.5, C 3.0; 2.475 rounded half-up).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.5 | The two 2026-12-25 searches (snippet-level) found the ACDC layer, widening that offsets low-bit weights in other models (one-bit wide residual networks, binary-hybrid transformers) and ternary networks without structured layers, but nothing that widens a ternary Walsh-Hadamard head on CIFAR-100: separate known ideas combined in a new setting. |
| E evidence | 3.0 | The pre-registered claim is supported but narrowly: 10 seeds, 5 arms, recovery contrast +0.28 pp [+0.06, +0.51] (Holm p = 0.008) and the 2x and 4x widths separate clearly (d 6.5 to 7.5); the low-rank half is trivial (21.24%), one dataset and one CNN. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit 49baea5); one-command script; CIFAR-100 download only; 01:46:06 of summed run time; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory experiment on a small CNN; no application. |
| A applicability | 1.5 | Practical guidance for structured ternary heads: a fourfold wider Walsh-Hadamard head closes about 58% of the CIFAR-100 gap to a dense head but stays 1.6 pp below it and needs a larger classifier, and a twofold width does nothing; no gain over the dense head. |
| C timeliness | 3.0 | Ternary and 1.58-bit networks and structured efficient layers are active topics in the 2026 papers returned by the searches. |

Search queries: "ACDC structured efficient linear layer Walsh-Hadamard diagonal layers ternary quantization width expansion image classification head"; "widening neural network layers compensates low-bit ternary weights accuracy loss width multiplier structured fast transform layers CIFAR-100".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-26: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000061 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 4.0 | 2.25 |
| E000088 | 1.5 | 1.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 1.73 |
| E000089 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.23 |
| E000090 | 2.5 | 4.0 | 3.0 | 3 | 1.25 | 2.0 | 3.0 | 2.80 |
| E000091 | 2.5 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.68 |
| **E000093 (this)** | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.48 |

- WARN: R: sentence identical to E000061: "no clean-clone run and no third-party reproduction...."  [+4 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. Moczulski et al. (2015), ACDC: a structured efficient linear layer (arXiv:1511.05946).
2. McDonnell (2018), Training wide residual networks for deployment using a single bit for each weight (arXiv:1802.08530).
3. Binary-hybrid vision transformer width-scaling study, TU Delft repository (found in the 2026-12-25 search; title not retrieved).
4. E000030, E000013, E000038 (this repository), parents.
