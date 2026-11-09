# Old goose corpora vs new agentic corpus — dataset and model-result comparison

Compiled 2026-11-10 from the archived goose runs (`archive_goose_20261104/`,
`runs/thinking_on_20261106/`) and the new bench-eval agent-trace corpus
(`data/`, `results/`, `reports/`). All metrics are 5-fold OOF on the
respective cleaned dataset; absolute token numbers are **not** directly
comparable across corpora — relative metrics are.

## 1. Corpora

| property | old all-thinking goose | old mixed goose | new agentic bench-eval |
|---|---|---|---|
| location | `runs/thinking_on_20261106/` | `archive_goose_20261104/` | `data/` + `results/` |
| cleaned runs | 5,260 | 5,333 | 5,442 |
| task structure | 13 synthetic task types (~400 each) | 13 synthetic task types (~410 each) | 20 real benchmarks (locomo 1,539, frames 819, spreadsheetbench 388, agentharm 352, dsbench 300, officebench 300, …) |
| thinking setting | all on | off 2,731 / on 2,602 | all on |
| requests per run | mean 1.7, median 2, max 2 | ~1–2 | **mean 10.6, median 7, max 56** |
| target mean | 1,020 | 459 | 2,368 |
| target median | 675 | 189 | 1,221 |
| p90 / p99 / max | 2,270 / 4,823 / 9,418 | 1,203 / 3,041 / 8,137 | **4,762 / 18,880 / 77,616** |
| truncation handling | 2,733 capped (50.6%) → 2,710 re-runs at 8192, 140 still-censored dropped | 1,439 capped (26.6%) → re-runs, 67 still-censored dropped | 250 capped (4.4%) → **no re-runs, dropped** |
| model under test | Qwen3-1.7B via goose CLI | Qwen3-1.7B via goose CLI | Qwen3.6-35B-A3B via builtin harness |
| per-task MAE range (v2) | 192 (creative) – 770 (math) | 118 (creative) – 463 (math) | **81 (tau2) – 8,466 (spreadsheetbench2)** |

## 2. Model results per version

### Old all-thinking goose (mean 1,020, median 675) — v7/v8 were not run on this corpus

| version | best variant | MAE | MAE/mean | MedAE | MedAE/median | logMAE | within 2x | R2_log | Spearman |
|---|---|---|---|---|---|---|---|---|---|
| v1 | RandomForest | 529.1 | 51.9% | 290.2 | 43.0% | – | – | 0.363 | 0.588 |
| v2 | HGB q50 split-thinking | 502.5 | 49.3% | 276.7 | 41.0% | 0.639 | 0.715 | 0.342 | 0.627 |
| v3 | v2 + both probes | 498.6 | 48.9% | 272.2 | 40.3% | 0.635 | 0.719 | 0.350 | 0.636 |
| v4 | v2 + emb mean/32 | 501.8 | 49.2% | 274.2 | 40.6% | 0.643 | 0.715 | 0.342 | 0.629 |
| v5 | SVR-RBF | 518.9 | 50.9% | 297.9 | 44.1% | 0.663 | 0.687 | 0.335 | 0.611 |
| v6 | v6 gated two-part | 493.3 | 48.4% | 279.4 | 41.4% | 0.617 | 0.741 | 0.325 | 0.632 |

MAPE (v1): **192%**.

### Old mixed goose (mean 459, median 189)

| version | best variant | MAE | MAE/mean | MedAE | MedAE/median | logMAE | within 2x | R2_log | Spearman |
|---|---|---|---|---|---|---|---|---|---|
| v1 | RandomForest | 253.6 | 55.3% | 73.2 | 38.7% | – | – | 0.630 | 0.783 |
| v2 | HGB q50 + extra feats | 243.9 | 53.1% | 69.4 | 36.7% | 0.672 | 0.693 | 0.611 | 0.781 |
| v3 | + self-estimate | 243.5 | 53.1% | 68.4 | 36.2% | 0.670 | 0.691 | 0.614 | 0.781 |
| v4 | v2 baseline (embeddings no gain) | 243.9 | 53.1% | 69.4 | 36.7% | 0.672 | 0.693 | 0.611 | 0.781 |
| v5 | SVR-RBF | 263.8 | 57.5% | 84.1 | 44.5% | 0.751 | 0.639 | 0.573 | 0.752 |
| v6 | v6 gated two-part | 240.9 | 52.5% | 68.0 | 36.0% | 0.647 | 0.709 | 0.597 | 0.778 |
| v7 | v7 soft mixture + probe | 239.8 | 52.2% | 70.4 | 37.2% | 0.645 | 0.693 | 0.646 | 0.794 |
| v8 | probe + len | 223.9 | 48.8% | 62.1 | 32.9% | 0.619 | 0.716 | 0.663 | 0.806 |

MAPE (v1): **138%**. v9 (repeated runs, repeat2): median-of-repeats target gain **+15.0 tokens** (CI [4.7, 25.2], significant; subset result, 214.6 → 199.6 per README).

### New agentic bench-eval (mean 2,368, median 1,221)

| version | best variant | MAE | MAE/mean | MedAE | MedAE/median | logMAE | within 2x | R2_log | Spearman |
|---|---|---|---|---|---|---|---|---|---|
| v1 | RandomForest | 1,180.8 | 49.9% | 476.8 | 39.1% | – | – | 0.551 | 0.725 |
| v2 | HGB q50 + extra feats | 1,172.8 | 49.5% | 433.7 | 35.5% | 0.502 | 0.751 | 0.574 | 0.742 |
| v3 | + self-estimate | 1,140.2 | 48.1% | 407.9 | 33.4% | 0.477 | 0.772 | 0.613 | 0.770 |
| v4 | + RF-abs blend | 1,156.5 | 48.8% | 443.1 | 36.3% | 0.499 | 0.752 | 0.580 | 0.742 |
| v5 | SVR-RBF | 1,208.3 | 51.0% | 430.9 | 35.3% | 0.509 | 0.740 | 0.569 | 0.742 |
| v6 | v6 gated two-part | 1,175.0 | 49.6% | 439.6 | 36.0% | 0.503 | 0.748 | 0.574 | 0.741 |
| v7 | outcome gate + probe | 1,135.9 | 48.0% | 393.9 | 32.3% | 0.457 | 0.784 | 0.638 | 0.784 |
| v8 | probe + diff + len | 1,100.9 | 46.5% | 365.1 | 29.9% | 0.437 | 0.802 | 0.672 | 0.808 |

MAPE (v1): **59%**. v9: **not applicable** (one rollout per task).

## 3. Findings

1. **Absolute error scales with corpus scale, not corpus difficulty.** For the
   thinking-matched comparison (old all-thinking → new agentic), the MAE ratio
   is 2.23–2.38x for v1–v6 while the corpus mean ratio is 2.32x. MAE/mean stays
   at ~48–52% in both corpora. The absolute gap is essentially a units/scale
   effect.

2. **Relative accuracy is comparable or better on the new corpus.** Best
   relative metrics: new v8 logMAE 0.437, within-2x 80.2%, MedAE/median 29.9%,
   MAPE 59%; old all-thinking best logMAE 0.617, within-2x 74.1%,
   MedAE/median 40.3%, MAPE 192%; old mixed best logMAE 0.619, within-2x 71.6%,
   MedAE/median 32.9%, MAPE 138%. So the agentic corpus is *relatively* easier
   to predict even though it is absolutely harder.

3. **Rank predictability**: new 0.808 ≈ old mixed 0.806 >> old all-thinking
   0.636. The agentic corpus behaves like the old mixed corpus (strong
   categorical/design priors), not like the all-thinking one.

4. **The method ranking transfers**: v8 (probe + difficulty + length) > v7
   (probe) > v3 (self-estimate) > v2 > v1; neural nets / SVR are worse; gating
   is neutral; embeddings are negligible. The same feature families win in both
   corpora — the repo's methodology generalizes to real agent traces.

5. **Relative gains**: v2 → best is -6.1% on the new corpus (1,172.8 → 1,100.9),
   -8.1% on old mixed (243.9 → 223.9), and -1.8% on old all-thinking
   (502.5 → 493.3, v6 only). Feature gains are largest where design variance
   exists (mixed/agentic) and smallest in the all-thinking corpus.

6. **Heterogeneity**: the new corpus's per-benchmark MAE spans two orders of
   magnitude (81 → 8,466 tokens), versus 192–770 (all-thinking) and 118–463
   (mixed) for the synthetic corpora. The aggregate new MAE is dominated by a
   few long-tail benchmarks; per-benchmark reporting is required for any
   practical claim.

7. **v9 remains open**: the old mixed repeat2 experiment showed a significant
   ~15-token gain from median-of-repeats targets; the new corpus has one rollout
   per task, so the label-noise / repeated-target question cannot be tested.

## 4. Why this is not a like-for-like comparison

- Different model under test (Qwen3-1.7B goose vs Qwen3.6-35B-A3B builtin
  harness); the new traces are multi-turn agent loops (~10.6 requests/run) vs
  ~1.7 for goose.
- Old probes were replayed against the model under test; the new
  difficulty/self-estimate probes came from a proxy model (Qwen3.8-27B), and
  the new probe features are derived from the stored first turn rather than
  replayed.
- Old corpora were de-censored with 8192-cap re-runs; the new corpus drops
  capped runs instead (4.4%), which biases toward shorter traces.
- Old prompts are synthetic templates; new tasks are real benchmark
  instructions — different text distributions and length priors.
- MAPE is unstable for small targets (the old corpora contain many very short
  outputs), so it exaggerates the old error.

## 5. Conclusion

The repo's pipeline transfers to real agentic traces with **similar or better
relative accuracy** (logMAE 0.437 vs 0.62–0.67; within-2x 80.2% vs 71.6–74.1%;
rank 0.808 vs 0.806/0.636), while absolute MAE is ~2.3x larger purely because
agent runs are ~2.3x longer on average and far heavier-tailed. The same method
ranking holds, with v8's probe + difficulty + length features winning in both
corpora. The open items are the long-tail benchmarks (spreadsheetbench,
scienceagentbench), the proxy-model confound in the new feature probes, and the
untested repeat/noise analysis (v9).
