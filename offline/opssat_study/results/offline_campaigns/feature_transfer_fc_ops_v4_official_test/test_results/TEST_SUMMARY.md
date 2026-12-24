# OPS_SAT_FeatureTransfer_V4_OfficialTest - official-test results

- Evaluated on: **OFFICIAL TEST (529 segments)**, n = 529, anomalies = 113.
- Seal: `04d963e015dd9ee0` (35 sealed models; trained on 1594 official training segments; sealed 2026-11-18T14:05:45).
- Evaluation number in this folder: 1 (first evaluation).
- Models, contrasts, metrics and thresholds were pre-declared in PROTOCOL.json before the test was read.
- Primary statistic = mean over 5 seeds; interval = paired, label-stratified bootstrap over test segments (2000 resamples).

## Test results at threshold 0.5 (mean ± SD over seeds)

| Model | Role | F1 | PR-AUC | ROC-AUC | MCC | FP | FN | Seed-ensemble F1 |
|---|---|---|---|---|---|---|---|---|
| FCNN_18 | primary | 0.9397 ± 0.0038 | 0.9845 ± 0.0009 | 0.9939 | 0.9233 | 10.0 | 4.0 | 0.9437 |
| FCNN_110 | primary | 0.9381 ± 0.0053 | 0.9851 ± 0.0032 | 0.9950 | 0.9212 | 8.8 | 5.4 | 0.9345 |
| OPS_raw | primary | 0.9565 ± 0.0093 | 0.9819 ± 0.0040 | 0.9872 | 0.9449 | 4.4 | 5.4 | 0.9643 |
| OPS_110 | primary | 0.9579 ± 0.0068 | 0.9919 ± 0.0026 | 0.9971 | 0.9468 | 3.4 | 6.0 | 0.9686 |
| HistGB_18 | control | 0.9091 ± 0.0000 | 0.9717 ± 0.0000 | 0.9894 | 0.8858 | 7.0 | 13.0 | 0.9091 |
| HistGB_110 | control | 0.9585 ± 0.0000 | 0.9902 ± 0.0000 | 0.9963 | 0.9491 | 0.0 | 9.0 | 0.9585 |
| OPS_110_noBoth | supplementary | 0.9508 ± 0.0069 | 0.9907 ± 0.0022 | 0.9954 | 0.9379 | 4.2 | 6.8 | 0.9596 |

## Test results at the CV-chosen threshold (θ from V4 out-of-fold predictions)

| Model | mean θ | F1 | MCC | FP | FN |
|---|---|---|---|---|---|
| FCNN_18 | 0.74 | 0.9533 | 0.9410 | 3.6 | 6.8 |
| FCNN_110 | 0.81 | 0.9429 | 0.9284 | 3.6 | 9.0 |
| OPS_raw | 0.45 | 0.9541 | 0.9419 | 5.2 | 5.2 |
| OPS_110 | 0.48 | 0.9554 | 0.9436 | 4.0 | 6.0 |
| HistGB_18 | 0.48 | 0.9091 | 0.8858 | 7.0 | 13.0 |
| HistGB_110 | 0.48 | 0.9585 | 0.9491 | 0.0 | 9.0 |
| OPS_110_noBoth | 0.48 | 0.9527 | 0.9400 | 4.2 | 6.4 |

## Pre-declared paired contrasts (primary metric, threshold 0.5)

| A − B | Metric | Δ mean | 95% bootstrap CI | seeds A>B | Verdict |
|---|---|---|---|---|---|
| FCNN_110 − FCNN_18 | f1 | -0.0016 | [-0.0312, +0.0278] | 2/5 | No clear difference |
| OPS_110 − OPS_raw | pr_auc | +0.0100 | [+0.0006, +0.0243] | 5/5 | A better |
| HistGB_110 − HistGB_18 | pr_auc | +0.0185 | [+0.0030, +0.0368] | 5/5 | A better |
| FCNN_110 − HistGB_110 | f1 | -0.0204 | [-0.0542, +0.0146] | 0/5 | No clear difference |
| OPS_110 − FCNN_110 | pr_auc | +0.0068 | [-0.0014, +0.0171] | 4/5 | No clear difference |
| OPS_110_noBoth − OPS_110 | pr_auc | -0.0012 | [-0.0053, +0.0028] | 2/5 | No clear difference |

## Cross-validation (V4) vs official test, threshold 0.5

| Model | CV F1 | Test F1 | Δ | CV PR-AUC | Test PR-AUC | Δ |
|---|---|---|---|---|---|---|
| FCNN_18 | 0.8643 | 0.9397 | +0.0754 | 0.9504 | 0.9845 | +0.0341 |
| FCNN_110 | 0.9156 | 0.9381 | +0.0225 | 0.9702 | 0.9851 | +0.0150 |
| OPS_raw | 0.9250 | 0.9565 | +0.0315 | 0.9638 | 0.9819 | +0.0182 |
| OPS_110 | 0.9411 | 0.9579 | +0.0168 | 0.9776 | 0.9919 | +0.0144 |
| HistGB_18 | 0.8974 | 0.9091 | +0.0117 | 0.9558 | 0.9717 | +0.0159 |
| HistGB_110 | 0.9258 | 0.9585 | +0.0327 | 0.9723 | 0.9902 | +0.0179 |
| OPS_110_noBoth | 0.9390 | 0.9508 | +0.0117 | 0.9785 | 0.9907 | +0.0122 |

Notes: the bootstrap interval reflects test-set sampling only (seeds are averaged), and the test set is a single partition defined by the benchmark. The full table of contrasts for all metrics and both threshold rules is in test_paired_contrasts.csv.
