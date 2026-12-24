# OPS_SAT_FeatureTransfer_V4_Ensemble — experiment summary

- Proposed model: **ENS_F110_D3_H450** (original MLP 512-256-96 + HistGB 450, mean of probabilities).
- Folds/seeds: 5 outer folds × 5 seeds; V4 fold check: identical to V4 fold_assignments.csv.
- Consistency with V4 HistGB_110: PASS (max |Δ| = 1.1102230246251565e-16).
- Official test set: not used. Results are training-partition CV estimates (segment-stratified, SECONDARY protocol, no temporal claim).

## Proposed vs baselines (mean over folds × seeds)

| Model | F1 @0.5 | F1 @ nested θ | PR-AUC | MCC @0.5 | FP | FN |
|---|---|---|---|---|---|---|
| ENS_F110_D3_H450 | 0.9329 | 0.9271 | 0.9760 | 0.9167 | 3.1 | 5.4 |
| ENS_SELECTED | — | 0.9260 | 0.9748 | 0.9078 | 5.2 | 4.5 |
| MLP_F110_D3 | 0.9160 | 0.9111 | 0.9661 | 0.8953 | 5.1 | 5.6 |
| HGB_F110_H450 | 0.9258 | 0.9221 | 0.9723 | 0.9091 | 2.6 | 6.6 |
| V4 FCNN_18 | 0.8643 | 0.8775 | 0.9504 | 0.8300 | 11.1 | 6.9 |
| V4 FCNN_110 | 0.9156 | 0.9154 | 0.9702 | 0.8945 | 5.8 | 5.1 |
| V4 OPS_raw | 0.9250 | 0.9251 | 0.9638 | 0.9074 | 3.6 | 5.8 |
| V4 OPS_110 | 0.9411 | 0.9355 | 0.9776 | 0.9274 | 2.6 | 4.8 |
| V4 OPS_110_noBoth | 0.9390 | 0.9364 | 0.9785 | 0.9248 | 2.5 | 5.1 |
| V4 HistGB_110 | 0.9258 | 0.9221 | 0.9723 | 0.9091 | 2.6 | 6.6 |

## Paired contrasts: proposed vs baselines (fold = paired unit, descriptive 95% t-interval)

| A − B | Rule | Metric | Δ | 95% interval | Folds A better | Verdict |
|---|---|---|---|---|---|---|
| ENS_F110_D3_H450 − FCNN_110 | fixed_0.5 | f1 | +0.0173 | [+0.0100, +0.0246] | 5/5 | A better |
| ENS_F110_D3_H450 − FCNN_110 | fixed_0.5 | pr_auc | +0.0059 | [-0.0015, +0.0132] | 4/5 | No clear difference |
| ENS_F110_D3_H450 − FCNN_110 | nested_theta | f1 | +0.0117 | [-0.0015, +0.0250] | 4/5 | No clear difference |
| ENS_F110_D3_H450 − FCNN_110 | nested_theta | pr_auc | +0.0059 | [-0.0015, +0.0132] | 4/5 | No clear difference |
| ENS_F110_D3_H450 − FCNN_18 | fixed_0.5 | f1 | +0.0686 | [+0.0466, +0.0906] | 5/5 | A better |
| ENS_F110_D3_H450 − FCNN_18 | fixed_0.5 | pr_auc | +0.0257 | [+0.0125, +0.0388] | 5/5 | A better |
| ENS_F110_D3_H450 − FCNN_18 | nested_theta | f1 | +0.0496 | [+0.0293, +0.0698] | 5/5 | A better |
| ENS_F110_D3_H450 − FCNN_18 | nested_theta | pr_auc | +0.0257 | [+0.0125, +0.0388] | 5/5 | A better |
| ENS_F110_D3_H450 − OPS_110 | fixed_0.5 | f1 | -0.0082 | [-0.0155, -0.0008] | 1/5 | A worse |
| ENS_F110_D3_H450 − OPS_110 | fixed_0.5 | pr_auc | -0.0015 | [-0.0069, +0.0038] | 2/5 | No clear difference |
| ENS_F110_D3_H450 − OPS_110 | nested_theta | f1 | -0.0084 | [-0.0280, +0.0112] | 1/5 | No clear difference |
| ENS_F110_D3_H450 − OPS_110 | nested_theta | pr_auc | -0.0015 | [-0.0069, +0.0038] | 2/5 | No clear difference |
| ENS_F110_D3_H450 − OPS_raw | fixed_0.5 | f1 | +0.0079 | [-0.0128, +0.0287] | 4/5 | No clear difference |
| ENS_F110_D3_H450 − OPS_raw | fixed_0.5 | pr_auc | +0.0123 | [-0.0015, +0.0260] | 5/5 | No clear difference |
| ENS_F110_D3_H450 − OPS_raw | nested_theta | f1 | +0.0020 | [-0.0200, +0.0240] | 2/5 | No clear difference |
| ENS_F110_D3_H450 − OPS_raw | nested_theta | pr_auc | +0.0123 | [-0.0015, +0.0260] | 5/5 | No clear difference |
| ENS_F110_D3_H450 − OPS_110_noBoth | fixed_0.5 | f1 | -0.0061 | [-0.0152, +0.0029] | 1/5 | No clear difference |
| ENS_F110_D3_H450 − OPS_110_noBoth | fixed_0.5 | pr_auc | -0.0025 | [-0.0075, +0.0025] | 2/5 | No clear difference |
| ENS_F110_D3_H450 − OPS_110_noBoth | nested_theta | f1 | -0.0093 | [-0.0260, +0.0074] | 1/5 | No clear difference |
| ENS_F110_D3_H450 − OPS_110_noBoth | nested_theta | pr_auc | -0.0025 | [-0.0075, +0.0025] | 2/5 | No clear difference |
| ENS_F110_D3_H450 − HistGB_110 | fixed_0.5 | f1 | +0.0071 | [-0.0249, +0.0392] | 4/5 | No clear difference |
| ENS_F110_D3_H450 − HistGB_110 | fixed_0.5 | pr_auc | +0.0037 | [-0.0014, +0.0088] | 4/5 | No clear difference |
| ENS_F110_D3_H450 − HistGB_110 | nested_theta | f1 | +0.0050 | [-0.0300, +0.0399] | 4/5 | No clear difference |
| ENS_F110_D3_H450 − HistGB_110 | nested_theta | pr_auc | +0.0037 | [-0.0014, +0.0088] | 4/5 | No clear difference |

## Ablations (ensemble, nested θ)

| Contrast | Metric | Δ | 95% interval | Verdict |
|---|---|---|---|---|
| ENS_F110_D3_H450 (nested_theta) − ENS_F18_D3_H450 (nested_theta) | f1 | +0.0275 | [+0.0179, +0.0371] | A better |
| ENS_F110_D3_H450 (nested_theta) − ENS_F18_D3_H450 (nested_theta) | pr_auc | +0.0154 | [+0.0031, +0.0277] | A better |
| MLP_F110_D3 (nested_theta) − MLP_F18_D3 (nested_theta) | f1 | +0.0213 | [+0.0050, +0.0376] | A better |
| MLP_F110_D3 (nested_theta) − MLP_F18_D3 (nested_theta) | pr_auc | +0.0147 | [+0.0020, +0.0273] | A better |
| HGB_F110_H450 (nested_theta) − HGB_F18_H450 (nested_theta) | f1 | +0.0292 | [+0.0044, +0.0540] | A better |
| HGB_F110_H450 (nested_theta) − HGB_F18_H450 (nested_theta) | pr_auc | +0.0165 | [-0.0017, +0.0348] | No clear difference |
| ENS_F110_D3_H450 (nested_theta) − ENS_F27_D3_H450 (nested_theta) | f1 | +0.0179 | [+0.0113, +0.0245] | A better |
| ENS_F110_D3_H450 (nested_theta) − ENS_F27_D3_H450 (nested_theta) | pr_auc | +0.0141 | [+0.0028, +0.0254] | A better |
| MLP_F110_D3 (nested_theta) − MLP_F27_D3 (nested_theta) | f1 | +0.0094 | [-0.0042, +0.0229] | No clear difference |
| MLP_F110_D3 (nested_theta) − MLP_F27_D3 (nested_theta) | pr_auc | +0.0124 | [-0.0006, +0.0254] | No clear difference |
| HGB_F110_H450 (nested_theta) − HGB_F27_H450 (nested_theta) | f1 | +0.0340 | [+0.0026, +0.0655] | A better |
| HGB_F110_H450 (nested_theta) − HGB_F27_H450 (nested_theta) | pr_auc | +0.0158 | [-0.0036, +0.0352] | No clear difference |
| ENS_F110_D3_H450 (nested_theta) − ENS_F101_D3_H450 (nested_theta) | f1 | +0.0041 | [-0.0127, +0.0209] | No clear difference |
| ENS_F110_D3_H450 (nested_theta) − ENS_F101_D3_H450 (nested_theta) | pr_auc | -0.0006 | [-0.0039, +0.0027] | No clear difference |
| MLP_F110_D3 (nested_theta) − MLP_F101_D3 (nested_theta) | f1 | -0.0041 | [-0.0328, +0.0245] | No clear difference |
| MLP_F110_D3 (nested_theta) − MLP_F101_D3 (nested_theta) | pr_auc | -0.0020 | [-0.0061, +0.0021] | No clear difference |
| HGB_F110_H450 (nested_theta) − HGB_F101_H450 (nested_theta) | f1 | -0.0107 | [-0.0304, +0.0090] | No clear difference |
| HGB_F110_H450 (nested_theta) − HGB_F101_H450 (nested_theta) | pr_auc | -0.0006 | [-0.0011, -0.0001] | A worse |
| ENS_F110_D1_H450 (nested_theta) − ENS_F110_D3_H450 (nested_theta) | f1 | -0.0011 | [-0.0215, +0.0193] | No clear difference |
| ENS_F110_D1_H450 (nested_theta) − ENS_F110_D3_H450 (nested_theta) | pr_auc | -0.0020 | [-0.0109, +0.0068] | No clear difference |
| MLP_F110_D1 (nested_theta) − MLP_F110_D3 (nested_theta) | f1 | -0.0066 | [-0.0445, +0.0312] | No clear difference |
| MLP_F110_D1 (nested_theta) − MLP_F110_D3 (nested_theta) | pr_auc | -0.0087 | [-0.0213, +0.0039] | No clear difference |
| ENS_F110_D2_H450 (nested_theta) − ENS_F110_D3_H450 (nested_theta) | f1 | +0.0069 | [-0.0002, +0.0140] | No clear difference |
| ENS_F110_D2_H450 (nested_theta) − ENS_F110_D3_H450 (nested_theta) | pr_auc | +0.0012 | [-0.0013, +0.0037] | No clear difference |
| MLP_F110_D2 (nested_theta) − MLP_F110_D3 (nested_theta) | f1 | -0.0017 | [-0.0097, +0.0064] | No clear difference |
| MLP_F110_D2 (nested_theta) − MLP_F110_D3 (nested_theta) | pr_auc | +0.0031 | [+0.0015, +0.0046] | A better |
| ENS_F110_D4_H450 (nested_theta) − ENS_F110_D3_H450 (nested_theta) | f1 | -0.0056 | [-0.0166, +0.0054] | No clear difference |
| ENS_F110_D4_H450 (nested_theta) − ENS_F110_D3_H450 (nested_theta) | pr_auc | +0.0001 | [-0.0011, +0.0013] | No clear difference |
| MLP_F110_D4 (nested_theta) − MLP_F110_D3 (nested_theta) | f1 | -0.0003 | [-0.0093, +0.0087] | No clear difference |
| MLP_F110_D4 (nested_theta) − MLP_F110_D3 (nested_theta) | pr_auc | -0.0030 | [-0.0089, +0.0029] | No clear difference |
| ENS_F110_D3_H100 (nested_theta) − ENS_F110_D3_H450 (nested_theta) | f1 | -0.0022 | [-0.0157, +0.0114] | No clear difference |
| ENS_F110_D3_H100 (nested_theta) − ENS_F110_D3_H450 (nested_theta) | pr_auc | -0.0026 | [-0.0049, -0.0002] | A worse |
| HGB_F110_H100 (nested_theta) − HGB_F110_H450 (nested_theta) | f1 | -0.0167 | [-0.0346, +0.0012] | No clear difference |
| HGB_F110_H100 (nested_theta) − HGB_F110_H450 (nested_theta) | pr_auc | -0.0063 | [-0.0135, +0.0009] | No clear difference |
| ENS_F110_D3_H250 (nested_theta) − ENS_F110_D3_H450 (nested_theta) | f1 | +0.0003 | [-0.0094, +0.0100] | No clear difference |
| ENS_F110_D3_H250 (nested_theta) − ENS_F110_D3_H450 (nested_theta) | pr_auc | -0.0007 | [-0.0020, +0.0006] | No clear difference |
| HGB_F110_H250 (nested_theta) − HGB_F110_H450 (nested_theta) | f1 | -0.0183 | [-0.0539, +0.0173] | No clear difference |
| HGB_F110_H250 (nested_theta) − HGB_F110_H450 (nested_theta) | pr_auc | -0.0020 | [-0.0051, +0.0011] | No clear difference |
| ENS_F110_D3_H650 (nested_theta) − ENS_F110_D3_H450 (nested_theta) | f1 | +0.0008 | [-0.0007, +0.0023] | No clear difference |
| ENS_F110_D3_H650 (nested_theta) − ENS_F110_D3_H450 (nested_theta) | pr_auc | +0.0002 | [-0.0002, +0.0006] | No clear difference |
| HGB_F110_H650 (nested_theta) − HGB_F110_H450 (nested_theta) | f1 | +0.0050 | [-0.0185, +0.0284] | No clear difference |
| HGB_F110_H650 (nested_theta) − HGB_F110_H450 (nested_theta) | pr_auc | +0.0010 | [-0.0000, +0.0020] | No clear difference |
| ENS_F110_D3_H450 (nested_theta) − ENS_F110_D3_H450 (fixed_0.5) | f1 | -0.0058 | [-0.0121, +0.0005] | No clear difference |
| ENS_F110_D3_H450 (original_theta) − ENS_F110_D3_H450 (fixed_0.5) | f1 | -0.0037 | [-0.0080, +0.0005] | No clear difference |
| ENS_F110_D3_H450 (nested_alpha_theta) − ENS_F110_D3_H450 (nested_theta) | f1 | +0.0039 | [-0.0052, +0.0129] | No clear difference |
| ENS_SELECTED (nested_theta) − ENS_F110_D3_H450 (nested_theta) | f1 | -0.0011 | [-0.0129, +0.0106] | No clear difference |
| ENS_SELECTED (nested_theta) − ENS_F110_D3_H450 (nested_theta) | pr_auc | -0.0012 | [-0.0037, +0.0013] | No clear difference |

## Nested architecture selection (ENS_SELECTED)

- ENS_F110_D4_H450: chosen in 5 of 25 fold×seed runs
- ENS_F110_D2_H650: chosen in 4 of 25 fold×seed runs
- ENS_F110_D3_H650: chosen in 3 of 25 fold×seed runs
- ENS_F110_D3_H250: chosen in 2 of 25 fold×seed runs
- ENS_F110_D4_H250: chosen in 2 of 25 fold×seed runs

Interpretation guardrails: 5 folds give limited power; intervals are descriptive. The proposed configuration was fixed before this run; the 64-ensemble grid is an ablation, and picking its best cell after the fact would be optimistic — use ENS_SELECTED (nested) for a tuned-ensemble estimate.
