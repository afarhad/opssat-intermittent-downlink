# Locked HistGB (CV-selected) + tree-ensemble baselines, trained on all 1,594 segments

- Official OPSSAT-AD test, 529 segments; seal `e5684eb1d0d60e45`; evaluated once.
- Disclosure: this test split has been evaluated before (V4 baselines, the locked ensemble). Everything here was fixed before this evaluation (phase-1 lock rule / original recipe); nothing is selected on test.

- LOCKED = `HGB_F101_lr0.07_it300_L15_m5_bal`, θ = 0.45 (pooled CV OOF).

| Model | Rule | F1 | SD | min–max | Precision | Recall | MCC | PR-AUC | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| LOCKED | cv_or_dev_theta | **0.9689** | — | 0.969–0.969 | 0.9732 | 0.9646 | 0.9605 | 0.9924 | 3.0 | 4.0 |
| LOCKED | fixed_0.5 | **0.9643** | — | 0.964–0.964 | 0.9730 | 0.9558 | 0.9548 | 0.9924 | 3.0 | 5.0 |
| XGBOOST_F110 | cv_or_dev_theta | **0.9624** | 0.0025 | 0.960–0.964 | 0.9729 | 0.9522 | 0.9525 | 0.9921 | 3.0 | 5.4 |
| XGBOOST_F110 | fixed_0.5 | **0.9605** | 0.0026 | 0.959–0.963 | 0.9981 | 0.9257 | 0.9514 | 0.9921 | 0.2 | 8.4 |
| HistGB_110 | fixed_0.5 | **0.9585** | 0.0000 | 0.959–0.959 | 1.0000 | 0.9204 | 0.9491 | 0.9902 | 0.0 | 9.0 |
| OPS_110 | fixed_0.5 | **0.9579** | 0.0068 | 0.951–0.969 | 0.9693 | 0.9469 | 0.9468 | 0.9919 | 3.4 | 6.0 |
| LIGHTGBM_F110 | cv_or_dev_theta | **0.9568** | 0.0024 | 0.954–0.959 | 0.9962 | 0.9204 | 0.9468 | 0.9907 | 0.4 | 9.0 |
| OPS_raw | fixed_0.5 | **0.9565** | 0.0093 | 0.948–0.969 | 0.9611 | 0.9522 | 0.9449 | 0.9819 | 4.4 | 5.4 |
| CATBOOST_F110 | fixed_0.5 | **0.9559** | 0.0052 | 0.950–0.963 | 0.9943 | 0.9204 | 0.9456 | 0.9894 | 0.6 | 9.0 |
| CATBOOST_F110 | cv_or_dev_theta | **0.9555** | 0.0031 | 0.951–0.960 | 0.9607 | 0.9504 | 0.9435 | 0.9894 | 4.4 | 5.6 |
| LIGHTGBM_F110 | fixed_0.5 | **0.9550** | 0.0020 | 0.954–0.959 | 0.9924 | 0.9204 | 0.9444 | 0.9907 | 0.8 | 9.0 |
| EXTRATREES_F110 | cv_or_dev_theta | **0.9522** | 0.0042 | 0.949–0.959 | 0.9905 | 0.9168 | 0.9410 | 0.9901 | 1.0 | 9.4 |
| EXTRATREES_F110 | fixed_0.5 | **0.9439** | 0.0000 | 0.944–0.944 | 1.0000 | 0.8938 | 0.9321 | 0.9901 | 0.0 | 12.0 |
| FCNN_18 | fixed_0.5 | **0.9397** | 0.0038 | 0.936–0.944 | 0.9161 | 0.9646 | 0.9233 | 0.9845 | 10.0 | 4.0 |

## Paired bootstrap contrasts vs frozen re-implemented baselines (θ = 0.5 for the baselines)

| A − B | Metric | A rule | Δ | 95% CI | Verdict | Primary |
|---|---|---|---|---|---|---|
| LOCKED − OPS_raw | f1 | cv_or_dev_theta | +0.0124 | [-0.0049, +0.0296] | No clear difference | yes |
| LOCKED − OPS_raw | f1 | fixed_0.5 | +0.0078 | [-0.0135, +0.0268] | No clear difference |  |
| LOCKED − OPS_raw | pr_auc | threshold-free | +0.0105 | [+0.0029, +0.0208] | A better |  |
| LOCKED − FCNN_18 | f1 | cv_or_dev_theta | +0.0292 | [+0.0018, +0.0562] | A better |  |
| LOCKED − FCNN_18 | f1 | fixed_0.5 | +0.0246 | [-0.0052, +0.0532] | No clear difference |  |
| LOCKED − FCNN_18 | pr_auc | threshold-free | +0.0079 | [-0.0052, +0.0220] | No clear difference |  |
| LOCKED − OPS_110 | f1 | cv_or_dev_theta | +0.0110 | [-0.0025, +0.0244] | No clear difference |  |
| LOCKED − OPS_110 | f1 | fixed_0.5 | +0.0064 | [-0.0048, +0.0182] | No clear difference |  |
| LOCKED − OPS_110 | pr_auc | threshold-free | +0.0005 | [-0.0056, +0.0052] | No clear difference |  |
| LOCKED − HistGB_110 | f1 | cv_or_dev_theta | +0.0104 | [-0.0129, +0.0370] | No clear difference |  |
| LOCKED − HistGB_110 | f1 | fixed_0.5 | +0.0058 | [-0.0170, +0.0303] | No clear difference |  |
| LOCKED − HistGB_110 | pr_auc | threshold-free | +0.0022 | [+0.0001, +0.0052] | A better |  |
| XGBOOST_F110 − OPS_raw | f1 | cv_or_dev_theta | +0.0059 | [-0.0170, +0.0277] | No clear difference |  |
| XGBOOST_F110 − OPS_raw | f1 | fixed_0.5 | +0.0040 | [-0.0215, +0.0275] | No clear difference |  |
| XGBOOST_F110 − OPS_raw | pr_auc | threshold-free | +0.0101 | [+0.0022, +0.0213] | A better |  |
| XGBOOST_F110 − FCNN_18 | f1 | cv_or_dev_theta | +0.0227 | [-0.0068, +0.0511] | No clear difference |  |
| XGBOOST_F110 − FCNN_18 | f1 | fixed_0.5 | +0.0208 | [-0.0134, +0.0517] | No clear difference |  |
| XGBOOST_F110 − FCNN_18 | pr_auc | threshold-free | +0.0076 | [-0.0047, +0.0213] | No clear difference |  |
| XGBOOST_F110 − OPS_110 | f1 | cv_or_dev_theta | +0.0045 | [-0.0168, +0.0266] | No clear difference |  |
| XGBOOST_F110 − OPS_110 | f1 | fixed_0.5 | +0.0026 | [-0.0194, +0.0234] | No clear difference |  |
| XGBOOST_F110 − OPS_110 | pr_auc | threshold-free | +0.0002 | [-0.0049, +0.0049] | No clear difference |  |
| XGBOOST_F110 − HistGB_110 | f1 | cv_or_dev_theta | +0.0039 | [-0.0186, +0.0273] | No clear difference |  |
| XGBOOST_F110 − HistGB_110 | f1 | fixed_0.5 | +0.0020 | [-0.0018, +0.0075] | No clear difference |  |
| XGBOOST_F110 − HistGB_110 | pr_auc | threshold-free | +0.0019 | [-0.0006, +0.0050] | No clear difference |  |
| LIGHTGBM_F110 − OPS_raw | f1 | cv_or_dev_theta | +0.0003 | [-0.0276, +0.0250] | No clear difference |  |
| LIGHTGBM_F110 − OPS_raw | f1 | fixed_0.5 | -0.0015 | [-0.0302, +0.0239] | No clear difference |  |
| LIGHTGBM_F110 − OPS_raw | pr_auc | threshold-free | +0.0087 | [+0.0019, +0.0185] | A better |  |
| LIGHTGBM_F110 − FCNN_18 | f1 | cv_or_dev_theta | +0.0171 | [-0.0183, +0.0489] | No clear difference |  |
| LIGHTGBM_F110 − FCNN_18 | f1 | fixed_0.5 | +0.0153 | [-0.0203, +0.0478] | No clear difference |  |
| LIGHTGBM_F110 − FCNN_18 | pr_auc | threshold-free | +0.0062 | [-0.0070, +0.0201] | No clear difference |  |
| LIGHTGBM_F110 − OPS_110 | f1 | cv_or_dev_theta | -0.0011 | [-0.0249, +0.0201] | No clear difference |  |
| LIGHTGBM_F110 − OPS_110 | f1 | fixed_0.5 | -0.0029 | [-0.0266, +0.0192] | No clear difference |  |
| LIGHTGBM_F110 − OPS_110 | pr_auc | threshold-free | -0.0013 | [-0.0083, +0.0040] | No clear difference |  |
| LIGHTGBM_F110 − HistGB_110 | f1 | cv_or_dev_theta | -0.0018 | [-0.0052, +0.0000] | No clear difference |  |
| LIGHTGBM_F110 − HistGB_110 | f1 | fixed_0.5 | -0.0035 | [-0.0105, +0.0000] | No clear difference |  |
| LIGHTGBM_F110 − HistGB_110 | pr_auc | threshold-free | +0.0005 | [-0.0015, +0.0024] | No clear difference |  |
| CATBOOST_F110 − OPS_raw | f1 | cv_or_dev_theta | -0.0010 | [-0.0248, +0.0212] | No clear difference |  |
| CATBOOST_F110 − OPS_raw | f1 | fixed_0.5 | -0.0006 | [-0.0287, +0.0232] | No clear difference |  |
| CATBOOST_F110 − OPS_raw | pr_auc | threshold-free | +0.0074 | [+0.0009, +0.0162] | A better |  |
| CATBOOST_F110 − FCNN_18 | f1 | cv_or_dev_theta | +0.0158 | [-0.0091, +0.0410] | No clear difference |  |
| CATBOOST_F110 − FCNN_18 | f1 | fixed_0.5 | +0.0162 | [-0.0154, +0.0448] | No clear difference |  |
| CATBOOST_F110 − FCNN_18 | pr_auc | threshold-free | +0.0049 | [-0.0094, +0.0190] | No clear difference |  |
| CATBOOST_F110 − OPS_110 | f1 | cv_or_dev_theta | -0.0024 | [-0.0220, +0.0183] | No clear difference |  |
| CATBOOST_F110 − OPS_110 | f1 | fixed_0.5 | -0.0020 | [-0.0241, +0.0185] | No clear difference |  |
| CATBOOST_F110 − OPS_110 | pr_auc | threshold-free | -0.0026 | [-0.0125, +0.0040] | No clear difference |  |
| CATBOOST_F110 − HistGB_110 | f1 | cv_or_dev_theta | -0.0030 | [-0.0281, +0.0233] | No clear difference |  |
| CATBOOST_F110 − HistGB_110 | f1 | fixed_0.5 | -0.0026 | [-0.0158, +0.0088] | No clear difference |  |
| CATBOOST_F110 − HistGB_110 | pr_auc | threshold-free | -0.0009 | [-0.0050, +0.0030] | No clear difference |  |
| EXTRATREES_F110 − OPS_raw | f1 | cv_or_dev_theta | -0.0043 | [-0.0312, +0.0203] | No clear difference |  |
| EXTRATREES_F110 − OPS_raw | f1 | fixed_0.5 | -0.0126 | [-0.0446, +0.0169] | No clear difference |  |
| EXTRATREES_F110 − OPS_raw | pr_auc | threshold-free | +0.0082 | [+0.0010, +0.0177] | A better |  |
| EXTRATREES_F110 − FCNN_18 | f1 | cv_or_dev_theta | +0.0125 | [-0.0170, +0.0394] | No clear difference |  |
| EXTRATREES_F110 − FCNN_18 | f1 | fixed_0.5 | +0.0042 | [-0.0319, +0.0358] | No clear difference |  |
| EXTRATREES_F110 − FCNN_18 | pr_auc | threshold-free | +0.0056 | [-0.0074, +0.0188] | No clear difference |  |
| EXTRATREES_F110 − OPS_110 | f1 | cv_or_dev_theta | -0.0057 | [-0.0227, +0.0094] | No clear difference |  |
| EXTRATREES_F110 − OPS_110 | f1 | fixed_0.5 | -0.0140 | [-0.0400, +0.0094] | No clear difference |  |
| EXTRATREES_F110 − OPS_110 | pr_auc | threshold-free | -0.0018 | [-0.0071, +0.0025] | No clear difference |  |
| EXTRATREES_F110 − HistGB_110 | f1 | cv_or_dev_theta | -0.0063 | [-0.0264, +0.0131] | No clear difference |  |
| EXTRATREES_F110 − HistGB_110 | f1 | fixed_0.5 | -0.0146 | [-0.0391, +0.0049] | No clear difference |  |
| EXTRATREES_F110 − HistGB_110 | pr_auc | threshold-free | -0.0001 | [-0.0040, +0.0037] | No clear difference |  |

## Published references (same split)

- OpsSatNet-base (Sensors 2026): F1 0.960 ± 0.009 (5 runs)
- OpsSatNet-tiny (Sensors 2026): F1 0.952 ± 0.010 (5 runs)
- FCNN (Sci. Data 2025): F1 0.946 (1 run)
