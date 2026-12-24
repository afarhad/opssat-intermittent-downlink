# HistGB study, phase 1 (V4 nested CV, training partition only)

- Configurations: 149; seeds [42, 1, 7, 123, 2024]; official test not used.
- Default grid configuration vs V4 HistGB_110: {'status': 'PASS', 'max_abs_diff_f1': 1.1102230246251565e-16}.
- **Locked for phase 2:** `HGB_F101_lr0.07_it300_L15_m5_bal` (mean CV F1 at nested θ 0.9358; default 0.9221); final θ = 0.45 from pooled OOF.

## Top 15 models by CV F1 at nested θ (mean over folds)

| Model | F1 nested θ | SD | F1 θ 0.5 | PR-AUC | MCC |
|---|---|---|---|---|---|
| HGB_F101_lr0.07_it300_L15_m5_bal | **0.9358** | 0.0160 | 0.9351 | 0.9743 | 0.9209 |
| OPS_110 | **0.9355** | 0.0201 | 0.9411 | 0.9776 | 0.9213 |
| EXTRATREES_F110 | **0.9348** | 0.0092 | 0.9392 | 0.9799 | 0.9191 |
| HGB_F110_lr0.07_it300_L15_m5_bal | **0.9346** | 0.0170 | 0.9369 | 0.9740 | 0.9191 |
| HGB_F101_lr0.035_it650_L15_m5_bal | **0.9344** | 0.0138 | 0.9369 | 0.9748 | 0.9186 |
| HGB_F110_lr0.035_it650_L15_m5_bal | **0.9342** | 0.0207 | 0.9369 | 0.9747 | 0.9185 |
| HGB_F110_lr0.035_it650_L31_m5_none | **0.9340** | 0.0263 | 0.9322 | 0.9733 | 0.9180 |
| HGB_F110_lr0.035_it450_L31_m5_none | **0.9336** | 0.0277 | 0.9241 | 0.9727 | 0.9174 |
| HGB_F101_lr0.02_it1000_L15_m5_bal | **0.9335** | 0.0152 | 0.9354 | 0.9740 | 0.9177 |
| HGB_F101_lr0.035_it450_L15_m14_none | **0.9328** | 0.0235 | 0.9258 | 0.9730 | 0.9163 |
| HGB_F101_lr0.07_it300_L31_m5_none | **0.9325** | 0.0204 | 0.9269 | 0.9733 | 0.9163 |
| HGB_F101_lr0.035_it450_L31_m5_none | **0.9324** | 0.0238 | 0.9241 | 0.9723 | 0.9160 |
| HGB_F101_lr0.035_it650_L15_m5_none | **0.9322** | 0.0207 | 0.9322 | 0.9740 | 0.9156 |
| HGB_F101_lr0.035_it650_L15_m14_none | **0.9316** | 0.0202 | 0.9287 | 0.9738 | 0.9156 |
| HGB_F101_lr0.035_it650_L31_m5_bal | **0.9314** | 0.0269 | 0.9367 | 0.9730 | 0.9146 |

## Paired contrasts (fold = paired unit, 95% t-interval)

| A − B | Rule | Metric | Δ | 95% CI | Folds A better | Verdict |
|---|---|---|---|---|---|---|
| HGB_F101_lr0.07_it300_L15_m5_bal − OPS_raw | fixed_0.5 | f1 | +0.0101 | [-0.0275, +0.0477] | 3/5 | No clear difference |
| HGB_F101_lr0.07_it300_L15_m5_bal − OPS_raw | nested_theta | f1 | +0.0108 | [-0.0214, +0.0429] | 3/5 | No clear difference |
| HGB_F101_lr0.07_it300_L15_m5_bal − OPS_110 | fixed_0.5 | f1 | -0.0060 | [-0.0291, +0.0172] | 1/5 | No clear difference |
| HGB_F101_lr0.07_it300_L15_m5_bal − OPS_110 | nested_theta | f1 | +0.0003 | [-0.0257, +0.0263] | 2/5 | No clear difference |
| HGB_F101_lr0.07_it300_L15_m5_bal − FCNN_18 | fixed_0.5 | f1 | +0.0708 | [+0.0480, +0.0936] | 5/5 | A better |
| HGB_F101_lr0.07_it300_L15_m5_bal − FCNN_18 | nested_theta | f1 | +0.0583 | [+0.0401, +0.0765] | 5/5 | A better |
| HGB_F101_lr0.07_it300_L15_m5_bal − FCNN_110 | fixed_0.5 | f1 | +0.0195 | [-0.0008, +0.0399] | 5/5 | No clear difference |
| HGB_F101_lr0.07_it300_L15_m5_bal − FCNN_110 | nested_theta | f1 | +0.0205 | [+0.0065, +0.0345] | 5/5 | A better |
| HGB_F101_lr0.07_it300_L15_m5_bal − MLP_F110_D3 (user's MLP) | fixed_0.5 | f1 | +0.0191 | [-0.0062, +0.0444] | 5/5 | No clear difference |
| HGB_F101_lr0.07_it300_L15_m5_bal − MLP_F110_D3 (user's MLP) | nested_theta | f1 | +0.0248 | [-0.0087, +0.0582] | 5/5 | No clear difference |
| HGB_F101_lr0.07_it300_L15_m5_bal − ENS_F110_D3_H450 | fixed_0.5 | f1 | +0.0022 | [-0.0240, +0.0284] | 2/5 | No clear difference |
| HGB_F101_lr0.07_it300_L15_m5_bal − ENS_F110_D3_H450 | nested_theta | f1 | +0.0087 | [-0.0171, +0.0346] | 2/5 | No clear difference |
| HGB_SELECTED − OPS_raw | nested_theta | f1 | -0.0003 | [-0.0551, +0.0544] | 3/5 | No clear difference |
| HGB_SELECTED − OPS_110 | nested_theta | f1 | -0.0107 | [-0.0568, +0.0353] | 2/5 | No clear difference |
| HGB_SELECTED − FCNN_18 | nested_theta | f1 | +0.0472 | [+0.0177, +0.0767] | 5/5 | A better |
| HGB_SELECTED − FCNN_110 | nested_theta | f1 | +0.0094 | [-0.0255, +0.0444] | 3/5 | No clear difference |
| HGB_SELECTED − MLP_F110_D3 (user's MLP) | nested_theta | f1 | +0.0137 | [-0.0351, +0.0625] | 3/5 | No clear difference |
| HGB_SELECTED − ENS_F110_D3_H450 | nested_theta | f1 | -0.0023 | [-0.0452, +0.0406] | 3/5 | No clear difference |
| HGB_F110_lr0.035_it450_L15_m14_none − OPS_raw | fixed_0.5 | f1 | +0.0008 | [-0.0378, +0.0394] | 3/5 | No clear difference |
| HGB_F110_lr0.035_it450_L15_m14_none − OPS_raw | nested_theta | f1 | -0.0029 | [-0.0359, +0.0300] | 1/5 | No clear difference |
| HGB_F110_lr0.035_it450_L15_m14_none − OPS_110 | fixed_0.5 | f1 | -0.0153 | [-0.0424, +0.0118] | 1/5 | No clear difference |
| HGB_F110_lr0.035_it450_L15_m14_none − OPS_110 | nested_theta | f1 | -0.0134 | [-0.0460, +0.0193] | 1/5 | No clear difference |
| HGB_F110_lr0.035_it450_L15_m14_none − FCNN_18 | fixed_0.5 | f1 | +0.0615 | [+0.0372, +0.0857] | 5/5 | A better |
| HGB_F110_lr0.035_it450_L15_m14_none − FCNN_18 | nested_theta | f1 | +0.0446 | [+0.0124, +0.0768] | 5/5 | A better |
| HGB_F110_lr0.035_it450_L15_m14_none − FCNN_110 | fixed_0.5 | f1 | +0.0102 | [-0.0161, +0.0366] | 3/5 | No clear difference |
| HGB_F110_lr0.035_it450_L15_m14_none − FCNN_110 | nested_theta | f1 | +0.0068 | [-0.0161, +0.0296] | 3/5 | No clear difference |
| HGB_F110_lr0.035_it450_L15_m14_none − MLP_F110_D3 (user's MLP) | fixed_0.5 | f1 | +0.0098 | [-0.0211, +0.0406] | 3/5 | No clear difference |
| HGB_F110_lr0.035_it450_L15_m14_none − MLP_F110_D3 (user's MLP) | nested_theta | f1 | +0.0111 | [-0.0250, +0.0471] | 3/5 | No clear difference |
| HGB_F110_lr0.035_it450_L15_m14_none − ENS_F110_D3_H450 | fixed_0.5 | f1 | -0.0071 | [-0.0392, +0.0249] | 1/5 | No clear difference |
| HGB_F110_lr0.035_it450_L15_m14_none − ENS_F110_D3_H450 | nested_theta | f1 | -0.0050 | [-0.0399, +0.0300] | 1/5 | No clear difference |
| HGB_BAG_F110 − OPS_raw | fixed_0.5 | f1 | +0.0036 | [-0.0386, +0.0457] | 2/5 | No clear difference |
| HGB_BAG_F110 − OPS_raw | nested_theta | f1 | +0.0026 | [-0.0413, +0.0465] | 3/5 | No clear difference |
| HGB_BAG_F110 − OPS_110 | fixed_0.5 | f1 | -0.0125 | [-0.0447, +0.0198] | 1/5 | No clear difference |
| HGB_BAG_F110 − OPS_110 | nested_theta | f1 | -0.0078 | [-0.0458, +0.0302] | 2/5 | No clear difference |
| HGB_BAG_F110 − FCNN_18 | fixed_0.5 | f1 | +0.0643 | [+0.0347, +0.0938] | 5/5 | A better |
| HGB_BAG_F110 − FCNN_18 | nested_theta | f1 | +0.0502 | [+0.0230, +0.0773] | 5/5 | A better |
| HGB_BAG_F110 − FCNN_110 | fixed_0.5 | f1 | +0.0130 | [-0.0199, +0.0459] | 3/5 | No clear difference |
| HGB_BAG_F110 − FCNN_110 | nested_theta | f1 | +0.0124 | [-0.0119, +0.0366] | 4/5 | No clear difference |
| HGB_BAG_F110 − MLP_F110_D3 (user's MLP) | fixed_0.5 | f1 | +0.0126 | [-0.0242, +0.0493] | 3/5 | No clear difference |
| HGB_BAG_F110 − MLP_F110_D3 (user's MLP) | nested_theta | f1 | +0.0166 | [-0.0234, +0.0567] | 4/5 | No clear difference |
| HGB_BAG_F110 − ENS_F110_D3_H450 | fixed_0.5 | f1 | -0.0043 | [-0.0424, +0.0338] | 2/5 | No clear difference |
| HGB_BAG_F110 − ENS_F110_D3_H450 | nested_theta | f1 | +0.0006 | [-0.0322, +0.0335] | 2/5 | No clear difference |
| XGBOOST_F110 − OPS_raw | fixed_0.5 | f1 | -0.0179 | [-0.0673, +0.0315] | 1/5 | No clear difference |
| XGBOOST_F110 − OPS_raw | nested_theta | f1 | -0.0187 | [-0.0716, +0.0343] | 2/5 | No clear difference |
| XGBOOST_F110 − OPS_110 | fixed_0.5 | f1 | -0.0340 | [-0.0823, +0.0143] | 1/5 | No clear difference |
| XGBOOST_F110 − OPS_110 | nested_theta | f1 | -0.0291 | [-0.0793, +0.0211] | 1/5 | No clear difference |
| XGBOOST_F110 − FCNN_18 | fixed_0.5 | f1 | +0.0428 | [+0.0011, +0.0844] | 5/5 | A better |
| XGBOOST_F110 − FCNN_18 | nested_theta | f1 | +0.0289 | [-0.0108, +0.0686] | 4/5 | No clear difference |
| XGBOOST_F110 − FCNN_110 | fixed_0.5 | f1 | -0.0085 | [-0.0547, +0.0377] | 2/5 | No clear difference |
| XGBOOST_F110 − FCNN_110 | nested_theta | f1 | -0.0089 | [-0.0460, +0.0282] | 2/5 | No clear difference |
| XGBOOST_F110 − MLP_F110_D3 (user's MLP) | fixed_0.5 | f1 | -0.0089 | [-0.0591, +0.0412] | 2/5 | No clear difference |
| XGBOOST_F110 − MLP_F110_D3 (user's MLP) | nested_theta | f1 | -0.0046 | [-0.0472, +0.0380] | 2/5 | No clear difference |
| XGBOOST_F110 − ENS_F110_D3_H450 | fixed_0.5 | f1 | -0.0258 | [-0.0776, +0.0259] | 1/5 | No clear difference |
| XGBOOST_F110 − ENS_F110_D3_H450 | nested_theta | f1 | -0.0207 | [-0.0679, +0.0266] | 1/5 | No clear difference |
| LIGHTGBM_F110 − OPS_raw | fixed_0.5 | f1 | -0.0006 | [-0.0426, +0.0415] | 3/5 | No clear difference |
| LIGHTGBM_F110 − OPS_raw | nested_theta | f1 | -0.0077 | [-0.0477, +0.0322] | 3/5 | No clear difference |
| LIGHTGBM_F110 − OPS_110 | fixed_0.5 | f1 | -0.0166 | [-0.0499, +0.0166] | 1/5 | No clear difference |
| LIGHTGBM_F110 − OPS_110 | nested_theta | f1 | -0.0181 | [-0.0520, +0.0157] | 1/5 | No clear difference |
| LIGHTGBM_F110 − FCNN_18 | fixed_0.5 | f1 | +0.0601 | [+0.0331, +0.0871] | 5/5 | A better |
| LIGHTGBM_F110 − FCNN_18 | nested_theta | f1 | +0.0398 | [+0.0163, +0.0634] | 5/5 | A better |
| LIGHTGBM_F110 − FCNN_110 | fixed_0.5 | f1 | +0.0088 | [-0.0228, +0.0405] | 3/5 | No clear difference |
| LIGHTGBM_F110 − FCNN_110 | nested_theta | f1 | +0.0020 | [-0.0215, +0.0255] | 2/5 | No clear difference |
| LIGHTGBM_F110 − MLP_F110_D3 (user's MLP) | fixed_0.5 | f1 | +0.0084 | [-0.0279, +0.0447] | 3/5 | No clear difference |
| LIGHTGBM_F110 − MLP_F110_D3 (user's MLP) | nested_theta | f1 | +0.0063 | [-0.0325, +0.0450] | 2/5 | No clear difference |
| LIGHTGBM_F110 − ENS_F110_D3_H450 | fixed_0.5 | f1 | -0.0085 | [-0.0460, +0.0291] | 1/5 | No clear difference |
| LIGHTGBM_F110 − ENS_F110_D3_H450 | nested_theta | f1 | -0.0097 | [-0.0454, +0.0259] | 1/5 | No clear difference |
| CATBOOST_F110 − OPS_raw | fixed_0.5 | f1 | -0.0020 | [-0.0399, +0.0360] | 2/5 | No clear difference |
| CATBOOST_F110 − OPS_raw | nested_theta | f1 | -0.0040 | [-0.0494, +0.0413] | 2/5 | No clear difference |
| CATBOOST_F110 − OPS_110 | fixed_0.5 | f1 | -0.0181 | [-0.0559, +0.0198] | 1/5 | No clear difference |
| CATBOOST_F110 − OPS_110 | nested_theta | f1 | -0.0145 | [-0.0624, +0.0335] | 2/5 | No clear difference |
| CATBOOST_F110 − FCNN_18 | fixed_0.5 | f1 | +0.0587 | [+0.0231, +0.0942] | 5/5 | A better |
| CATBOOST_F110 − FCNN_18 | nested_theta | f1 | +0.0435 | [-0.0013, +0.0883] | 4/5 | No clear difference |
| CATBOOST_F110 − FCNN_110 | fixed_0.5 | f1 | +0.0074 | [-0.0252, +0.0401] | 3/5 | No clear difference |
| CATBOOST_F110 − FCNN_110 | nested_theta | f1 | +0.0057 | [-0.0323, +0.0437] | 3/5 | No clear difference |
| CATBOOST_F110 − MLP_F110_D3 (user's MLP) | fixed_0.5 | f1 | +0.0070 | [-0.0295, +0.0435] | 3/5 | No clear difference |
| CATBOOST_F110 − MLP_F110_D3 (user's MLP) | nested_theta | f1 | +0.0100 | [-0.0251, +0.0450] | 2/5 | No clear difference |
| CATBOOST_F110 − ENS_F110_D3_H450 | fixed_0.5 | f1 | -0.0099 | [-0.0481, +0.0284] | 2/5 | No clear difference |
| CATBOOST_F110 − ENS_F110_D3_H450 | nested_theta | f1 | -0.0060 | [-0.0528, +0.0407] | 2/5 | No clear difference |
| EXTRATREES_F110 − OPS_raw | fixed_0.5 | f1 | +0.0142 | [-0.0014, +0.0298] | 4/5 | No clear difference |
| EXTRATREES_F110 − OPS_raw | nested_theta | f1 | +0.0097 | [-0.0205, +0.0400] | 3/5 | No clear difference |
| EXTRATREES_F110 − OPS_110 | fixed_0.5 | f1 | -0.0019 | [-0.0149, +0.0111] | 3/5 | No clear difference |
| EXTRATREES_F110 − OPS_110 | nested_theta | f1 | -0.0007 | [-0.0215, +0.0201] | 3/5 | No clear difference |
| EXTRATREES_F110 − FCNN_18 | fixed_0.5 | f1 | +0.0749 | [+0.0513, +0.0984] | 5/5 | A better |
| EXTRATREES_F110 − FCNN_18 | nested_theta | f1 | +0.0573 | [+0.0486, +0.0659] | 5/5 | A better |
| EXTRATREES_F110 − FCNN_110 | fixed_0.5 | f1 | +0.0236 | [+0.0134, +0.0339] | 5/5 | A better |
| EXTRATREES_F110 − FCNN_110 | nested_theta | f1 | +0.0195 | [+0.0071, +0.0318] | 5/5 | A better |
| EXTRATREES_F110 − MLP_F110_D3 (user's MLP) | fixed_0.5 | f1 | +0.0232 | [+0.0111, +0.0352] | 5/5 | A better |
| EXTRATREES_F110 − MLP_F110_D3 (user's MLP) | nested_theta | f1 | +0.0237 | [-0.0092, +0.0567] | 5/5 | No clear difference |
| EXTRATREES_F110 − ENS_F110_D3_H450 | fixed_0.5 | f1 | +0.0063 | [-0.0085, +0.0210] | 3/5 | No clear difference |
| EXTRATREES_F110 − ENS_F110_D3_H450 | nested_theta | f1 | +0.0077 | [-0.0140, +0.0294] | 3/5 | No clear difference |

## HGB_SELECTED choices

- fold 0: HGB_F110_lr0.035_it650_L7_m30_none (inner F1 0.9305)
- fold 1: HGB_F110_lr0.035_it650_L15_m5_bal (inner F1 0.9325)
- fold 2: HGB_F101_lr0.035_it650_L7_m5_none (inner F1 0.9286)
- fold 3: HGB_F110_lr0.035_it650_L31_m5_bal (inner F1 0.9291)
- fold 4: HGB_F101_lr0.035_it650_L31_m5_bal (inner F1 0.9315)

HGB_SELECTED is the honest CV estimate of a tuned HistGB. The locked configuration's own CV mean is optimistic (it was chosen as the best of 145); phase 2 tests it once on the official test.
