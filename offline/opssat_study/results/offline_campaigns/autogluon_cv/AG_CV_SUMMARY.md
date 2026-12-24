# AutoGluon under the HistGB nested-CV protocol (internal)

Official test split not used.

AutoGluon 1.6.3, presets `best_quality`, 3600 s per fit, eval metric log_loss, inputs F101, seeds [42], excluded model types: none.

Threshold-rule check: locked HistGB CV F1 recomputed 0.9358 (study 0.9358).

## Cross-validated results (mean over outer folds)

| Model | Rule | F1 | SD (folds) | Precision | Recall | PR-AUC | FP | FN | Folds |
|---|---|---|---|---|---|---|---|---|---|
| AUTOGLUON_F101 | fixed_0.5 | 0.9411 | 0.0169 | 0.9583 | 0.9251 | 0.9794 | 2.6 | 4.8 | 5 |
| AUTOGLUON_F101 | nested_theta | 0.9393 | 0.0156 | 0.9584 | 0.9218 | 0.9794 | 2.6 | 5.0 | 5 |
| CATBOOST_F110 | fixed_0.5 | 0.9230 | 0.0322 | 0.9710 | 0.8809 | 0.9752 | 1.7 | 7.7 | 5 |
| CATBOOST_F110 | nested_theta | 0.9211 | 0.0360 | 0.9535 | 0.8942 | 0.9752 | 2.9 | 6.8 | 5 |
| EXTRATREES_F110 | fixed_0.5 | 0.9392 | 0.0209 | 0.9739 | 0.9073 | 0.9799 | 1.6 | 6.0 | 5 |
| EXTRATREES_F110 | nested_theta | 0.9348 | 0.0092 | 0.9417 | 0.9295 | 0.9799 | 3.8 | 4.5 | 5 |
| FCNN_110 | fixed_0.5 | 0.9156 | 0.0176 | 0.9116 | 0.9204 | 0.9702 | 5.8 | 5.1 | 5 |
| FCNN_110 | nested_theta | 0.9154 | 0.0162 | 0.9274 | 0.9054 | 0.9702 | 4.6 | 6.1 | 5 |
| FCNN_18 | fixed_0.5 | 0.8643 | 0.0058 | 0.8395 | 0.8923 | 0.9504 | 11.1 | 6.9 | 5 |
| FCNN_18 | nested_theta | 0.8775 | 0.0057 | 0.9170 | 0.8444 | 0.9504 | 5.1 | 10.0 | 5 |
| HGB_F101_lr0.07_it300_L15_m5_bal | fixed_0.5 | 0.9351 | 0.0165 | 0.9493 | 0.9222 | 0.9743 | 3.2 | 5.0 | 5 |
| HGB_F101_lr0.07_it300_L15_m5_bal | nested_theta | 0.9358 | 0.0160 | 0.9608 | 0.9127 | 0.9743 | 2.4 | 5.6 | 5 |
| HGB_F110_lr0.035_it450_L15_m14_none | fixed_0.5 | 0.9258 | 0.0186 | 0.9578 | 0.8971 | 0.9723 | 2.6 | 6.6 | 5 |
| HGB_F110_lr0.035_it450_L15_m14_none | nested_theta | 0.9221 | 0.0278 | 0.9362 | 0.9095 | 0.9723 | 4.0 | 5.8 | 5 |
| HGB_SELECTED | nested_theta | 0.9248 | 0.0198 | 0.9347 | 0.9159 | 0.9724 | 4.2 | 5.4 | 5 |
| LIGHTGBM_F110 | fixed_0.5 | 0.9244 | 0.0226 | 0.9523 | 0.8990 | 0.9733 | 2.9 | 6.5 | 5 |
| LIGHTGBM_F110 | nested_theta | 0.9174 | 0.0175 | 0.9285 | 0.9082 | 0.9733 | 4.6 | 5.9 | 5 |
| OPS_110 | fixed_0.5 | 0.9411 | 0.0153 | 0.9596 | 0.9246 | 0.9776 | 2.6 | 4.8 | 5 |
| OPS_110 | nested_theta | 0.9355 | 0.0201 | 0.9609 | 0.9138 | 0.9776 | 2.5 | 5.5 | 5 |
| OPS_raw | fixed_0.5 | 0.9250 | 0.0298 | 0.9422 | 0.9098 | 0.9638 | 3.6 | 5.8 | 5 |
| OPS_raw | nested_theta | 0.9251 | 0.0287 | 0.9411 | 0.9109 | 0.9638 | 3.7 | 5.7 | 5 |
| XGBOOST_F110 | fixed_0.5 | 0.9071 | 0.0366 | 0.9510 | 0.8680 | 0.9696 | 2.8 | 8.5 | 5 |
| XGBOOST_F110 | nested_theta | 0.9064 | 0.0298 | 0.9196 | 0.8964 | 0.9696 | 5.2 | 6.7 | 5 |

## Paired contrasts (AutoGluon minus baseline, over outer folds)

| Baseline | Rule | Metric | Diff | 95% CI | Folds better | Verdict |
|---|---|---|---|---|---|---|
| HGB_F101_lr0.07_it300_L15_m5_bal | nested_theta | f1 | +0.0034 | [-0.0190, +0.0259] | 2/5 | No clear difference |
| HGB_F101_lr0.07_it300_L15_m5_bal | nested_theta | pr_auc | +0.0051 | [-0.0017, +0.0120] | 4/5 | No clear difference |
| HGB_F101_lr0.07_it300_L15_m5_bal | fixed_0.5 | f1 | +0.0060 | [-0.0183, +0.0302] | 3/5 | No clear difference |
| HGB_F101_lr0.07_it300_L15_m5_bal | fixed_0.5 | pr_auc | +0.0051 | [-0.0017, +0.0120] | 4/5 | No clear difference |
| HGB_F110_lr0.035_it450_L15_m14_none | nested_theta | f1 | +0.0171 | [-0.0133, +0.0476] | 4/5 | No clear difference |
| HGB_F110_lr0.035_it450_L15_m14_none | nested_theta | pr_auc | +0.0071 | [+0.0014, +0.0128] | 5/5 | A better |
| HGB_F110_lr0.035_it450_L15_m14_none | fixed_0.5 | f1 | +0.0153 | [-0.0083, +0.0389] | 4/5 | No clear difference |
| HGB_F110_lr0.035_it450_L15_m14_none | fixed_0.5 | pr_auc | +0.0071 | [+0.0014, +0.0128] | 5/5 | A better |
| HGB_SELECTED | nested_theta | f1 | +0.0145 | [-0.0250, +0.0541] | 3/5 | No clear difference |
| HGB_SELECTED | nested_theta | pr_auc | +0.0070 | [+0.0006, +0.0134] | 5/5 | A better |
| XGBOOST_F110 | nested_theta | f1 | +0.0328 | [-0.0124, +0.0780] | 4/5 | No clear difference |
| XGBOOST_F110 | nested_theta | pr_auc | +0.0098 | [+0.0008, +0.0188] | 5/5 | A better |
| XGBOOST_F110 | fixed_0.5 | f1 | +0.0340 | [-0.0114, +0.0795] | 4/5 | No clear difference |
| XGBOOST_F110 | fixed_0.5 | pr_auc | +0.0098 | [+0.0008, +0.0188] | 5/5 | A better |
| LIGHTGBM_F110 | nested_theta | f1 | +0.0219 | [-0.0052, +0.0490] | 4/5 | No clear difference |
| LIGHTGBM_F110 | nested_theta | pr_auc | +0.0061 | [+0.0019, +0.0103] | 5/5 | A better |
| LIGHTGBM_F110 | fixed_0.5 | f1 | +0.0167 | [-0.0137, +0.0470] | 4/5 | No clear difference |
| LIGHTGBM_F110 | fixed_0.5 | pr_auc | +0.0061 | [+0.0019, +0.0103] | 5/5 | A better |
| CATBOOST_F110 | nested_theta | f1 | +0.0182 | [-0.0277, +0.0642] | 3/5 | No clear difference |
| CATBOOST_F110 | nested_theta | pr_auc | +0.0042 | [-0.0018, +0.0103] | 3/5 | No clear difference |
| CATBOOST_F110 | fixed_0.5 | f1 | +0.0181 | [-0.0228, +0.0589] | 3/5 | No clear difference |
| CATBOOST_F110 | fixed_0.5 | pr_auc | +0.0042 | [-0.0018, +0.0103] | 3/5 | No clear difference |
| EXTRATREES_F110 | nested_theta | f1 | +0.0045 | [-0.0124, +0.0214] | 3/5 | No clear difference |
| EXTRATREES_F110 | nested_theta | pr_auc | -0.0005 | [-0.0072, +0.0063] | 3/5 | No clear difference |
| EXTRATREES_F110 | fixed_0.5 | f1 | +0.0019 | [-0.0158, +0.0197] | 2/5 | No clear difference |
| EXTRATREES_F110 | fixed_0.5 | pr_auc | -0.0005 | [-0.0072, +0.0063] | 3/5 | No clear difference |
| OPS_raw | nested_theta | f1 | +0.0142 | [-0.0087, +0.0371] | 4/5 | No clear difference |
| OPS_raw | nested_theta | pr_auc | +0.0157 | [+0.0025, +0.0288] | 5/5 | A better |
| OPS_raw | fixed_0.5 | f1 | +0.0161 | [-0.0069, +0.0391] | 3/5 | No clear difference |
| OPS_raw | fixed_0.5 | pr_auc | +0.0157 | [+0.0025, +0.0288] | 5/5 | A better |
| OPS_110 | nested_theta | f1 | +0.0038 | [-0.0077, +0.0153] | 4/5 | No clear difference |
| OPS_110 | nested_theta | pr_auc | +0.0018 | [-0.0019, +0.0056] | 3/5 | No clear difference |
| OPS_110 | fixed_0.5 | f1 | +0.0000 | [-0.0121, +0.0122] | 3/5 | No clear difference |
| OPS_110 | fixed_0.5 | pr_auc | +0.0018 | [-0.0019, +0.0056] | 3/5 | No clear difference |
| FCNN_18 | nested_theta | f1 | +0.0617 | [+0.0467, +0.0768] | 5/5 | A better |
| FCNN_18 | nested_theta | pr_auc | +0.0290 | [+0.0131, +0.0450] | 5/5 | A better |
| FCNN_18 | fixed_0.5 | f1 | +0.0768 | [+0.0548, +0.0987] | 5/5 | A better |
| FCNN_18 | fixed_0.5 | pr_auc | +0.0290 | [+0.0131, +0.0450] | 5/5 | A better |
| FCNN_110 | nested_theta | f1 | +0.0239 | [+0.0048, +0.0431] | 5/5 | A better |
| FCNN_110 | nested_theta | pr_auc | +0.0092 | [+0.0031, +0.0153] | 5/5 | A better |
| FCNN_110 | fixed_0.5 | f1 | +0.0255 | [+0.0069, +0.0441] | 5/5 | A better |
| FCNN_110 | fixed_0.5 | pr_auc | +0.0092 | [+0.0031, +0.0153] | 5/5 | A better |

## What AutoGluon built

Portfolio coverage: 0 of 20 fits reached the time limit (the full portfolio was trained in every fit). Mean fit time per level 2033 s (limit 3600 s); models trained per level 218 (mean); models needed by the final predictor 18 (mean over outer levels); machine load at fit start 2.9-6.5 (1-min average, 16 cores).

| Seed | Fold | Level | L1 trained | L2 trained | Model errors | Time limit reached | Fit (s) | Best model | Families in final predictor |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 0 | outer | 108/108 | 108/108 | 0 | no | 2130 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBM+NeuralNetFastAI+NeuralNetTorch+RandomForest+RandomForestEntr+XGBoost |
| 42 | 0 | inner0 | 108/108 | 108/108 | 0 | no | 2092 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBM+NeuralNetFastAI+NeuralNetTorch+RandomForest+RandomForestEntr+XGBoost |
| 42 | 0 | inner1 | 108/108 | 108/108 | 0 | no | 1726 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBMXT+NeuralNetFastAI+NeuralNetTorch+RandomForestEntr+XGBoost |
| 42 | 0 | inner2 | 108/108 | 108/108 | 0 | no | 1766 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBM+NeuralNetFastAI+NeuralNetTorch+RandomForestEntr+XGBoost |
| 42 | 1 | outer | 108/108 | 108/108 | 0 | no | 1469 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBM+NeuralNetFastAI+NeuralNetTorch+RandomForest+RandomForestEntr+XGBoost |
| 42 | 1 | inner0 | 108/108 | 108/108 | 0 | no | 1882 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBM+NeuralNetFastAI+NeuralNetTorch+RandomForestEntr+XGBoost |
| 42 | 1 | inner1 | 108/108 | 108/108 | 0 | no | 1815 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBM+NeuralNetFastAI+NeuralNetTorch+RandomForestEntr+XGBoost |
| 42 | 1 | inner2 | 108/108 | 108/108 | 0 | no | 2081 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBM+NeuralNetFastAI+NeuralNetTorch+RandomForestEntr+XGBoost |
| 42 | 2 | outer | 108/108 | 108/108 | 0 | no | 2354 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBM+LightGBMXT+NeuralNetFastAI+NeuralNetTorch+RandomForestEntr+RandomForestGini+XGBoost |
| 42 | 2 | inner0 | 108/108 | 108/108 | 0 | no | 2532 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBM+NeuralNetFastAI+NeuralNetTorch+RandomForestEntr+XGBoost |
| 42 | 2 | inner1 | 108/108 | 108/108 | 0 | no | 1770 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBMXT+NeuralNetFastAI+NeuralNetTorch+RandomForestGini+XGBoost |
| 42 | 2 | inner2 | 108/108 | 108/108 | 0 | no | 1841 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBM+NeuralNetFastAI+NeuralNetTorch+RandomForest+XGBoost |
| 42 | 3 | outer | 108/108 | 108/108 | 0 | no | 2787 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBM+LightGBMXT+NeuralNetFastAI+NeuralNetTorch+RandomForest+RandomForestEntr+XGBoost |
| 42 | 3 | inner0 | 108/108 | 108/108 | 0 | no | 2335 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBM+NeuralNetFastAI+NeuralNetTorch+RandomForestEntr+XGBoost |
| 42 | 3 | inner1 | 108/108 | 108/108 | 0 | no | 2039 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBM+NeuralNetFastAI+NeuralNetTorch+RandomForest+RandomForestEntr+XGBoost |
| 42 | 3 | inner2 | 108/108 | 108/108 | 0 | no | 2453 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBM+NeuralNetFastAI+NeuralNetTorch+RandomForestEntr+XGBoost |
| 42 | 4 | outer | 108/108 | 108/108 | 0 | no | 1618 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBM+NeuralNetFastAI+NeuralNetTorch+RandomForestEntr+RandomForestGini+XGBoost |
| 42 | 4 | inner0 | 108/108 | 108/108 | 0 | no | 1313 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBM+NeuralNetFastAI+NeuralNetTorch+RandomForest+RandomForestEntr+XGBoost |
| 42 | 4 | inner1 | 108/108 | 108/108 | 0 | no | 2510 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBM+NeuralNetFastAI+NeuralNetTorch+RandomForestEntr+XGBoost |
| 42 | 4 | inner2 | 108/108 | 108/108 | 0 | no | 2150 | WeightedEnsemble_L3 | CatBoost+ExtraTrees+LightGBM+NeuralNetFastAI+NeuralNetTorch+RandomForestGini+XGBoost |
