# The user's earlier models (sota_recovery recipe: 1,275 train / 319 dev-val), 5 seeds

- Official OPSSAT-AD test, 529 segments; seal `bb389193942516b3`; evaluated once.
- Disclosure: this test split has been evaluated before (V4 baselines, the locked ensemble). Everything here was fixed before this evaluation (phase-1 lock rule / original recipe); nothing is selected on test.

| Model | Rule | F1 | SD | min–max | Precision | Recall | MCC | PR-AUC | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| HistGB_110 | fixed_0.5 | **0.9585** | 0.0000 | 0.959–0.959 | 1.0000 | 0.9204 | 0.9491 | 0.9902 | 0.0 | 9.0 |
| OPS_110 | fixed_0.5 | **0.9579** | 0.0068 | 0.951–0.969 | 0.9693 | 0.9469 | 0.9468 | 0.9919 | 3.4 | 6.0 |
| XGBoost (110 features) | cv_or_dev_theta | **0.9577** | 0.0053 | 0.950–0.964 | 0.9726 | 0.9434 | 0.9467 | 0.9906 | 3.0 | 6.4 |
| OPS_raw | fixed_0.5 | **0.9565** | 0.0093 | 0.948–0.969 | 0.9611 | 0.9522 | 0.9449 | 0.9819 | 4.4 | 5.4 |
| CatBoost (110 features) | fixed_0.5 | **0.9563** | 0.0090 | 0.941–0.964 | 0.9850 | 0.9292 | 0.9455 | 0.9890 | 1.6 | 8.0 |
| HistGB (110 features) | cv_or_dev_theta | **0.9550** | 0.0000 | 0.955–0.955 | 0.9725 | 0.9381 | 0.9432 | 0.9889 | 3.0 | 7.0 |
| HistGB (110 features) | fixed_0.5 | **0.9541** | 0.0000 | 0.954–0.954 | 0.9905 | 0.9204 | 0.9433 | 0.9889 | 1.0 | 9.0 |
| XGBoost (110 features) | fixed_0.5 | **0.9535** | 0.0039 | 0.949–0.959 | 0.9832 | 0.9257 | 0.9421 | 0.9906 | 1.8 | 8.4 |
| CatBoost (110 features) | cv_or_dev_theta | **0.9472** | 0.0123 | 0.931–0.959 | 0.9923 | 0.9062 | 0.9353 | 0.9890 | 0.8 | 10.6 |
| LightGBM (110 features) | cv_or_dev_theta | **0.9451** | 0.0051 | 0.940–0.950 | 0.9774 | 0.9150 | 0.9317 | 0.9882 | 2.4 | 9.6 |
| FCNN (18 features, our implementation) | cv_or_dev_theta | **0.9407** | 0.0046 | 0.936–0.945 | 0.9700 | 0.9133 | 0.9260 | 0.9749 | 3.2 | 9.8 |
| ExtraTrees (110 features) | fixed_0.5 | **0.9405** | 0.0041 | 0.935–0.944 | 0.9902 | 0.8956 | 0.9272 | 0.9885 | 1.0 | 11.8 |
| LightGBM (110 features) | fixed_0.5 | **0.9401** | 0.0000 | 0.940–0.940 | 0.9808 | 0.9027 | 0.9259 | 0.9882 | 2.0 | 11.0 |
| FCNN_18 | fixed_0.5 | **0.9397** | 0.0038 | 0.936–0.944 | 0.9161 | 0.9646 | 0.9233 | 0.9845 | 10.0 | 4.0 |
| CNN fusion (waveform + 110 features) | cv_or_dev_theta | **0.9369** | 0.0106 | 0.926–0.955 | 0.9713 | 0.9062 | 0.9219 | 0.9771 | 3.2 | 10.6 |
| ExtraTrees (110 features) | cv_or_dev_theta | **0.9351** | 0.0128 | 0.919–0.944 | 0.9961 | 0.8814 | 0.9217 | 0.9885 | 0.4 | 13.4 |
| MLP (110 features) | fixed_0.5 | **0.9347** | 0.0122 | 0.916–0.946 | 0.9460 | 0.9239 | 0.9174 | 0.9784 | 6.0 | 8.6 |
| MLP (110 features) | cv_or_dev_theta | **0.9306** | 0.0172 | 0.911–0.950 | 0.9406 | 0.9221 | 0.9125 | 0.9784 | 6.8 | 8.8 |
| CNN-Transformer fusion (waveform + 110 features) | cv_or_dev_theta | **0.9298** | 0.0120 | 0.912–0.945 | 0.9620 | 0.9009 | 0.9127 | 0.9759 | 4.2 | 11.2 |
| CNN-Transformer fusion (waveform + 110 features) | fixed_0.5 | **0.9267** | 0.0184 | 0.905–0.946 | 0.9284 | 0.9257 | 0.9070 | 0.9759 | 8.2 | 8.4 |
| CNN fusion (waveform + 110 features) | fixed_0.5 | **0.9242** | 0.0182 | 0.910–0.946 | 0.9233 | 0.9257 | 0.9037 | 0.9771 | 8.8 | 8.4 |
| FCNN (18 features, our implementation) | fixed_0.5 | **0.9220** | 0.0119 | 0.905–0.934 | 0.8978 | 0.9487 | 0.9010 | 0.9749 | 12.4 | 5.8 |

## Paired bootstrap contrasts vs frozen re-implemented baselines (θ = 0.5 for the baselines)

| A − B | Metric | A rule | Δ | 95% CI | Verdict | Primary |
|---|---|---|---|---|---|---|
| mlp − OPS_raw | f1 | cv_or_dev_theta | -0.0259 | [-0.0554, +0.0014] | No clear difference |  |
| mlp − OPS_raw | f1 | fixed_0.5 | -0.0218 | [-0.0508, +0.0054] | No clear difference |  |
| mlp − OPS_raw | pr_auc | threshold-free | -0.0035 | [-0.0221, +0.0152] | No clear difference |  |
| mlp − FCNN_18 | f1 | cv_or_dev_theta | -0.0091 | [-0.0424, +0.0231] | No clear difference |  |
| mlp − FCNN_18 | f1 | fixed_0.5 | -0.0049 | [-0.0378, +0.0266] | No clear difference |  |
| mlp − FCNN_18 | pr_auc | threshold-free | -0.0061 | [-0.0227, +0.0074] | No clear difference |  |
| mlp − OPS_110 | f1 | cv_or_dev_theta | -0.0273 | [-0.0492, -0.0077] | A worse |  |
| mlp − OPS_110 | f1 | fixed_0.5 | -0.0232 | [-0.0433, -0.0051] | A worse |  |
| mlp − OPS_110 | pr_auc | threshold-free | -0.0135 | [-0.0266, -0.0028] | A worse |  |
| mlp − HistGB_110 | f1 | cv_or_dev_theta | -0.0279 | [-0.0595, +0.0018] | No clear difference |  |
| mlp − HistGB_110 | f1 | fixed_0.5 | -0.0238 | [-0.0549, +0.0053] | No clear difference |  |
| mlp − HistGB_110 | pr_auc | threshold-free | -0.0118 | [-0.0276, +0.0020] | No clear difference |  |
| fusion_transformer − OPS_raw | f1 | cv_or_dev_theta | -0.0267 | [-0.0566, +0.0010] | No clear difference |  |
| fusion_transformer − OPS_raw | f1 | fixed_0.5 | -0.0298 | [-0.0602, -0.0009] | A worse |  |
| fusion_transformer − OPS_raw | pr_auc | threshold-free | -0.0060 | [-0.0246, +0.0123] | No clear difference |  |
| fusion_transformer − FCNN_18 | f1 | cv_or_dev_theta | -0.0098 | [-0.0428, +0.0219] | No clear difference |  |
| fusion_transformer − FCNN_18 | f1 | fixed_0.5 | -0.0129 | [-0.0449, +0.0192] | No clear difference |  |
| fusion_transformer − FCNN_18 | pr_auc | threshold-free | -0.0085 | [-0.0253, +0.0054] | No clear difference |  |
| fusion_transformer − OPS_110 | f1 | cv_or_dev_theta | -0.0281 | [-0.0517, -0.0080] | A worse |  |
| fusion_transformer − OPS_110 | f1 | fixed_0.5 | -0.0312 | [-0.0523, -0.0106] | A worse |  |
| fusion_transformer − OPS_110 | pr_auc | threshold-free | -0.0160 | [-0.0300, -0.0045] | A worse |  |
| fusion_transformer − HistGB_110 | f1 | cv_or_dev_theta | -0.0287 | [-0.0595, +0.0016] | No clear difference |  |
| fusion_transformer − HistGB_110 | f1 | fixed_0.5 | -0.0318 | [-0.0640, +0.0006] | No clear difference |  |
| fusion_transformer − HistGB_110 | pr_auc | threshold-free | -0.0143 | [-0.0306, +0.0002] | No clear difference |  |
| extratrees − OPS_raw | f1 | cv_or_dev_theta | -0.0214 | [-0.0548, +0.0079] | No clear difference |  |
| extratrees − OPS_raw | f1 | fixed_0.5 | -0.0160 | [-0.0479, +0.0120] | No clear difference |  |
| extratrees − OPS_raw | pr_auc | threshold-free | +0.0065 | [-0.0000, +0.0150] | No clear difference |  |
| extratrees − FCNN_18 | f1 | cv_or_dev_theta | -0.0046 | [-0.0409, +0.0268] | No clear difference |  |
| extratrees − FCNN_18 | f1 | fixed_0.5 | +0.0008 | [-0.0338, +0.0307] | No clear difference |  |
| extratrees − FCNN_18 | pr_auc | threshold-free | +0.0040 | [-0.0113, +0.0178] | No clear difference |  |
| extratrees − OPS_110 | f1 | cv_or_dev_theta | -0.0229 | [-0.0503, +0.0006] | No clear difference |  |
| extratrees − OPS_110 | f1 | fixed_0.5 | -0.0174 | [-0.0434, +0.0056] | No clear difference |  |
| extratrees − OPS_110 | pr_auc | threshold-free | -0.0034 | [-0.0101, +0.0017] | No clear difference |  |
| extratrees − HistGB_110 | f1 | cv_or_dev_theta | -0.0235 | [-0.0468, -0.0029] | A worse |  |
| extratrees − HistGB_110 | f1 | fixed_0.5 | -0.0180 | [-0.0415, +0.0019] | No clear difference |  |
| extratrees − HistGB_110 | pr_auc | threshold-free | -0.0017 | [-0.0080, +0.0034] | No clear difference |  |
| fusion − OPS_raw | f1 | cv_or_dev_theta | -0.0196 | [-0.0471, +0.0068] | No clear difference |  |
| fusion − OPS_raw | f1 | fixed_0.5 | -0.0323 | [-0.0613, -0.0045] | A worse |  |
| fusion − OPS_raw | pr_auc | threshold-free | -0.0048 | [-0.0226, +0.0135] | No clear difference |  |
| fusion − FCNN_18 | f1 | cv_or_dev_theta | -0.0028 | [-0.0353, +0.0281] | No clear difference |  |
| fusion − FCNN_18 | f1 | fixed_0.5 | -0.0155 | [-0.0476, +0.0139] | No clear difference |  |
| fusion − FCNN_18 | pr_auc | threshold-free | -0.0074 | [-0.0242, +0.0065] | No clear difference |  |
| fusion − OPS_110 | f1 | cv_or_dev_theta | -0.0210 | [-0.0418, -0.0015] | A worse |  |
| fusion − OPS_110 | f1 | fixed_0.5 | -0.0337 | [-0.0551, -0.0132] | A worse |  |
| fusion − OPS_110 | pr_auc | threshold-free | -0.0148 | [-0.0281, -0.0039] | A worse |  |
| fusion − HistGB_110 | f1 | cv_or_dev_theta | -0.0216 | [-0.0504, +0.0072] | No clear difference |  |
| fusion − HistGB_110 | f1 | fixed_0.5 | -0.0343 | [-0.0660, -0.0026] | A worse |  |
| fusion − HistGB_110 | pr_auc | threshold-free | -0.0131 | [-0.0288, +0.0005] | No clear difference |  |
| fcnn18 − OPS_raw | f1 | cv_or_dev_theta | -0.0157 | [-0.0459, +0.0115] | No clear difference |  |
| fcnn18 − OPS_raw | f1 | fixed_0.5 | -0.0345 | [-0.0659, -0.0026] | A worse |  |
| fcnn18 − OPS_raw | pr_auc | threshold-free | -0.0071 | [-0.0292, +0.0161] | No clear difference |  |
| fcnn18 − FCNN_18 | f1 | cv_or_dev_theta | +0.0011 | [-0.0267, +0.0271] | No clear difference |  |
| fcnn18 − FCNN_18 | f1 | fixed_0.5 | -0.0177 | [-0.0368, +0.0004] | No clear difference |  |
| fcnn18 − FCNN_18 | pr_auc | threshold-free | -0.0096 | [-0.0196, -0.0020] | A worse |  |
| fcnn18 − OPS_110 | f1 | cv_or_dev_theta | -0.0172 | [-0.0423, +0.0041] | No clear difference |  |
| fcnn18 − OPS_110 | f1 | fixed_0.5 | -0.0359 | [-0.0624, -0.0085] | A worse |  |
| fcnn18 − OPS_110 | pr_auc | threshold-free | -0.0171 | [-0.0354, -0.0007] | A worse |  |
| fcnn18 − HistGB_110 | f1 | cv_or_dev_theta | -0.0178 | [-0.0519, +0.0155] | No clear difference |  |
| fcnn18 − HistGB_110 | f1 | fixed_0.5 | -0.0365 | [-0.0731, +0.0004] | No clear difference |  |
| fcnn18 − HistGB_110 | pr_auc | threshold-free | -0.0153 | [-0.0355, +0.0024] | No clear difference |  |
| histgb − OPS_raw | f1 | cv_or_dev_theta | -0.0015 | [-0.0284, +0.0219] | No clear difference |  |
| histgb − OPS_raw | f1 | fixed_0.5 | -0.0024 | [-0.0307, +0.0230] | No clear difference |  |
| histgb − OPS_raw | pr_auc | threshold-free | +0.0069 | [+0.0009, +0.0143] | A better |  |
| histgb − FCNN_18 | f1 | cv_or_dev_theta | +0.0153 | [-0.0148, +0.0430] | No clear difference |  |
| histgb − FCNN_18 | f1 | fixed_0.5 | +0.0144 | [-0.0199, +0.0457] | No clear difference |  |
| histgb − FCNN_18 | pr_auc | threshold-free | +0.0044 | [-0.0114, +0.0200] | No clear difference |  |
| histgb − OPS_110 | f1 | cv_or_dev_theta | -0.0030 | [-0.0236, +0.0157] | No clear difference |  |
| histgb − OPS_110 | f1 | fixed_0.5 | -0.0038 | [-0.0267, +0.0163] | No clear difference |  |
| histgb − OPS_110 | pr_auc | threshold-free | -0.0031 | [-0.0116, +0.0032] | No clear difference |  |
| histgb − HistGB_110 | f1 | cv_or_dev_theta | -0.0036 | [-0.0268, +0.0204] | No clear difference |  |
| histgb − HistGB_110 | f1 | fixed_0.5 | -0.0044 | [-0.0271, +0.0150] | No clear difference |  |
| histgb − HistGB_110 | pr_auc | threshold-free | -0.0014 | [-0.0058, +0.0032] | No clear difference |  |
| xgboost − OPS_raw | f1 | cv_or_dev_theta | +0.0013 | [-0.0238, +0.0236] | No clear difference |  |
| xgboost − OPS_raw | f1 | fixed_0.5 | -0.0030 | [-0.0299, +0.0207] | No clear difference |  |
| xgboost − OPS_raw | pr_auc | threshold-free | +0.0087 | [+0.0018, +0.0174] | A better |  |
| xgboost − FCNN_18 | f1 | cv_or_dev_theta | +0.0181 | [-0.0125, +0.0455] | No clear difference |  |
| xgboost − FCNN_18 | f1 | fixed_0.5 | +0.0138 | [-0.0169, +0.0419] | No clear difference |  |
| xgboost − FCNN_18 | pr_auc | threshold-free | +0.0061 | [-0.0095, +0.0208] | No clear difference |  |
| xgboost − OPS_110 | f1 | cv_or_dev_theta | -0.0002 | [-0.0220, +0.0216] | No clear difference |  |
| xgboost − OPS_110 | f1 | fixed_0.5 | -0.0044 | [-0.0277, +0.0180] | No clear difference |  |
| xgboost − OPS_110 | pr_auc | threshold-free | -0.0013 | [-0.0073, +0.0040] | No clear difference |  |
| xgboost − HistGB_110 | f1 | cv_or_dev_theta | -0.0008 | [-0.0244, +0.0225] | No clear difference |  |
| xgboost − HistGB_110 | f1 | fixed_0.5 | -0.0050 | [-0.0260, +0.0152] | No clear difference |  |
| xgboost − HistGB_110 | pr_auc | threshold-free | +0.0004 | [-0.0056, +0.0057] | No clear difference |  |
| lightgbm − OPS_raw | f1 | cv_or_dev_theta | -0.0114 | [-0.0404, +0.0154] | No clear difference |  |
| lightgbm − OPS_raw | f1 | fixed_0.5 | -0.0164 | [-0.0499, +0.0137] | No clear difference |  |
| lightgbm − OPS_raw | pr_auc | threshold-free | +0.0062 | [+0.0004, +0.0132] | A better |  |
| lightgbm − FCNN_18 | f1 | cv_or_dev_theta | +0.0054 | [-0.0278, +0.0351] | No clear difference |  |
| lightgbm − FCNN_18 | f1 | fixed_0.5 | +0.0004 | [-0.0349, +0.0324] | No clear difference |  |
| lightgbm − FCNN_18 | pr_auc | threshold-free | +0.0037 | [-0.0118, +0.0189] | No clear difference |  |
| lightgbm − OPS_110 | f1 | cv_or_dev_theta | -0.0128 | [-0.0364, +0.0090] | No clear difference |  |
| lightgbm − OPS_110 | f1 | fixed_0.5 | -0.0178 | [-0.0465, +0.0071] | No clear difference |  |
| lightgbm − OPS_110 | pr_auc | threshold-free | -0.0038 | [-0.0127, +0.0026] | No clear difference |  |
| lightgbm − HistGB_110 | f1 | cv_or_dev_theta | -0.0134 | [-0.0326, +0.0018] | No clear difference |  |
| lightgbm − HistGB_110 | f1 | fixed_0.5 | -0.0184 | [-0.0387, -0.0044] | A worse |  |
| lightgbm − HistGB_110 | pr_auc | threshold-free | -0.0020 | [-0.0065, +0.0022] | No clear difference |  |
| catboost − OPS_raw | f1 | cv_or_dev_theta | -0.0093 | [-0.0353, +0.0147] | No clear difference |  |
| catboost − OPS_raw | f1 | fixed_0.5 | -0.0002 | [-0.0222, +0.0216] | No clear difference |  |
| catboost − OPS_raw | pr_auc | threshold-free | +0.0071 | [+0.0017, +0.0137] | A better |  |
| catboost − FCNN_18 | f1 | cv_or_dev_theta | +0.0075 | [-0.0225, +0.0358] | No clear difference |  |
| catboost − FCNN_18 | f1 | fixed_0.5 | +0.0166 | [-0.0108, +0.0433] | No clear difference |  |
| catboost − FCNN_18 | pr_auc | threshold-free | +0.0045 | [-0.0111, +0.0191] | No clear difference |  |
| catboost − OPS_110 | f1 | cv_or_dev_theta | -0.0107 | [-0.0317, +0.0086] | No clear difference |  |
| catboost − OPS_110 | f1 | fixed_0.5 | -0.0016 | [-0.0187, +0.0156] | No clear difference |  |
| catboost − OPS_110 | pr_auc | threshold-free | -0.0029 | [-0.0122, +0.0034] | No clear difference |  |
| catboost − HistGB_110 | f1 | cv_or_dev_theta | -0.0113 | [-0.0280, +0.0034] | No clear difference |  |
| catboost − HistGB_110 | f1 | fixed_0.5 | -0.0023 | [-0.0192, +0.0138] | No clear difference |  |
| catboost − HistGB_110 | pr_auc | threshold-free | -0.0012 | [-0.0054, +0.0032] | No clear difference |  |

## Published references (same split)

- OpsSatNet-base (Sensors 2026): F1 0.960 ± 0.009 (5 runs)
- OpsSatNet-tiny (Sensors 2026): F1 0.952 ± 0.010 (5 runs)
- FCNN (Sci. Data 2025): F1 0.946 (1 run)
