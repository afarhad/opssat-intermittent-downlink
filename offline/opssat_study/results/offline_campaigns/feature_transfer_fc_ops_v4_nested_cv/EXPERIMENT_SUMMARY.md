# OPS_SAT_FeatureTransfer_V4_NestedCV — Experiment summary

## Status

- Completed tasks: **450** of 450 expected.
- Failed tasks: **0**
- Mode: `full`; epochs: 60; seeds: [42, 1, 7, 123, 2024].
- Official test set (529 segments): **excluded** from calibration, training, thresholds, metrics and comparisons.

## Validation protocol

- Decision: **GROUPED_CV_INFEASIBLE** → protocol `SECONDARY_segment_disjoint_channel_class_stratified`.
- **Limitation:** Folds are segment-disjoint but not temporally independent: segments from the same UTC day / continuous observation session (and simultaneous channels) can fall in both training and validation. Results do NOT demonstrate temporal generalisation.
- These are therefore *segment-disjoint* (not grouped) estimates and are labelled SECONDARY protocol.
- Architectures/hyperparameters were preselected during V3 exploration on a single 1275/319 split; V4 estimates are CONDITIONAL validation of preselected candidates, not an independent architecture search.
- FCNN and OpsSatNet are reconstructions, not verified exact reproductions.
- Nested thresholds were chosen on inner-fold OOF predictions only and applied unchanged to outer folds.
- All numbers below are training-partition cross-validation estimates and remain **exploratory**; they are not official-test results and not comparable to published figures.

## Fixed-threshold (0.5) results

| Config | Role | Runs | F1 | SD(folds) | PR-AUC | SD(folds) | ROC-AUC | MCC | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| FCNN_18 | primary | 25/25 | 0.8643 | 0.0058 | 0.9504 | 0.0146 | 0.9764 | 0.8300 | 11.1 | 6.9 |
| FCNN_27 | primary | 25/25 | 0.8774 | 0.0067 | 0.9552 | 0.0133 | 0.9779 | 0.8464 | 9.7 | 6.4 |
| FCNN_101 | primary | 25/25 | 0.9057 | 0.0133 | 0.9689 | 0.0131 | 0.9820 | 0.8822 | 6.6 | 5.6 |
| FCNN_110 | primary | 25/25 | 0.9156 | 0.0176 | 0.9702 | 0.0147 | 0.9810 | 0.8945 | 5.8 | 5.1 |
| FCNN_110_depth4 | supplementary | 25/25 | 0.9196 | 0.0151 | 0.9701 | 0.0147 | 0.9797 | 0.8996 | 5.8 | 4.6 |
| OPS_raw | primary | 25/25 | 0.9250 | 0.0298 | 0.9638 | 0.0212 | 0.9801 | 0.9074 | 3.6 | 5.8 |
| OPS_101 | primary | 25/25 | 0.9369 | 0.0106 | 0.9772 | 0.0114 | 0.9896 | 0.9221 | 2.7 | 5.2 |
| OPS_110 | primary | 25/25 | 0.9411 | 0.0153 | 0.9776 | 0.0126 | 0.9900 | 0.9274 | 2.6 | 4.8 |
| OPS_18 | supplementary | 25/25 | 0.9298 | 0.0276 | 0.9674 | 0.0182 | 0.9805 | 0.9134 | 3.3 | 5.5 |
| OPS_110_drop_spectral | supplementary | 25/25 | 0.9394 | 0.0171 | 0.9770 | 0.0115 | 0.9889 | 0.9252 | 2.5 | 5.1 |
| OPS_110_shuffled | supplementary | 25/25 | 0.9224 | 0.0268 | 0.9650 | 0.0192 | 0.9794 | 0.9045 | 3.4 | 6.3 |
| OPS_110_noFiLM | supplementary | 25/25 | 0.9439 | 0.0149 | 0.9781 | 0.0118 | 0.9892 | 0.9306 | 2.5 | 4.6 |
| OPS_110_noAttention | supplementary | 25/25 | 0.9336 | 0.0147 | 0.9781 | 0.0100 | 0.9890 | 0.9180 | 3.0 | 5.4 |
| OPS_110_noBoth | supplementary | 25/25 | 0.9390 | 0.0197 | 0.9785 | 0.0114 | 0.9896 | 0.9248 | 2.5 | 5.1 |
| HistGB_18 | control | 25/25 | 0.8974 | 0.0277 | 0.9558 | 0.0179 | 0.9794 | 0.8764 | 2.8 | 9.6 |
| HistGB_101 | control | 25/25 | 0.9258 | 0.0186 | 0.9730 | 0.0128 | 0.9883 | 0.9091 | 2.6 | 6.6 |
| HistGB_110 | control | 25/25 | 0.9258 | 0.0186 | 0.9723 | 0.0127 | 0.9874 | 0.9091 | 2.6 | 6.6 |
| HistGB_110_it650 | supplementary | 25/25 | 0.9258 | 0.0186 | 0.9734 | 0.0132 | 0.9878 | 0.9091 | 2.6 | 6.6 |

## Nested-threshold results (inner-fold selected θ)

| Config | Runs | θ mean | F1 | PR-AUC |
|---|---|---|---|---|
| FCNN_18 | 25 | 0.729 | 0.8775 | 0.9504 |
| FCNN_27 | 25 | 0.737 | 0.8958 | 0.9552 |
| FCNN_101 | 25 | 0.622 | 0.9094 | 0.9689 |
| FCNN_110 | 25 | 0.660 | 0.9154 | 0.9702 |
| FCNN_110_depth4 | 25 | 0.707 | 0.9198 | 0.9701 |
| OPS_raw | 25 | 0.530 | 0.9251 | 0.9638 |
| OPS_101 | 25 | 0.447 | 0.9355 | 0.9772 |
| OPS_110 | 25 | 0.591 | 0.9355 | 0.9776 |
| OPS_18 | 25 | 0.449 | 0.9311 | 0.9674 |
| OPS_110_drop_spectral | 25 | 0.493 | 0.9381 | 0.9770 |
| OPS_110_shuffled | 25 | 0.429 | 0.9206 | 0.9650 |
| OPS_110_noFiLM | 25 | 0.532 | 0.9421 | 0.9781 |
| OPS_110_noAttention | 25 | 0.591 | 0.9341 | 0.9781 |
| OPS_110_noBoth | 25 | 0.515 | 0.9364 | 0.9785 |
| HistGB_18 | 25 | 0.430 | 0.8930 | 0.9558 |
| HistGB_101 | 25 | 0.324 | 0.9328 | 0.9730 |
| HistGB_110 | 25 | 0.348 | 0.9221 | 0.9723 |
| HistGB_110_it650 | 25 | 0.268 | 0.9271 | 0.9734 |

## Main paired contrasts (fold = paired unit; descriptive intervals)

| Candidate − Baseline | Metric | Δ mean | 95% t-interval (df=k−1) | folds >0 | SD over seeds |
|---|---|---|---|---|---|
| FCNN_110 − FCNN_18 | f1 | +0.0513 | [+0.0298, +0.0727] | 5/5 | 0.0059 |
| FCNN_110 − FCNN_18 | pr_auc | +0.0198 | [+0.0026, +0.0370] | 5/5 | 0.0012 |
| FCNN_110 − FCNN_18 | fp | -5.3200 | [-8.9298, -1.7102] | 0/5 | 0.5404 |
| FCNN_110 − FCNN_18 | fn | -1.8000 | [-3.3003, -0.2997] | 0/5 | 0.5831 |
| FCNN_101 − FCNN_18 | f1 | +0.0414 | [+0.0248, +0.0580] | 5/5 | 0.0045 |
| FCNN_101 − FCNN_18 | pr_auc | +0.0185 | [+0.0044, +0.0326] | 5/5 | 0.0021 |
| FCNN_101 − FCNN_18 | fp | -4.4400 | [-7.3541, -1.5259] | 0/5 | 0.7403 |
| FCNN_101 − FCNN_18 | fn | -1.3600 | [-2.8228, +0.1028] | 1/5 | 0.5367 |
| FCNN_110 − FCNN_101 | f1 | +0.0099 | [+0.0037, +0.0161] | 5/5 | 0.0075 |
| FCNN_110 − FCNN_101 | pr_auc | +0.0013 | [-0.0033, +0.0059] | 4/5 | 0.0016 |
| FCNN_110 − FCNN_101 | fp | -0.8800 | [-2.2242, +0.4642] | 1/5 | 0.6419 |
| FCNN_110 − FCNN_101 | fn | -0.4400 | [-1.4848, +0.6048] | 1/5 | 0.6841 |
| FCNN_27 − FCNN_18 | f1 | +0.0131 | [+0.0081, +0.0182] | 5/5 | 0.0068 |
| FCNN_27 − FCNN_18 | pr_auc | +0.0048 | [-0.0057, +0.0154] | 4/5 | 0.0013 |
| FCNN_27 − FCNN_18 | fp | -1.3600 | [-3.0661, +0.3461] | 0/5 | 0.8649 |
| FCNN_27 − FCNN_18 | fn | -0.4800 | [-1.3509, +0.3909] | 1/5 | 0.3033 |
| OPS_110 − OPS_raw | f1 | +0.0161 | [-0.0041, +0.0362] | 4/5 | 0.0096 |
| OPS_110 − OPS_raw | pr_auc | +0.0138 | [+0.0012, +0.0265] | 5/5 | 0.0062 |
| OPS_110 − OPS_raw | fp | -1.0400 | [-2.5748, +0.4948] | 1/5 | 0.9940 |
| OPS_110 − OPS_raw | fn | -0.9600 | [-2.3360, +0.4160] | 1/5 | 1.0714 |
| OPS_101 − OPS_raw | f1 | +0.0119 | [-0.0126, +0.0365] | 3/5 | 0.0086 |
| OPS_101 − OPS_raw | pr_auc | +0.0134 | [+0.0009, +0.0259] | 5/5 | 0.0058 |
| OPS_101 − OPS_raw | fp | -0.9200 | [-2.3850, +0.5450] | 1/5 | 0.8319 |
| OPS_101 − OPS_raw | fn | -0.5600 | [-2.2570, +1.1370] | 2/5 | 0.9633 |
| OPS_110 − OPS_110_shuffled | f1 | +0.0187 | [+0.0012, +0.0362] | 5/5 | 0.0096 |
| OPS_110 − OPS_110_shuffled | pr_auc | +0.0126 | [+0.0021, +0.0231] | 5/5 | 0.0070 |
| OPS_110 − OPS_110_shuffled | fp | -0.8000 | [-2.0904, +0.4904] | 1/5 | 1.0100 |
| OPS_110 − OPS_110_shuffled | fn | -1.4800 | [-2.8804, -0.0796] | 0/5 | 1.0918 |
| OPS_110_drop_spectral − OPS_110 | f1 | -0.0017 | [-0.0098, +0.0064] | 1/5 | 0.0043 |
| OPS_110_drop_spectral − OPS_110 | pr_auc | -0.0005 | [-0.0039, +0.0028] | 3/5 | 0.0022 |
| OPS_110_drop_spectral − OPS_110 | fp | -0.0800 | [-1.1129, +0.9529] | 3/5 | 0.3033 |
| OPS_110_drop_spectral − OPS_110 | fn | +0.2800 | [-0.2350, +0.7950] | 4/5 | 0.6573 |
| OPS_18 − OPS_raw | f1 | +0.0048 | [+0.0006, +0.0090] | 5/5 | 0.0045 |
| OPS_18 − OPS_raw | pr_auc | +0.0037 | [-0.0024, +0.0098] | 4/5 | 0.0085 |
| OPS_18 − OPS_raw | fp | -0.2800 | [-0.8517, +0.2917] | 1/5 | 0.8319 |
| OPS_18 − OPS_raw | fn | -0.3200 | [-0.6532, +0.0132] | 0/5 | 0.7014 |
| FCNN_110_depth4 − FCNN_110 | f1 | +0.0041 | [-0.0048, +0.0129] | 4/5 | 0.0029 |
| FCNN_110_depth4 − FCNN_110 | pr_auc | -0.0000 | [-0.0053, +0.0052] | 2/5 | 0.0025 |
| FCNN_110_depth4 − FCNN_110 | fp | +0.0000 | [-0.7654, +0.7654] | 2/5 | 0.2828 |
| FCNN_110_depth4 − FCNN_110 | fn | -0.4800 | [-1.2961, +0.3361] | 0/5 | 0.1789 |
| OPS_110_noFiLM − OPS_110 | f1 | +0.0028 | [-0.0059, +0.0115] | 4/5 | 0.0079 |
| OPS_110_noFiLM − OPS_110 | pr_auc | +0.0005 | [-0.0040, +0.0050] | 2/5 | 0.0023 |
| OPS_110_noFiLM − OPS_110 | fp | -0.0800 | [-0.8167, +0.6567] | 3/5 | 0.5215 |
| OPS_110_noFiLM − OPS_110 | fn | -0.2400 | [-1.4101, +0.9301] | 2/5 | 0.8173 |
| OPS_110_noAttention − OPS_110 | f1 | -0.0075 | [-0.0159, +0.0010] | 1/5 | 0.0084 |
| OPS_110_noAttention − OPS_110 | pr_auc | +0.0005 | [-0.0036, +0.0047] | 2/5 | 0.0019 |
| OPS_110_noAttention − OPS_110 | fp | +0.4400 | [-0.2028, +1.0828] | 4/5 | 1.0714 |
| OPS_110_noAttention − OPS_110 | fn | +0.5200 | [-0.1276, +1.1676] | 4/5 | 0.4382 |
| OPS_110_noBoth − OPS_110 | f1 | -0.0020 | [-0.0095, +0.0055] | 1/5 | 0.0038 |
| OPS_110_noBoth − OPS_110 | pr_auc | +0.0010 | [-0.0010, +0.0029] | 3/5 | 0.0031 |
| OPS_110_noBoth − OPS_110 | fp | -0.0400 | [-1.0548, +0.9748] | 2/5 | 0.8050 |
| OPS_110_noBoth − OPS_110 | fn | +0.2800 | [-0.2917, +0.8517] | 3/5 | 0.4382 |
| HistGB_110 − HistGB_18 | f1 | +0.0284 | [-0.0019, +0.0587] | 4/5 | 0.0000 |
| HistGB_110 − HistGB_18 | pr_auc | +0.0165 | [-0.0017, +0.0348] | 5/5 | 0.0000 |
| HistGB_110 − HistGB_18 | fp | -0.2000 | [-2.8919, +2.4919] | 2/5 | 0.0000 |
| HistGB_110 − HistGB_18 | fn | -3.0000 | [-6.6200, +0.6200] | 1/5 | 0.0000 |
| HistGB_101 − HistGB_18 | f1 | +0.0284 | [-0.0019, +0.0587] | 4/5 | 0.0000 |
| HistGB_101 − HistGB_18 | pr_auc | +0.0171 | [-0.0016, +0.0358] | 5/5 | 0.0000 |
| HistGB_101 − HistGB_18 | fp | -0.2000 | [-2.8919, +2.4919] | 2/5 | 0.0000 |
| HistGB_101 − HistGB_18 | fn | -3.0000 | [-6.6200, +0.6200] | 1/5 | 0.0000 |
| FCNN_110 − HistGB_110 | f1 | -0.0102 | [-0.0366, +0.0161] | 2/5 | 0.0046 |
| FCNN_110 − HistGB_110 | pr_auc | -0.0022 | [-0.0057, +0.0014] | 1/5 | 0.0011 |
| FCNN_110 − HistGB_110 | fp | +3.1600 | [+1.7840, +4.5360] | 5/5 | 0.3286 |
| FCNN_110 − HistGB_110 | fn | -1.4800 | [-4.0464, +1.0864] | 1/5 | 0.4604 |

Interpretation guardrails: five folds give limited power; the 25 fold×seed runs are correlated and are not 25 independent datasets. Treat intervals as descriptive.

