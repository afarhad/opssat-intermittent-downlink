# Seed replication of the locked MLP + HistGB ensemble (official OPSSAT-AD test, 529 segments)

- Seal `68211e3d77c9b8b4`, sealed 2026-11-18T17:11:50; seeds [42, 1, 7, 123, 2024].
- Recipe unchanged from the locked run (sota_supervised_v1): fixed seed-42 development split, MLP 512-256-96 + HistGB 450 on 110 features, mean of probabilities, θ chosen on development-validation.
- Disclosure: this test split was evaluated once before for this recipe (seed 42) and for the V4 baselines; nothing was changed or selected here, only the training seed.

- Seed-42 retrain vs the locked models: exact: the seed-42 retrain reproduces the locked models (θ 0.38876 vs locked 0.38876).

## Test results (mean ± SD over seeds)

| Model | θ rule | F1 | SD | min–max | Precision | Recall | MCC | PR-AUC | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| ENSEMBLE | dev_val_theta | **0.9507** | 0.0097 | 0.941–0.964 | 0.9622 | 0.9398 | 0.9378 | 0.9905 | 4.2 | 6.8 |
| ENSEMBLE | fixed_0.5 | **0.9459** | 0.0077 | 0.933–0.951 | 0.9652 | 0.9274 | 0.9319 | 0.9905 | 3.8 | 8.2 |
| ENSEMBLE | locked_theta | **0.9512** | 0.0104 | 0.939–0.964 | 0.9557 | 0.9469 | 0.9381 | 0.9905 | 5.0 | 6.0 |
| MLP_part | fixed_0.5 | **0.9347** | 0.0122 | 0.916–0.946 | 0.9460 | 0.9239 | 0.9174 | 0.9784 | 6.0 | 8.6 |
| HistGB_part | fixed_0.5 | **0.9541** | 0.0000 | 0.954–0.954 | 0.9905 | 0.9204 | 0.9433 | 0.9889 | 1.0 | 9.0 |
| OPS_raw | fixed_0.5 | **0.9565** | 0.0093 | 0.948–0.969 | 0.9611 | 0.9522 | 0.9449 | 0.9819 | 4.4 | 5.4 |
| FCNN_18 | fixed_0.5 | **0.9397** | 0.0038 | 0.936–0.944 | 0.9161 | 0.9646 | 0.9233 | 0.9845 | 10.0 | 4.0 |
| OPS_110 | fixed_0.5 | **0.9579** | 0.0068 | 0.951–0.969 | 0.9693 | 0.9469 | 0.9468 | 0.9919 | 3.4 | 6.0 |
| HistGB_110 | fixed_0.5 | **0.9585** | 0.0000 | 0.959–0.959 | 1.0000 | 0.9204 | 0.9491 | 0.9902 | 0.0 | 9.0 |

Seed-bagged ensemble (secondary): F1 0.9498, MCC 0.9374, FP 2, FN 9 at θ 0.4955.
Original locked one-shot (seed 42, reference): F1 0.9643, FP 3, FN 5.

## Paired contrasts on the same test segments (label-stratified bootstrap)

| Ours − baseline | Metric | Ours rule | Δ | 95% CI | seeds ours > baseline | Verdict | Primary |
|---|---|---|---|---|---|---|---|
| ENSEMBLE − OPS_raw | f1 | dev_val_theta | -0.0058 | [-0.0298, +0.0172] | 1/5 | No clear difference | yes |
| ENSEMBLE − OPS_raw | f1 | fixed_0.5 | -0.0106 | [-0.0364, +0.0136] | 1/5 | No clear difference |  |
| ENSEMBLE − FCNN_18 | f1 | dev_val_theta | +0.0110 | [-0.0178, +0.0400] | 3/5 | No clear difference |  |
| ENSEMBLE − FCNN_18 | f1 | fixed_0.5 | +0.0062 | [-0.0227, +0.0361] | 4/5 | No clear difference |  |
| ENSEMBLE − OPS_raw | pr_auc | threshold-free | +0.0086 | [-0.0008, +0.0212] | 5/5 | No clear difference |  |
| ENSEMBLE − FCNN_18 | pr_auc | threshold-free | +0.0060 | [-0.0068, +0.0196] | 5/5 | No clear difference |  |
| ENSEMBLE − OPS_110 | f1 | dev_val_theta | -0.0072 | [-0.0227, +0.0064] | 1/5 | No clear difference |  |
| ENSEMBLE − OPS_110 | f1 | fixed_0.5 | -0.0121 | [-0.0283, +0.0025] | 0/5 | No clear difference |  |
| ENSEMBLE − HistGB_110 | f1 | dev_val_theta | -0.0078 | [-0.0317, +0.0186] | 1/5 | No clear difference |  |
| ENSEMBLE − HistGB_110 | f1 | fixed_0.5 | -0.0127 | [-0.0383, +0.0134] | 0/5 | No clear difference |  |

## Against the published numbers (same split; descriptive, summary statistics only)

| Reference | Its F1 | Ours (mean ± SD) | Difference | Welch p (two-sided) |
|---|---|---|---|---|
| OpsSatNet-base (Sensors 2026, Table 3) | 0.960 ± 0.009 | 0.9507 ± 0.0097 | -0.0093 | 0.156 |
| OpsSatNet-tiny (Sensors 2026, Table 3) | 0.952 ± 0.010 | 0.9507 ± 0.0097 | -0.0013 | 0.843 |
| FCNN (Sci. Data 2025, Table 2) | 0.946 ± nan | 0.9507 ± 0.0097 | +0.0047 | — |

Notes: the locked recipe trains on the 1,275 development-training segments (319 held for early stopping and θ); OpsSatNet and our V4 baselines train on all 1,594 training segments with θ = 0.5. Five seeds on one test split measure run-to-run variation, not variation across missions.
