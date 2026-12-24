# Offline phase

All model selection uses the 1,594 training segments. The 529 official test segments are used only by the packages
marked "official test".

| Package | Purpose | Results in `opssat_study/results/offline_campaigns/` |
|---|---|---|
| `OPS_SAT_FeatureTransfer_V4` | Nested cross-validation of FCNN, OpsSatNet and HistGB on 18 to 110 inputs | `feature_transfer_fc_ops_v4_nested_cv` |
| `OPS_SAT_FeatureTransfer_V4_OfficialTest` | Official test of these baselines, five seeds | `feature_transfer_fc_ops_v4_official_test` |
| `OPS_SAT_FeatureTransfer_V4_Ensemble` | MLP, HistGB and their average under the same folds; input-set ablation | `feature_transfer_v4_mlp_histgb_ensemble` |
| `OPS_SAT_Ensemble_SeedReplication` | Official test of the MLP–HistGB average, five seeds | `ensemble_seed_replication_official_test` |
| `OPS_SAT_HistGB_Study` | **Proposed detector:** 144 configurations, selection rule, official test; other tree ensembles and earlier models | `histgb_study` |
| `OPS_SAT_HistGB_TreesCurve` | Number of trees (Fig. 9) | `histgb_trees_curve` |
| `OPS_SAT_HistGB_MatchedTheta` | Paired test differences with each model at its own threshold (Table 6) | `histgb_matched_theta` |
| `OPS_SAT_AutoGluon_CV` | AutoGluon under the same folds and threshold rule (training data only) | `autogluon_cv` |
| `OPS_SAT_SOTA_RECOVERY` | Original descriptor code and first models, imported by the packages above | `../sota_supervised_v1` |
| `OPS_SAT_FeatureTransfer_V3`, `OPS_SAT_Offline_V5` | Earlier code, kept because unit tests compare the current code with it | – |

## Protocol

- **Folds:** five outer and three inner folds, stratified by channel and class, segment-disjoint. They are not separated
  by time: one observation session holds 51.5% of the training segments and 76% of the training anomalies, so grouped
  folds were not feasible (`cv_feasibility.json`).
- **Calibration:** the channel median, scale and cadence are estimated from the nominal segments of each fitting subset,
  and the descriptors are recomputed for every fold.
- **Threshold:** the F1-optimal value on the pooled inner predictions, applied unchanged to the outer fold.
- **Selection of the final detector:** the configuration with the highest mean outer-fold F1; the rule was fixed before
  the results existed (`hs_core.protocol_document()`, `cv/LOCKED_FINAL.json`).
- **Official test:** models, thresholds and code were hashed (`SEAL.json`) before the test labels were read, and every
  evaluation is logged in `EVALUATIONS.jsonl`.

## History of the official test split

The test split was evaluated in several steps: first for early models (`sota_supervised_v1/OFFICIAL_TEST_ONCE`), then for
the baselines and the default HistGB, the MLP–HistGB average, and finally the selected HistGB with the other tree
ensembles and the earlier models. The selected HistGB was chosen on the training partition only and scored once, but the
test split was not unseen in this work.

## Run

Run the commands in this folder. The launchers use `python/.venv/bin/python`; set `PYTHON=` for another interpreter.

```bash
bash OPS_SAT_HistGB_Study/run_ubuntu.sh --quick                        # unit tests and a short run
bash OPS_SAT_HistGB_Study/run_ubuntu.sh --cv                           # 144 configurations, about 1 h on a CPU
bash OPS_SAT_FeatureTransfer_V4/run_ubuntu.sh --full                   # several hours on a GPU
bash OPS_SAT_FeatureTransfer_V4_OfficialTest/run_ubuntu.sh --full
bash OPS_SAT_FeatureTransfer_V4_Ensemble/run_ubuntu.sh --full
OPS_SAT_AutoGluon_CV/run.sh --full                                     # up to 20 h; separate environment
```

Stored results are not overwritten: completed tasks are skipped, and a sealed test evaluation is not trained again. To
repeat a study from the beginning, move its results folder away first. Checkpoints of the cross-validation and of most
test models are not included, so commands that reload them (such as `--verify`) need a repeated run. The comments refer to
stages of the work ("V3", "V4", "the user's MLP"); the code is unchanged because its hashes are part of the stored
protocols. Only comments in the AutoGluon and matched-threshold packages were edited afterwards.
