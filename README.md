# Spacecraft anomaly detection and age-aware ground monitoring over intermittent downlinks

Code, simulation logs and results of the paper *Lightweight Spacecraft Anomaly Detection and Age-Aware Ground Monitoring over
Intermittent Downlinks*.

A histogram gradient boosting (HistGB) detector is selected and tested on the OPSSAT-AD benchmark (offline phase). The
fixed detector then runs in C++ at a simulated ground station behind an intermittent satellite link in ns-3.48 with SNS3
(online phase, 56 simulations).

## Main results

**Detector on the official test split (529 segments):** F1 0.969, precision 0.973, recall 0.965, PR-AUC 0.992.

**Ground station behind the simulated link:** packet loss hardly changes F1 on the segments that arrive complete, but fewer
segments arrive complete, so many anomalies are missed.

| Packet error probability | Segments received complete | F1 on complete segments | Recall over all anomalies |
|---|---|---|---|
| 0 (clear link) | 99.8% | 0.969 | 0.965 |
| 0.05 | 79.1% | 0.968 | 0.657 |
| 0.10 | 65.9% | 0.975 | 0.497 |
| 0.2 | 47.4% | 0.975 | 0.304 |
| 0.5 | 18.9% | 0.970 | 0.085 |

**Status display with a freshness limit of 30 min:** the share of displayed labels that are wrong falls from 28–37% to
13–17%, but a label is shown for only 7–20% of the time instead of 70–80%.

**Microcontroller (Cortex-M4, 48 MHz):** all 2,123 decisions equal those of the Python model; median 57 ms and at most 812 ms per
segment, 62 KB flash, 36 KB RAM (double precision).

## Contents

| Folder | Contents |
|---|---|
| `datasets/` | OPSSAT-AD v2, unmodified, with its MIT license (© KP Labs; Zenodo, doi:10.5281/zenodo.15108715) |
| `offline/` | Cross-validation, model selection, official-test evaluation, and their results ([README](offline/README.md)) |
| `online/ns3_histgb/` | C++ detector, telemetry frames, ground station, runner and evaluator ([README](online/ns3_histgb/README.md)) |
| `online/results/` | Raw logs of all 56 simulations: `matrix_v1` (S0–S3), `matrix_extra` (S4–S6); `geometry_v1` (ground track) |
| `mcu/` | The detector in C for an STM32WL55 microcontroller, PC and board tests, measured results ([README](mcu/README.md)) |
| `simulation/` | The two ns-3 programs and `setup_ns3.sh`, which downloads and builds ns-3.48 and SNS3 |
| `analysis/` | Risk–coverage, length-ablation, elevation, cost and grace-period analyses; result tables; independent recomputation |
| `figures/` | Scripts and source data of the remaining figures |

Scenario names in the folders and in the paper:

| Paper | Folder | Condition | Seeds |
|---|---|---|---|
| S0 | `matrix_v1/S0` | clear link | 3 |
| S1 | `matrix_v1/S1` | packet error probability (PER) 0.2 | 10 |
| S2 | `matrix_v1/S2` | PER 0.5 | 10 |
| S3 | `matrix_v1/S3` | transmitter outage during the third pass | 3 |
| S4 | `matrix_extra/PER005` | PER 0.05 | 10 |
| S5 | `matrix_extra/PER010` | PER 0.10 | 10 |
| S6 | `matrix_extra/EL05_PER020` | PER 0.2, minimum elevation 5° instead of 1° | 10 |

## Setup

Linux and Python 3.12. The scripts expect the environment in `python/.venv`:

```bash
python3.12 -m venv python/.venv
python/.venv/bin/pip install -r python/requirements.txt
```

AutoGluon needs its own environment; see `offline/OPS_SAT_AutoGluon_CV/requirements.txt`. The simulator is needed only
to repeat the simulations, not to check the results.

## Check the results

```bash
bash verify.sh
```

This recomputes the online results from the raw logs with code that is independent of the evaluator, checks the offline
values against the stored predictions, tests the C++ detector against scikit-learn on all 2,123 segments, checks every
descriptor definition of Appendix A, runs the microcontroller code on the PC and repeats the analyses. It takes about a minute and needs no simulator or GPU.

## Repeat the simulations

```bash
bash simulation/setup_ns3.sh                 # downloads ns-3.48 and SNS3 (about 6 GB), builds the two programs
bash online/ns3_histgb/run.sh --smoke        # short test, four scenarios
bash online/ns3_histgb/run.sh --full 8       # S0-S3 into online/results/matrix_repeat, 8 in parallel, about 1 h per run
python/.venv/bin/python analysis/scripts/run_extra_matrix.py --batch per el05 --jobs 8     # S4-S6; skips stored runs
```

## Microcontroller test

`mcu/logs/` holds the results measured on a NUCLEO-WL55JC1 board. `verify.sh` checks them and compiles the same detector code
for the PC. Repeating the measurement needs the board and an Arm compiler; see [mcu/README.md](mcu/README.md).

## What is not included

- Checkpoints of the cross-validation runs and of the baselines (about 3 GB). Their predictions and metrics are
  included, and the training code recreates them. The final HistGB (`LOCKED_seed42.joblib`, and
  `online/ns3_histgb/bundle/` for C++) and the seed-42 models needed for the cost measurement are included.
- ns-3 and SNS3, which `simulation/setup_ns3.sh` downloads at the commits used in the paper.

## Licenses

The code and the results of this repository are released under the GNU General Public License, version 3 ([LICENSE](LICENSE)).
The parts below keep their own terms:

- Data set: MIT license of KP Labs (`datasets/OPSSAT-AD-v2/original/LICENSE`).
- Coastline in `figures/map_data/`: Natural Earth, public domain.
- ns-3 (GPL-2.0) and SNS3 (states GPLv3) are not included; `simulation/setup_ns3.sh` downloads them.
