# HistGB ground station over ns-3.48 and SNS3

The final detector (101 inputs, 300 trees, threshold 0.45) classifies telemetry segments at a simulated ground station.

```
onboard application (orbiter node) -- frames (UDP/IPv4) --> SNS3 feeder link -> gateway -> UDP
   ground station application (gateway user node): reassembly -> 101 descriptors -> HistGB -> reporting policies
```

- **Telemetry units:** each segment of the official test split (529 segments, 78,315 samples, nine channels in parallel)
  is one telemetry unit. It is split into frames of up to 32 samples with a header inspired by the CCSDS Space Packet and
  a CRC-32, kept in an onboard first-in first-out store and sent during expected contact. The layout is not a compliant
  CCSDS implementation.
- **Ground station:** it reads only the received bytes and the contact plan, never labels, benchmark segment identifiers or
  simulator objects. A unit is complete when its last frame and all earlier frames have arrived, and partial when a frame
  of a later unit of the same channel arrives first. Partial units with at least four samples are classified and logged
  but not displayed (`--partialUnits=withhold`).
- **SNS3 has no IP stack on orbiters**, so the frames enter the feeder MAC with the SNS3 address tags that the orbiter
  device would add. No ns-3 or SNS3 source file was modified.
- **Labels** are only in `configs/replay_truth.csv`, which the separate evaluator reads.

Reporting policies, for each channel and with the age of the newest classified evidence:

| Policy | Display |
|---|---|
| Anomaly-only | last label, also when it is stale |
| Freshness-only | label for at most τ = 30 min, then *unknown* |
| Contact-aware | as freshness-only, but a missing label is *contact-deferred* outside contact and *unexpected silence* when contact has been expected for at least 120 s |

## Files

| Path | Contents |
|---|---|
| `src/histgb_model.hpp` | tree evaluation; reproduces the scikit-learn scores exactly for identical inputs |
| `src/segment_frame.hpp`, `src/ground_station_core.hpp`, `src/contact_plan.hpp` | frames, reassembly and policies, contact plan |
| `../ns3_online/src/feature_builder.hpp` | the descriptors in C++ |
| `src/export_histgb_bundle.py`, `src/prepare_segment_replay.py` | write `bundle/`, `golden/` and `configs/` |
| `src/run_matrix.py`, `src/analyze_run.py`, `src/aggregate_matrix.py` | run the scenarios and evaluate the logs |
| `tests/` | unit tests and C++/Python parity on all 2,123 segments |
| `../../simulation/scratch/` | the ground-station and contact-planning programs for ns-3 |

## Logs of one run (`online/results/*/<scenario>/seed_xx/`)

| File | Contents |
|---|---|
| `run_parameters.csv`, `run_summary.csv` | settings and counters |
| `spacecraft_frames.csv` | every frame stored and sent onboard |
| `ground_frames_rx.csv` | every frame received at the ground station |
| `ground_unit_decisions.csv`, `ground_unit_features.csv` | outcome, score and descriptors of every unit |
| `ground_reporting_transitions.csv` | changes of the displayed state |
| `spacecraft_control_events.csv` | contact and outage events |
| `log_warning` | warnings of SNS3, including the internal queue overflows discussed in the paper |
| `eval_units.csv`, `eval_summary.json` | output of the evaluator |

## Known differences

In 15 of the 2,123 segments, one descriptor computed in C++ (a peak count after smoothing) differs from the published
benchmark value because of rounding. Individual scores change by up to 0.11, and no decision changes.
