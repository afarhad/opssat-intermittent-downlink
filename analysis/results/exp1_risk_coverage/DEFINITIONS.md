# Experiment 1: definitions (written 2026-12-23, before the results were computed)

Source: decisions logged in `online/results/matrix_v1` (26 runs). No simulation and no classifier run.
All times are summed over the nine channels and given in channel-hours (ch-h).

## Time base

| Symbol | Definition | Value |
|---|---|---|
| T | Active time: for each channel, from its first to its last onboard acquisition | 40.66 ch-h, the same in every run |
| r(t) | Reference label: expert label of the newest segment whose acquisition has ended onboard. It is **not** the instantaneous physical state of the spacecraft. | – |
| T0 | Part of T before the first segment of a channel has ended, so r(t) does not exist | 0.61 ch-h, the same in every run |
| T_A | Part of T during which r(t) is anomalous | same in every run |

## Every instant of T is in exactly one display state

| State | Meaning |
|---|---|
| L | A definitive status label (*nominal* or *anomalous*) is shown |
| N | **No label received yet**: no complete unit of the channel has been classified at the ground so far |
| W | **Label withheld**: a label has been received but is not shown. For the age-aware policies the reason is that it is stale (age above the freshness limit). |

L + N + W = T. T0 always lies inside N. Partial units are classified and logged but never create a label for the display.

## Measures

| Measure | Numerator | Denominator |
|---|---|---|
| Coverage | L | T |
| Abstention rate | N + W, reported separately as N and W | T (abstention = 1 - coverage) |
| Conditional reporting error | Time in L during which the shown label differs from r(t) | L (undefined if L = 0) |
| False-nominal exposure | Time during which *nominal* is shown and r(t) is anomalous | ch-h; also as a share of T |
| False-anomalous exposure | Time during which *anomalous* is shown and r(t) is nominal | ch-h; also as a share of T |
| Anomalous time shown as anomalous | Time during which *anomalous* is shown and r(t) is anomalous | T_A |

Conditional error x L = false-nominal + false-anomalous exposure.
The last measure was added because a policy can reach zero false-nominal exposure simply by showing nothing.

## Policies

| Policy | Shows a label when | Otherwise |
|---|---|---|
| Latest label always shown | A label has been received | *unknown* (N) |
| Freshness-aware | Its age is at most tau | *unknown* (N or W) |
| Freshness- and contact-aware | Its age is at most tau | *unknown* (N), *contact-deferred* or *unexpected silence* (both W) |
| Always-unknown | Never | *unknown*; W counts labels received but never shown |

Label age = current time minus the acquisition time of the last sample of the newest complete unit.
Main setting: tau = 30 min and a contact grace period of 120 s, as published.

## Reference for "withholding alone"

If labels were withheld at random times, independently of their age, until the coverage equals that of the age-aware
policy, the expected conditional error would stay equal to that of the always-shown policy, and the expected
false-nominal exposure would shrink in proportion to coverage. This expected value is calculated, not simulated. The
difference from it is the part of the reduction that comes from using the label age.

## Uncertainty

S1, S2: mean over ten network seeds with 95% Student-t intervals. S0, S3: three seeds with identical outcomes, no interval.
