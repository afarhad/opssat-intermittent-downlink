# Experiment 2: removal rule for configuration (d)

Written before any ablation score was computed. Labels and scores are not used by the rule.

Configuration (c) removes explicit length and duration (R0). Configuration (d) removes R0 and every descriptor that
meets at least one of these conditions:

- **R1, by formula:** a count or a sum over the samples that is not divided by the number of samples, or a quantity
  divided by length or duration.
- **R2, by padding:** the value is set to zero when the segment has fewer samples than the window (4, 8, 16 or 32), so
  the zeros reveal a short segment.
- **R3, by association:** absolute Spearman correlation with the number of samples or with the duration of at least
  0.7, over the 1,594 training segments.

(d) is the main result. (d1) = R0 + R1 and (d2) = R0 + R1 + R2 are reported only to show the intermediate steps.
R0 includes both copies of length (`len`, `n`) and of duration (`duration`, `duration_s`), and `len_weighted`, which is
length multiplied by the sampling interval.

For (a), length (`len`) and duration (`duration`) are given to a logistic regression (standardized inputs, balanced class
weights, scikit-learn defaults) as the simple classifier, and to HistGB with the final settings.

## Removed descriptors (42 of 101; 59 remain)

| Descriptor | Condition | abs. rho, length | abs. rho, duration |
|---|---|---|---|
| `len` | R0+R3 | 1.00 | 0.68 |
| `duration` | R0+R3 | 0.68 | 1.00 |
| `len_weighted` | R0+R3 | 0.68 | 1.00 |
| `gaps_squared` | R1 | 0.26 | 0.51 |
| `var_div_duration` | R1 | 0.21 | 0.14 |
| `var_div_len` | R1 | 0.39 | 0.10 |
| `n_peaks` | R1 | 0.39 | 0.24 |
| `smooth10_n_peaks` | R1 | 0.32 | 0.21 |
| `smooth20_n_peaks` | R1 | 0.27 | 0.32 |
| `diff_peaks` | R1+R3 | 0.70 | 0.45 |
| `diff2_peaks` | R1 | 0.69 | 0.48 |
| `diff_1` | R3 | 0.73 | 0.46 |
| `diff_2` | R3 | 0.80 | 0.53 |
| `diff_3` | R3 | 0.82 | 0.49 |
| `diff_4` | R3 | 0.76 | 0.52 |
| `diff_6` | R3 | 0.78 | 0.51 |
| `diff_7` | R3 | 0.82 | 0.49 |
| `absdiff_0` | R3 | 0.86 | 0.52 |
| `absdiff_2` | R3 | 0.78 | 0.53 |
| `absdiff_5` | R3 | 0.81 | 0.53 |
| `absdiff_6` | R3 | 0.86 | 0.51 |
| `absdiff_7` | R3 | 0.82 | 0.50 |
| `n` | R0+R3 | 1.00 | 0.68 |
| `duration_s` | R0+R3 | 0.68 | 1.00 |
| `autocorr1` | R3 | 0.89 | 0.60 |
| `sign_flip` | R3 | 0.84 | 0.57 |
| `last_mean_4` | R2 | 0.07 | 0.03 |
| `last_std_4` | R2 | 0.58 | 0.51 |
| `first_mean_4` | R2 | 0.08 | 0.01 |
| `first_std_4` | R2 | 0.57 | 0.51 |
| `last_mean_8` | R2 | 0.35 | 0.23 |
| `last_std_8` | R2 | 0.68 | 0.54 |
| `first_mean_8` | R2 | 0.33 | 0.23 |
| `first_std_8` | R2 | 0.68 | 0.54 |
| `last_mean_16` | R2 | 0.53 | 0.33 |
| `last_std_16` | R2 | 0.67 | 0.40 |
| `first_mean_16` | R2 | 0.53 | 0.34 |
| `first_std_16` | R2 | 0.70 | 0.41 |
| `last_mean_32` | R2 | 0.58 | 0.14 |
| `last_std_32` | R2 | 0.03 | 0.31 |
| `first_mean_32` | R2 | 0.58 | 0.15 |
| `first_std_32` | R2 | 0.03 | 0.33 |
