/* HistGB telemetry anomaly detector for a microcontroller: plain C, no dynamic memory, no floating-point unit needed.
 * Same 101 descriptors and the same 300 trees as online/ns3_histgb. Default: single precision.
 * Compile with -DHISTGB_DOUBLE for the double-precision reference. */
#ifndef HISTGB_MCU_H
#define HISTGB_MCU_H
#include <stdint.h>

#define HISTGB_INPUTS 101
#define HISTGB_MAX_SAMPLES 1040 /* longest OPSSAT-AD segment */

#ifdef HISTGB_DOUBLE
typedef double real_t;
#else
typedef float real_t;
#endif

/* Descriptors of one complete segment.
 * v: sample values, t: acquisition times in whole seconds from the first sample (strictly increasing), n: number of samples,
 * channel: 0..8 (order of channel_calibration.csv), cadence_s: nominal sampling interval of the segment.
 * Returns 0, or -1 if the input is invalid. */
int histgb_descriptors (const real_t *v, const uint16_t *t, unsigned n, unsigned channel, unsigned cadence_s,
                        float x[HISTGB_INPUTS]);

/* Raw score (log-odds) of the 300 trees. comparisons may be 0. */
float histgb_score (const float x[HISTGB_INPUTS], uint32_t *comparisons);

/* 1 = anomalous: probability >= 0.45, tested on the raw score, so no exponential is needed. */
int histgb_decide (float raw);

uint32_t histgb_model_bytes (void);
uint32_t histgb_work_bytes (void);
#endif
