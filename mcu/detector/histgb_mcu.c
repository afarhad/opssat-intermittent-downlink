/* See histgb_mcu.h. The descriptor order and definitions follow online/ns3_online/src/feature_builder.hpp. Differences that
 * do not change the definitions: positions between samples use integer arithmetic where possible, the spectrum uses a 128-point
 * FFT instead of a direct sum, and sorting compares the bit patterns of the numbers.
 *
 * Why the double build keeps the order of operations of feature_builder.hpp: some splits of the frozen model separate values
 * that are zero except for rounding noise (for example a mean jump of -2.4e-20 against 0). Only the same operations in the
 * same precision reproduce that noise. The float build does not; tools/check_pc.py counts the changed decisions. */
#include "histgb_mcu.h"
#include "histgb_model.h"
#include <math.h>
#include <string.h>

#ifdef HISTGB_DOUBLE
typedef int64_t key_t_;
#define KEY_SHIFT 63
#define KEY_MASK INT64_MAX
#define SQRT sqrt
#define LOG1P log1p
#define FABS fabs
#else
typedef int32_t key_t_;
#define KEY_SHIFT 31
#define KEY_MASK INT32_MAX
#define SQRT sqrtf
#define LOG1P log1pf
#define FABS fabsf
#endif
#define R(c) ((real_t) (c))
/* Sums use double precision in both builds: this costs little time and avoids the rounding error of long float sums. */
typedef double sum_t;

static real_t s_z[HISTGB_MAX_SAMPLES], s_a[HISTGB_MAX_SAMPLES], s_b[HISTGB_MAX_SAMPLES];

/* Order-preserving integer of a number (never NaN, never -0 where equality matters). */
static inline key_t_ key (real_t x)
{
  key_t_ k;
  memcpy (&k, &x, sizeof k);
  return k ^ ((k >> KEY_SHIFT) & KEY_MASK);
}
static inline real_t unkey (key_t_ k)
{
  real_t x;
  k ^= (k >> KEY_SHIFT) & KEY_MASK;
  memcpy (&x, &k, sizeof x);
  return x;
}

static void sort (real_t *x, unsigned n) /* Shell sort: in place, no recursion */
{
  static const uint16_t gaps[] = { 701, 301, 132, 57, 23, 10, 4, 1 };
  for (unsigned g = 0; g < sizeof gaps / sizeof gaps[0]; ++g)
    {
      const unsigned h = gaps[g];
      for (unsigned i = h; i < n; ++i)
        {
          const real_t e = x[i];
          const key_t_ k = key (e);
          unsigned j = i;
          for (; j >= h && key (x[j - h]) > k; j -= h) x[j] = x[j - h];
          x[j] = e;
        }
    }
}

static real_t mean (const real_t *x, unsigned n)
{
  if (!n) return 0;
  sum_t s = 0;
  for (unsigned i = 0; i < n; ++i) s += x[i];
  return (real_t) (s / n);
}
static real_t variance (const real_t *x, unsigned n)
{
  if (!n) return 0;
  const real_t m = mean (x, n);
  sum_t s = 0;
  for (unsigned i = 0; i < n; ++i) { const real_t d = x[i] - m; s += d * d; }
  return (real_t) (s / n);
}
static real_t range (const real_t *x, unsigned n)
{
  if (!n) return 0;
  real_t lo = x[0], hi = x[0];
  for (unsigned i = 1; i < n; ++i)
    {
      if (key (x[i]) < key (lo)) lo = x[i];
      if (key (x[i]) > key (hi)) hi = x[i];
    }
  return hi - lo;
}
/* Percentile twentieths/20 of a sorted array, linear interpolation. */
static real_t quantile (const real_t *sorted, unsigned n, unsigned twentieths)
{
#ifdef HISTGB_DOUBLE
  static const double q[20] = { 0, .05, 0, 0, 0, .25, 0, 0, 0, 0, .5, 0, 0, 0, 0, .75, 0, 0, 0, .95 };
  const double at = q[twentieths] * (n - 1), lo_d = floor (at);
  const unsigned i = (unsigned) lo_d, j = (unsigned) ceil (at);
  return sorted[i] + (sorted[j] - sorted[i]) * (at - lo_d);
#else
  const unsigned p = twentieths * (n - 1), lo = p / 20u, rest = p % 20u;
  return rest ? sorted[lo] + (sorted[lo + 1] - sorted[lo]) * (R (rest) / R (20)) : sorted[lo];
#endif
}
static unsigned diff (const real_t *x, unsigned n, real_t *out) /* out may be x */
{
  for (unsigned i = 1; i < n; ++i) out[i - 1] = x[i] - x[i - 1];
  return n > 1 ? n - 1 : 0;
}
/* Peaks with a prominence of at least 10% of the range (scipy.signal.find_peaks). */
static unsigned peaks (const real_t *x, unsigned n)
{
  if (n < 3) return 0;
  const real_t required = R (0.1) * range (x, n);
  unsigned count = 0;
  for (unsigned i = 1; i + 1 < n; ++i)
    {
      const key_t_ top = key (x[i]);
      if (top <= key (x[i - 1])) continue;
      unsigned end = i;
      while (end + 1 < n && key (x[end + 1]) == top) ++end;
      if (end + 1 == n || key (x[end + 1]) > top) { i = end; continue; }
      key_t_ left = top, right = top;
      for (unsigned j = i; j-- > 0;) { const key_t_ k = key (x[j]); if (k > top) break; if (k < left) left = k; }
      for (unsigned j = end + 1; j < n; ++j) { const key_t_ k = key (x[j]); if (k > top) break; if (k < right) right = k; }
      if (x[i] - unkey (left > right ? left : right) >= required) ++count;
      i = end;
    }
  return count;
}
/* Moving average like numpy.convolve(x, ones(w)/w, "same"); returns the output length max(n, w). */
static unsigned smooth (const real_t *x, unsigned n, unsigned w, real_t *out)
{
  const unsigned size = n > w ? n : w, start = ((n < w ? n : w) - 1) / 2;
  for (unsigned i = 0; i < size; ++i)
    {
      const unsigned full = i + start;
      sum_t s = 0;
      for (unsigned j = 0; j < w; ++j)
        if (full >= j && full - j < n) s += x[full - j] / R (w);
      out[i] = (real_t) s;
    }
  return size;
}
/* Mean, SD, MAD, P5, P25, median, P75, P95. Overwrites a. */
static real_t s_median, s_sd; /* median and SD of the last call, in working precision */
static float *moments (real_t *a, unsigned n, float *o)
{
  if (!n) { for (int i = 0; i < 8; ++i) *o++ = 0; return o; }
  o[0] = (float) mean (a, n);
  s_sd = SQRT (variance (a, n));
  o[1] = (float) s_sd;
  sort (a, n);
  const real_t med = quantile (a, n, 10);
  o[3] = (float) quantile (a, n, 1);
  o[4] = (float) quantile (a, n, 5);
  s_median = med;
  o[5] = (float) med;
  o[6] = (float) quantile (a, n, 15);
  o[7] = (float) quantile (a, n, 19);
  for (unsigned i = 0; i < n; ++i) a[i] = FABS (a[i] - med);
  sort (a, n);
  o[2] = (float) quantile (a, n, 10);
  return o + 8;
}
static float share_above (const real_t *x, unsigned n, real_t limit)
{
  unsigned k = 0;
  for (unsigned i = 0; i < n; ++i) k += key (x[i]) > key (limit);
  return n ? (float) (R (k) / R (n)) : 0.0f;
}

static void fft128 (real_t *re, real_t *im)
{
  for (unsigned i = 1, j = 0; i < 128; ++i)
    {
      unsigned bit = 64;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { real_t s = re[i]; re[i] = re[j]; re[j] = s; s = im[i]; im[i] = im[j]; im[j] = s; }
    }
  for (unsigned len = 2; len <= 128; len <<= 1)
    for (unsigned k = 0; k < len / 2; ++k)
      {
        const real_t c = (real_t) histgb_cos[k * (128 / len)], s = (real_t) histgb_sin[k * (128 / len)];
        for (unsigned i = k; i < 128; i += len)
          {
            const unsigned j = i + len / 2;
            const real_t xr = re[j] * c + im[j] * s, xi = im[j] * c - re[j] * s;
            re[j] = re[i] - xr; im[j] = im[i] - xi;
            re[i] += xr; im[i] += xi;
          }
      }
}

int histgb_descriptors (const real_t *v, const uint16_t *t, unsigned n, unsigned ch, unsigned cadence_s, float x[HISTGB_INPUTS])
{
  if (!n || n > HISTGB_MAX_SAMPLES || ch >= 9 || t[0] != 0) return -1;
  for (unsigned i = 1; i < n; ++i) if (t[i] <= t[i - 1]) return -1;
  float *o = x;
  real_t *z = s_z, *a = s_a, *b = s_b;

  /* ---- 18 benchmark statistics, on the sample values ---- */
  const real_t mv = mean (v, n), var = variance (v, n), sd = SQRT (var);
  sum_t m3 = 0, m4 = 0;
  if (sd > 0)
    {
      for (unsigned i = 0; i < n; ++i) { const real_t e = (v[i] - mv) / sd, e2 = e * e; m3 += e2 * e; m4 += e2 * e * e; }
      m3 /= n; m4 = m4 / n - 3;
    }
  const unsigned duration = t[n - 1];
  uint32_t gaps2 = 0;
  for (unsigned i = 1; i < n; ++i) { const uint32_t g = (uint32_t) (t[i] - t[i - 1]); gaps2 += g * g; }
  *o++ = (float) mv; *o++ = (float) var; *o++ = (float) sd; *o++ = (float) m3; *o++ = (float) m4;
  *o++ = (float) n; *o++ = (float) duration; *o++ = (float) (n * cadence_s); *o++ = (float) gaps2;
  *o++ = duration ? (float) (var / R (duration)) : 0.0f; *o++ = (float) (var / R (n));
  for (unsigned i = 0; i < n; ++i) a[i] = v[i] + R (0); /* turns -0 into +0 */
  *o++ = (float) peaks (a, n);
  *o++ = (float) peaks (b, smooth (a, n, 10, b));
  *o++ = (float) peaks (b, smooth (a, n, 20, b));
  unsigned m = diff (a, n, a);
  const float p1 = (float) peaks (a, m), v1 = (float) variance (a, m);
  m = diff (a, m, a);
  *o++ = p1; *o++ = (float) peaks (a, m); *o++ = v1; *o++ = (float) variance (a, m);

  /* ---- 83 engineered descriptors, on the values standardised with the channel constants ---- */
  const real_t med = (real_t) histgb_calibration[ch][0], scale = (real_t) histgb_calibration[ch][1];
  const real_t cadence = (real_t) histgb_calibration[ch][2], floor_dt = cadence * R (0.05);
  for (unsigned i = 0; i < n; ++i)
    {
      real_t e = (v[i] - med) / scale;
      z[i] = e > R (50) ? R (50) : e < R (-50) ? R (-50) : e;
    }
  memcpy (a, z, n * sizeof *a);
  o = moments (a, n, o);
  const real_t z_median = s_median, z_sd = s_sd;
  for (unsigned i = 0; i < n; ++i) a[i] = FABS (z[i]);
  const float nonzero = share_above (a, n, R (1e-3));
  o = moments (a, n, o);
  const unsigned d = diff (z, n, a);
  o = moments (a, d, o);
  diff (z, n, a);
  for (unsigned i = 0; i < d; ++i) a[i] = FABS (a[i]);
  const float j1 = share_above (a, d, 1), j2 = share_above (a, d, 2), j4 = share_above (a, d, 4);
  o = moments (a, d, o);
  diff (z, n, a);
  for (unsigned i = 0; i < d; ++i)
    {
      const real_t dt = R (t[i + 1] - t[i]);
      a[i] = a[i] / (dt > floor_dt ? dt : floor_dt) * cadence;
    }
  o = moments (a, d, o);
  unsigned last = 0, g2 = 0, g5 = 0, g10 = 0;
  real_t log_gap = 0;
  for (unsigned i = 0; i < d; ++i)
    {
      const unsigned g = (unsigned) (t[i + 1] - t[i]), c = (unsigned) histgb_calibration[ch][2];
      if (g != last) { log_gap = LOG1P (R (g) / cadence); last = g; }
      a[i] = log_gap;
      g2 += g > 2 * c; g5 += g > 5 * c; g10 += g > 10 * c;
    }
  o = moments (a, d, o);
  const real_t z_range = range (z, n);
  *o++ = (float) z_range; *o++ = (float) n; *o++ = (float) duration; *o++ = nonzero;
  unsigned zero = 0;
  for (unsigned i = 0; i < n; ++i) zero += FABS (v[i]) < R (1e-10);
  *o++ = (float) (R (zero) / R (n));
  *o++ = j1; *o++ = j2; *o++ = j4;
  *o++ = d ? (float) (R (g2) / R (d)) : 0.0f; *o++ = d ? (float) (R (g5) / R (d)) : 0.0f; *o++ = d ? (float) (R (g10) / R (d)) : 0.0f;
  if (d)
    {
      const real_t zm = mean (z, n);
      sum_t num = 0, den = 1e-8;
      unsigned flips = 0;
      real_t prev = z[0] - zm;
      int neg = key (z[0]) < key (z_median);
      den += prev * prev;
      for (unsigned i = 1; i < n; ++i)
        {
          const real_t e = z[i] - zm;
          const int now = key (z[i]) < key (z_median);
          den += e * e; num += prev * e; flips += now != neg;
          prev = e; neg = now;
        }
      *o++ = (float) (num / den); *o++ = (float) (R (flips) / R (d));
    }
  else { *o++ = 0; *o++ = 0; }
  for (unsigned r = 4; r <= 32; r <<= 1)
    if (n >= r)
      {
        *o++ = (float) mean (z + n - r, r); *o++ = (float) SQRT (variance (z + n - r, r));
        *o++ = (float) mean (z, r); *o++ = (float) SQRT (variance (z, r));
      }
    else for (int k = 0; k < 4; ++k) *o++ = 0;
  for (unsigned i = 0; i < 128; ++i)
    {
      const unsigned p = i * (n - 1), lo = p / 127u, rest = p % 127u;
      a[i] = rest ? z[lo] + (z[lo + 1] - z[lo]) * (R (rest) / R (127)) : z[lo];
      b[i] = 0;
    }
  const real_t am = mean (a, 128);
  for (unsigned i = 0; i < 128; ++i) a[i] -= am;
  fft128 (a, b);
  static const uint8_t band[5] = { 1, 4, 12, 32, 65 };
  sum_t power[4], total = (sum_t) (a[0] * a[0] + b[0] * b[0]);
  for (unsigned k = 0; k < 4; ++k)
    {
      power[k] = 0;
      for (unsigned i = band[k]; i < band[k + 1]; ++i) power[k] += a[i] * a[i] + b[i] * b[i];
      total += power[k];
    }
  if (total < 1e-9) total = 1e-9;
  for (unsigned k = 0; k < 4; ++k) *o++ = (float) (power[k] / total);
  *o++ = (float) (z_range / (z_sd + R (0.1)));
  diff (z, n, a);
  const unsigned dd = diff (a, d, a);
  for (unsigned i = 0; i < dd; ++i) a[i] = FABS (a[i]);
  *o++ = share_above (a, dd, 2);

  for (int i = 0; i < HISTGB_INPUTS; ++i)
    if (!isfinite (x[i])) x[i] = 0; else if (x[i] > 1e7f) x[i] = 1e7f; else if (x[i] < -1e7f) x[i] = -1e7f;
  return o - x == HISTGB_INPUTS ? 0 : -1;
}

float histgb_score (const float x[HISTGB_INPUTS], uint32_t *comparisons)
{
  /* Integer keys make every split an integer comparison; the thresholds are stored as keys. */
  int32_t k[HISTGB_INPUTS];
  for (int i = 0; i < HISTGB_INPUTS; ++i)
    {
      const float f = x[i] + 0.0f;
      memcpy (&k[i], &f, 4);
      k[i] ^= (k[i] >> 31) & INT32_MAX;
    }
  float sum = 0;
  uint32_t used = 0;
  for (unsigned t = 0; t < HISTGB_TREES; ++t)
    {
      const unsigned base = t * HISTGB_SPLITS;
      int node = 0;
      do
        {
          const unsigned i = base + (unsigned) node;
          node = histgb_child[i][k[histgb_input[i]] > histgb_threshold_key[i]];
          ++used;
        }
      while (node >= 0);
      sum += histgb_leaf[t * (HISTGB_SPLITS + 1) + (unsigned) (-1 - node)];
    }
  if (comparisons) *comparisons = used;
  return sum;
}
int histgb_decide (float raw) { return raw >= HISTGB_RAW_THRESHOLD; }
uint32_t histgb_model_bytes (void)
{
  return sizeof histgb_threshold_key + sizeof histgb_input + sizeof histgb_child + sizeof histgb_leaf
         + sizeof histgb_calibration + sizeof histgb_cos + sizeof histgb_sin;
}
uint32_t histgb_work_bytes (void) { return sizeof s_z + sizeof s_a + sizeof s_b; }
