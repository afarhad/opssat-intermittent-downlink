/* PC check: reads "id channel cadence n" + n lines "t value", prints id, raw score, decision, comparisons and descriptors. */
#include "histgb_mcu.h"
#include <stdio.h>
int main (void)
{
  static real_t v[HISTGB_MAX_SAMPLES]; static uint16_t t[HISTGB_MAX_SAMPLES];
  unsigned id, ch, cad, n;
  while (scanf ("%u %u %u %u", &id, &ch, &cad, &n) == 4)
    {
      for (unsigned i = 0; i < n; ++i)
        { double d; unsigned s; if (scanf ("%u %lf", &s, &d) != 2) return 1; t[i] = (uint16_t) s; v[i] = (real_t) d; }
      float x[HISTGB_INPUTS]; uint32_t c;
      if (histgb_descriptors (v, t, n, ch, cad, x)) return 2;
      const float raw = histgb_score (x, &c);
      printf ("%u,%.9g,%d,%u", id, raw, histgb_decide (raw), (unsigned) c);
      for (int i = 0; i < HISTGB_INPUTS; ++i) printf (",%.9g", x[i]);
      puts ("");
    }
  return 0;
}
