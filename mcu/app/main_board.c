/* HistGB detector on the NUCLEO-WL55JC1 (Cortex-M4, 48 MHz, no operating system). The radio is never switched on.
 *
 * The PC sends one segment at a time over the USB serial port; the board computes the 101 descriptors and the score and
 * returns the result with the cycle counts. Only the computation is timed, not the serial transfer.
 *
 * PC -> board (little endian): 'S' 'G', index u16, channel u8, cadence u8, n u16, n x u16 time in s, n x value (float or
 *   double, as the firmware), CRC-32 of everything before it. n = 0 asks for the information line.
 * board -> PC: "S index n raw_bits decision comparisons descriptor_cycles score_cycles descriptor_crc *check"
 *   or "E index reason". check = sum of the characters before " *", modulo 65536.
 */
#include "board.h"
#include "histgb_mcu.h"
#include <string.h>
#ifdef HISTGB_DOUBLE
#define PRECISION "double"
#else
#define PRECISION "float"
#endif
#define PAINT 0xA5A5A5A5u
extern uint32_t _ebss, _estack;
static real_t s_v[HISTGB_MAX_SAMPLES];
static uint16_t s_t[HISTGB_MAX_SAMPLES];

static uint32_t crc32 (uint32_t c, const void *data, uint32_t n)
{
  static const uint32_t tab[16] = { 0x00000000, 0x1db71064, 0x3b6e20c8, 0x26d930ac, 0x76dc4190, 0x6b6b51f4, 0x4db26158,
    0x5005713c, 0xedb88320, 0xf00f9344, 0xd6d6a3e8, 0xcb61b38c, 0x9b64c2b0, 0x86d3d2d4, 0xa00ae278, 0xbdbdf21c };
  const uint8_t *p = data;
  c = ~c;
  while (n--) { c ^= *p++; c = (c >> 4) ^ tab[c & 15u]; c = (c >> 4) ^ tab[c & 15u]; }
  return ~c;
}
static int receive (void *to, uint32_t n)
{
  uint8_t *p = to;
  while (n--) { const int c = uart_getc (100u); if (c < 0) return -1; *p++ = (uint8_t) c; }
  return 0;
}
static uint32_t s_check;
static void text (const char *s) { while (*s) { s_check += (uint8_t) *s; uart_putc (*s++); } }
static void number (uint32_t v)
{
  char b[12]; int i = 11; b[i] = 0;
  do { b[--i] = (char) ('0' + v % 10u); v /= 10u; } while (v);
  text (" "); text (&b[i]);
}
static void end_line (void) { const uint32_t c = s_check & 0xFFFFu; uart_puts (" *"); uart_u32 (c); uart_puts ("\n"); uart_flush (); s_check = 0; }
static void error (uint32_t index, const char *why) { text ("E"); number (index); text (" "); text (why); end_line (); }

int main (void)
{
  uint32_t sp; __asm volatile ("mov %0, sp" : "=r" (sp));
  for (volatile uint32_t *p = &_ebss; (uint32_t) p < sp - 64u; ++p) *p = PAINT;
  board_init ();
  uart_puts ("\nHistGB detector on STM32WL55, precision=" PRECISION "\nREADY\n"); uart_flush ();
  for (;;)
    {
      if (uart_getc (1000u) != 'S' || uart_getc (100u) != 'G') continue;
      struct { uint16_t index; uint8_t channel, cadence; uint16_t n; } h;
      uint32_t crc, sent;
      if (receive (&h, 6u) || h.n > HISTGB_MAX_SAMPLES) { error (0u, "header"); continue; }
      if (receive (s_t, h.n * 2u) || receive (s_v, h.n * (uint32_t) sizeof (real_t)) || receive (&sent, 4u)) { error (h.index, "short"); continue; }
      crc = crc32 (0u, "SG", 2u); crc = crc32 (crc, &h, 6u); crc = crc32 (crc, s_t, h.n * 2u); crc = crc32 (crc, s_v, h.n * (uint32_t) sizeof (real_t));
      if (crc != sent) { error (h.index, "crc"); continue; }
      if (!h.n)
        {
          const uint32_t *q = &_ebss; while (q < &_estack && *q == PAINT) ++q;
          text ("I " PRECISION); number (BOARD_HCLK_HZ); number (histgb_model_bytes ()); number (histgb_work_bytes ());
          number (sizeof s_v + sizeof s_t); number ((uint32_t) ((uintptr_t) &_estack - (uintptr_t) q)); end_line ();
          continue;
        }
      led (1, 1);
      static float x[HISTGB_INPUTS];
      uint32_t comparisons = 0, bits;
      const uint32_t t0 = cycles ();
      const int bad = histgb_descriptors (s_v, s_t, h.n, h.channel, h.cadence, x);
      const uint32_t t1 = cycles ();
      const float raw = histgb_score (x, &comparisons);
      const int anomalous = histgb_decide (raw);
      const uint32_t t2 = cycles ();
      led (1, 0);
      if (bad) { error (h.index, "input"); continue; }
      led (3, anomalous); led (2, !anomalous);
      memcpy (&bits, &raw, 4);
      text ("S"); number (h.index); number (h.n); number (bits); number ((uint32_t) anomalous); number (comparisons);
      number (t1 - t0); number (t2 - t1); number (crc32 (0u, x, sizeof x)); end_line ();
    }
}
