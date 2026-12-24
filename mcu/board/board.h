/*
 * board.h - NUCLEO-WL55JC1 helpers (bare metal, CPU1 only).
 *
 * Pins (UM2592 Rev 4): LPUART1 TX = PA2, RX = PA3 (AF8) to the STLINK-V3E virtual COM port (SB3/SB5 ON, default);
 * LED1 blue PB15, LED2 green PB9, LED3 red PB11 (active high);
 * MARK_A = PB12 (Arduino D2, CN10 pin 33): wire to STLINK-V3PWR TRIG_IN (TGI) and a logic analyser;
 * MARK_B = PB5 (Arduino D4): second marker for the logic analyser.
 */
#ifndef BOARD_H
#define BOARD_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define BOARD_HCLK_HZ 48000000u

void board_init (void);            /* MSI 48 MHz (range 11), 2 flash wait states, DWT, markers, LEDs, LPUART1 */
uint32_t board_hclk_check (void);  /* HCLK measured as DWT cycles per TIM2 second, for the log */
void mark_a (int on);
void mark_b (int on);
void led (int n, int on);          /* n = 1, 2, 3 */
static inline uint32_t cycles (void) { return *(volatile uint32_t *) 0xE0001004u; }

int uart_getc (uint32_t timeout_ms); /* received byte, or -1 after the timeout */
void uart_putc (char c);
void uart_puts (const char *s);
void uart_u32 (uint32_t v);
void uart_i32 (int32_t v);
void uart_u64 (uint64_t v);
void uart_kv (const char *key, uint32_t v);  /* "key=v " */
void uart_flush (void);

/* MCU states used as baselines */
void sleep_ms (uint32_t ms);       /* Sleep mode (WFI), woken by a TIM2 update interrupt */
void busy_ms (uint32_t ms);        /* Run mode, NOP loop timed with DWT */
void stop2_ms (uint32_t ms);       /* Stop 2, woken by LPTIM1 on LSI; restores 48 MHz on wake-up */

#ifdef __cplusplus
}
#endif
#endif
