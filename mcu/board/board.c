/*
 * board.c - see board.h. Register-level, no HAL. Register names and bit positions: wl55.h.
 * Clock: RM0453 Rev 6, Sect. 3.3.4 (flash wait states, Table 12: 2 WS up to 48 MHz in range 1) and the
 * RCC_CR description (MSIRANGE 1011 = range 11, around 48 MHz; MSIRGSEL = 1 selects MSIRANGE).
 */
#include "board.h"
#include "wl55.h"

static void gpio_out (uint32_t port, unsigned pin)
{
  GPIO_MODER (port) = (GPIO_MODER (port) & ~(3u << (2 * pin))) | (1u << (2 * pin));
  GPIO_OSPEEDR (port) |= 2u << (2 * pin);
  GPIO_BSRR (port) = 1u << (pin + 16);
}

static void clock_48mhz (void)
{
  /* Voltage range 1 is the reset value of PWR_CR1.VOS (RM0453); wait until VOSF = 0. */
  while (PWR_SR2 & (1u << 10)) { }
  /* 1) more wait states first, 2) read back */
  FLASH_ACR = (FLASH_ACR & ~7u) | 2u | (1u << 8) | (1u << 9) | (1u << 10);
  while ((FLASH_ACR & 7u) != 2u) { }
  /* 3) MSI range 11 with MSIRGSEL; MSI must be ready (it is the reset clock, so it is) */
  while (!(RCC_CR & (1u << 1))) { }
  RCC_CR = (RCC_CR & ~(0xFu << 4)) | (0xBu << 4) | (1u << 3);
  while (!(RCC_CR & (1u << 1))) { }
  /* SYSCLK = MSI (SW = 00, reset value), AHB and APB1 prescalers /1 (reset values) */
}

void board_init (void)
{
  clock_48mhz ();
  DEMCR |= 1u << 24;
  DWT_CYCCNT = 0u;
  DWT_CTRL |= 1u;
  RCC_AHB2ENR |= (1u << 0) | (1u << 1) | (1u << 2);
  (void) RCC_AHB2ENR;
  gpio_out (GPIOB_BASE, 12);
  gpio_out (GPIOB_BASE, 5);
  gpio_out (GPIOB_BASE, 15);
  gpio_out (GPIOB_BASE, 9);
  gpio_out (GPIOB_BASE, 11);
  /* LPUART1 on PA2 (TX, AF8), kernel clock PCLK1 = 48 MHz (LPUART1SEL = 00, reset value) */
  RCC_APB1ENR2 |= 1u;
  (void) RCC_APB1ENR2;
  GPIO_MODER (GPIOA_BASE) = (GPIO_MODER (GPIOA_BASE) & ~(3u << 4)) | (2u << 4);
  GPIO_AFRL (GPIOA_BASE) = (GPIO_AFRL (GPIOA_BASE) & ~(0xFu << 8)) | (8u << 8);
  GPIO_MODER (GPIOA_BASE) = (GPIO_MODER (GPIOA_BASE) & ~(3u << 6)) | (2u << 6); /* PA3: RX */
  GPIO_AFRL (GPIOA_BASE) = (GPIO_AFRL (GPIOA_BASE) & ~(0xFu << 12)) | (8u << 12);
  LPUART1_CR1 = 0u;
  LPUART1_BRR = 106667u;  /* 256 * 48 MHz / 115200 (RM0453 LPUART baud-rate formula) */
  LPUART1_CR1 = (1u << 3) | (1u << 2) | (1u << 0);
  /* TIM2: used by sleep_ms and board_hclk_check */
  RCC_APB1ENR1 |= 1u;
  (void) RCC_APB1ENR1;
}

void mark_a (int on) { GPIO_BSRR (GPIOB_BASE) = on ? (1u << 12) : (1u << 28); }
void mark_b (int on) { GPIO_BSRR (GPIOB_BASE) = on ? (1u << 5) : (1u << 21); }
void led (int n, int on)
{
  const unsigned pin = n == 1 ? 15u : n == 2 ? 9u : 11u;
  GPIO_BSRR (GPIOB_BASE) = on ? (1u << pin) : (1u << (pin + 16));
}

int uart_getc (uint32_t timeout_ms)
{
  const uint32_t t0 = cycles (), limit = timeout_ms * (BOARD_HCLK_HZ / 1000u);
  for (;;)
    {
      const uint32_t isr = LPUART1_ISR;
      if (isr & (1u << 5)) return (int) (LPUART1_RDR & 0xFFu);
      if (isr & 0xEu) LPUART1_ICR = 0xEu; /* overrun, noise or framing error: the frame check rejects the segment */
      if ((uint32_t) (cycles () - t0) > limit) return -1;
    }
}
void uart_putc (char c)
{
  while (!(LPUART1_ISR & (1u << 7))) { }
  LPUART1_TDR = (uint8_t) c;
}
void uart_puts (const char *s) { while (*s) { if (*s == '\n') uart_putc ('\r'); uart_putc (*s++); } }
void uart_u64 (uint64_t v)
{
  char b[21]; int i = 20; b[i] = 0;
  do { b[--i] = (char) ('0' + (int) (v % 10u)); v /= 10u; } while (v);
  uart_puts (&b[i]);
}
void uart_u32 (uint32_t v) { uart_u64 (v); }
void uart_i32 (int32_t v) { if (v < 0) { uart_putc ('-'); uart_u64 ((uint64_t) (-(int64_t) v)); } else uart_u64 ((uint64_t) v); }
void uart_kv (const char *key, uint32_t v) { uart_puts (key); uart_putc ('='); uart_u32 (v); uart_putc (' '); }
void uart_flush (void) { while (!(LPUART1_ISR & (1u << 6))) { } }

/* ---- TIM2 one-shot: 1 kHz tick (PSC = 47999), update interrupt after ms ticks ---- */
static volatile uint32_t s_tim2_fired;
void TIM2_IRQHandler (void) { TIM2_SR = 0u; s_tim2_fired = 1u; }
static void tim2_start (uint32_t ms, int irq)
{
  TIM2_CR1 = 0u;
  TIM2_PSC = 47999u;
  TIM2_ARR = ms ? ms : 1u;
  TIM2_CNT = 0u;
  TIM2_CR1 = (1u << 2) | (1u << 3);  /* URS: only overflow raises UIF; OPM: stop at the update */
  TIM2_EGR = 1u;                      /* load PSC/ARR (no UIF because URS = 1) */
  TIM2_SR = 0u;
  s_tim2_fired = 0u;
  TIM2_DIER = irq ? 1u : 0u;
  if (irq) nvic_enable (IRQN_TIM2);
  TIM2_CR1 |= 1u;
}
void sleep_ms (uint32_t ms)
{
  tim2_start (ms, 1);
  SCB_SCR &= ~(1u << 2);  /* Sleep, not deep sleep */
  while (!s_tim2_fired) wfi ();
  TIM2_DIER = 0u;
}
void busy_ms (uint32_t ms)
{
  const uint32_t t0 = cycles (), n = ms * (BOARD_HCLK_HZ / 1000u);
  while ((uint32_t) (cycles () - t0) < n) { __asm volatile ("nop"); }
}
uint32_t board_hclk_check (void)
{
  /* DWT cycles over 1000 TIM2 ticks. TIM2 runs from the same MSI, so this checks the prescaler setup and
   * the DWT, not the absolute MSI accuracy (MSI tolerance: see the STM32WL55 datasheet). */
  tim2_start (1000u, 0);
  const uint32_t t0 = cycles ();
  while (!(TIM2_SR & 1u)) { }
  const uint32_t d = cycles () - t0;
  TIM2_SR = 0u;
  return d;
}

/* ---- Stop 2 with LPTIM1 (LSI 32 kHz) wake-up ----
 * LPTIM registers (LPTIM_TypeDef): ISR 0x00, ICR 0x04, IER 0x08, CFGR 0x0C, CR 0x10, CMP 0x14, ARR 0x18.
 * LPTIM1 is EXTI line 29 (direct line, CPU1 mask EXTI_IMR1 bit 29); RM0453 Table "EXTI lines".
 * UNVERIFIED on hardware: if the board does not wake up, rebuild with -DNO_STOP2 (stop2_ms then sleeps). */
#define LPTIM1_ISR REG32 (LPTIM1_BASE + 0x00u)
#define LPTIM1_ICR REG32 (LPTIM1_BASE + 0x04u)
#define LPTIM1_IER REG32 (LPTIM1_BASE + 0x08u)
#define LPTIM1_CFGR REG32 (LPTIM1_BASE + 0x0Cu)
#define LPTIM1_CR REG32 (LPTIM1_BASE + 0x10u)
#define LPTIM1_ARR REG32 (LPTIM1_BASE + 0x18u)
static volatile uint32_t s_lptim_fired;
void LPTIM1_IRQHandler (void) { LPTIM1_ICR = 0x7Fu; s_lptim_fired = 1u; }
void stop2_ms (uint32_t ms)
{
#ifdef NO_STOP2
  sleep_ms (ms);
#else
  RCC_CSR |= 1u;                       /* LSION */
  while (!(RCC_CSR & 2u)) { }          /* LSIRDY */
  RCC_CCIPR = (RCC_CCIPR & ~(3u << 18)) | (1u << 18);  /* LPTIM1SEL = 01: LSI */
  RCC_APB1ENR1 |= 1u << 31;
  (void) RCC_APB1ENR1;
  uint32_t ticks = ms * 32u;           /* LSI about 32 kHz; the time base is approximate (+/- LSI tolerance) */
  if (ticks > 0xFFFFu) ticks = 0xFFFFu;
  if (ticks < 2u) ticks = 2u;
  LPTIM1_CR = 0u;
  LPTIM1_CFGR = 0u;                    /* internal clock, prescaler /1 */
  LPTIM1_IER = 1u << 1;                /* ARRMIE (IER may be written only while ENABLE = 0) */
  LPTIM1_CR = 1u;                      /* ENABLE */
  LPTIM1_ARR = ticks;
  while (!(LPTIM1_ISR & (1u << 4))) { } /* ARROK */
  LPTIM1_ICR = 0x7Fu;
  EXTI_IMR1 |= 1u << 29;
  nvic_enable (IRQN_LPTIM1);
  s_lptim_fired = 0u;
  PWR_CR1 = (PWR_CR1 & ~7u) | 2u;      /* LPMS = 010: Stop 2 */
  SCB_SCR |= 1u << 2;                  /* SLEEPDEEP */
  LPTIM1_CR = 1u | (1u << 2);          /* CNTSTRT, continuous */
  while (!s_lptim_fired) wfi ();
  SCB_SCR &= ~(1u << 2);
  LPTIM1_CR = 0u;
  /* After Stop 2 the system clock is MSI (STOPWUCK = 0) at the range kept in MSIRANGE when MSIRGSEL = 1
   * (RM0453, RCC_CFGR.STOPWUCK and RCC_CR.MSIRANGE); check that SYSCLK is still MSI. */
  while ((RCC_CFGR >> 2) & 3u) { }
#endif
}
