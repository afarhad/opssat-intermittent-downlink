/*
 * wl55.h - minimal STM32WL55JC (CPU1, Cortex-M4) register map.
 * No HAL and no CMSIS headers are needed.
 *
 * Every base address, offset and bit position below was checked against the ST CMSIS device header
 * stm32wl55xx.h (STM32CubeWL, Apache-2.0) and against RM0453 Rev 6 where noted. The header itself is not
 * copied into this repository.
 */
#ifndef WL55_H
#define WL55_H
#include <stdint.h>

#define REG32(a) (*(volatile uint32_t *) (a))

/* bases (stm32wl55xx.h: PERIPH_BASE 0x40000000, AHB2 +0x08000000, AHB3 +0x18000000, APB3 +0x18010000) */
#define TIM2_BASE 0x40000000u
#define LPTIM1_BASE 0x40007C00u
#define LPUART1_BASE 0x40008000u
#define GPIOA_BASE 0x48000000u
#define GPIOB_BASE 0x48000400u
#define GPIOC_BASE 0x48000800u
#define RCC_BASE 0x58000000u
#define PWR_BASE 0x58000400u
#define EXTI_BASE 0x58000800u
#define FLASH_REG_BASE 0x58004000u
#define SUBGHZSPI_BASE 0x58010000u

/* RCC (offsets from the RCC_TypeDef layout) */
#define RCC_CR REG32 (RCC_BASE + 0x00u)       /* MSION b0, MSIRDY b1, MSIRGSEL b3, MSIRANGE b7:4 */
#define RCC_CFGR REG32 (RCC_BASE + 0x08u)     /* SW b1:0, SWS b3:2, HPRE b7:4, PPRE1 b10:8 */
#define RCC_AHB2ENR REG32 (RCC_BASE + 0x4Cu)  /* GPIOAEN b0, GPIOBEN b1, GPIOCEN b2 */
#define RCC_APB1ENR1 REG32 (RCC_BASE + 0x58u) /* TIM2EN b0, LPTIM1EN b31 */
#define RCC_APB1ENR2 REG32 (RCC_BASE + 0x5Cu) /* LPUART1EN b0 */
#define RCC_APB3ENR REG32 (RCC_BASE + 0x64u)  /* SUBGHZSPIEN b0 */
#define RCC_CCIPR REG32 (RCC_BASE + 0x88u)    /* LPUART1SEL b11:10 (00 = PCLK1), LPTIM1SEL b19:18 (01 = LSI) */
#define RCC_CSR REG32 (RCC_BASE + 0x94u)      /* LSION b0, LSIRDY b1, RFRSTF b14, RFRST b15 */

/* FLASH */
#define FLASH_ACR REG32 (FLASH_REG_BASE + 0x00u) /* LATENCY b2:0, PRFTEN b8, ICEN b9, DCEN b10 */

/* PWR */
#define PWR_CR1 REG32 (PWR_BASE + 0x00u)  /* LPMS b2:0 (010 = Stop 2), VOS b10:9 */
#define PWR_CR3 REG32 (PWR_BASE + 0x08u)  /* EWRFBUSY b11, EWRFIRQ b13 */
#define PWR_SR2 REG32 (PWR_BASE + 0x14u)  /* RFBUSYS b1, RFBUSYMS b2, SMPSRDY b3, VOSF b10 */
#define PWR_SCR REG32 (PWR_BASE + 0x18u)
#define PWR_CR5 REG32 (PWR_BASE + 0x1Cu)  /* SMPSEN b15 */
#define PWR_SUBGHZSPICR REG32 (PWR_BASE + 0x90u) /* NSS b15 */

/* EXTI (CPU1 masks) */
#define EXTI_IMR1 REG32 (EXTI_BASE + 0x80u)
#define EXTI_IMR2 REG32 (EXTI_BASE + 0x90u)

/* GPIO */
#define GPIO_MODER(b) REG32 ((b) + 0x00u)
#define GPIO_OTYPER(b) REG32 ((b) + 0x04u)
#define GPIO_OSPEEDR(b) REG32 ((b) + 0x08u)
#define GPIO_PUPDR(b) REG32 ((b) + 0x0Cu)
#define GPIO_IDR(b) REG32 ((b) + 0x10u)
#define GPIO_BSRR(b) REG32 ((b) + 0x18u)
#define GPIO_AFRL(b) REG32 ((b) + 0x20u)
#define GPIO_AFRH(b) REG32 ((b) + 0x24u)

/* LPUART1 (USART_TypeDef layout) */
#define LPUART1_CR1 REG32 (LPUART1_BASE + 0x00u)  /* UE b0, RE b2, TE b3 */
#define LPUART1_BRR REG32 (LPUART1_BASE + 0x0Cu)
#define LPUART1_ISR REG32 (LPUART1_BASE + 0x1Cu)  /* ORE b3, RXNE b5, TC b6, TXE b7 */
#define LPUART1_ICR REG32 (LPUART1_BASE + 0x20u)  /* ORECF b3, NECF b2, FECF b1 */
#define LPUART1_RDR REG32 (LPUART1_BASE + 0x24u)
#define LPUART1_TDR REG32 (LPUART1_BASE + 0x28u)

/* TIM2 (32-bit general-purpose timer) */
#define TIM2_CR1 REG32 (TIM2_BASE + 0x00u)  /* CEN b0, OPM b3, URS b2 */
#define TIM2_DIER REG32 (TIM2_BASE + 0x0Cu) /* UIE b0 */
#define TIM2_SR REG32 (TIM2_BASE + 0x10u)   /* UIF b0 */
#define TIM2_EGR REG32 (TIM2_BASE + 0x14u)  /* UG b0 */
#define TIM2_CNT REG32 (TIM2_BASE + 0x24u)
#define TIM2_PSC REG32 (TIM2_BASE + 0x28u)
#define TIM2_ARR REG32 (TIM2_BASE + 0x2Cu)

/* Cortex-M4 system registers (ARMv7-M ARM, DDI 0403) */
#define SCB_SCR REG32 (0xE000ED10u)  /* SLEEPDEEP b2 */
#define DEMCR REG32 (0xE000EDFCu)    /* TRCENA b24 */
#define DWT_CTRL REG32 (0xE0001000u) /* CYCCNTENA b0 */
#define DWT_CYCCNT REG32 (0xE0001004u)
#define NVIC_ISER(n) REG32 (0xE000E100u + 4u * (n))
#define NVIC_ICPR(n) REG32 (0xE000E280u + 4u * (n))

/* CPU1 (Cortex-M4) interrupt numbers (stm32wl55xx.h, CORE_CM4 section) */
#define IRQN_TIM2 27
#define IRQN_LPTIM1 39
#define IRQN_SUBGHZ_RADIO 50

static inline void nvic_enable (int irqn)
{
  NVIC_ICPR ((unsigned) irqn >> 5) = 1u << ((unsigned) irqn & 31u);
  NVIC_ISER ((unsigned) irqn >> 5) = 1u << ((unsigned) irqn & 31u);
}
static inline void wfi (void) { __asm volatile ("dsb\n wfi\n isb" ::: "memory"); }
static inline void irq_disable (void) { __asm volatile ("cpsid i" ::: "memory"); }
static inline void irq_enable (void) { __asm volatile ("cpsie i" ::: "memory"); }
#endif
