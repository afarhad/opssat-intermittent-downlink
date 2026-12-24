/*
 * startup_wl55.c - bare-metal startup for the STM32WL55JC CPU1 (Cortex-M4): 16 system vectors and
 * 62 peripheral vectors (CPU1 IRQ numbers 0..61, stm32wl55xx.h). Every peripheral vector defaults to
 * Default_Handler; a driver overrides the ones it uses by defining the strong symbol (TIM2_IRQHandler,
 * LPTIM1_IRQHandler, SUBGHZ_Radio_IRQHandler).
 */
#include <stdint.h>

extern uint32_t _sidata, _sdata, _edata, _sbss, _ebss, _estack;
extern int main (void);
extern void __libc_init_array (void);
void Reset_Handler (void);
void Default_Handler (void) { for (;;) { } }
#define WEAK __attribute__ ((weak, alias ("Default_Handler")))
void NMI_Handler (void) WEAK;
void HardFault_Handler (void) WEAK;
void MemManage_Handler (void) WEAK;
void BusFault_Handler (void) WEAK;
void UsageFault_Handler (void) WEAK;
void SVC_Handler (void) WEAK;
void DebugMon_Handler (void) WEAK;
void PendSV_Handler (void) WEAK;
void SysTick_Handler (void) WEAK;
void TIM2_IRQHandler (void) WEAK;           /* IRQ 27 */
void LPTIM1_IRQHandler (void) WEAK;         /* IRQ 39 */
void SUBGHZ_Radio_IRQHandler (void) WEAK;   /* IRQ 50 */

typedef void (*vector_t) (void);
__attribute__ ((section (".isr_vector"), used)) const vector_t g_pfnVectors[16 + 62] = {
  [0] = (vector_t) &_estack, [1] = Reset_Handler, [2] = NMI_Handler, [3] = HardFault_Handler,
  [4] = MemManage_Handler, [5] = BusFault_Handler, [6] = UsageFault_Handler, [11] = SVC_Handler,
  [12] = DebugMon_Handler, [14] = PendSV_Handler, [15] = SysTick_Handler,
  [16 + 0 ... 16 + 61] = Default_Handler,
  [16 + 27] = TIM2_IRQHandler, [16 + 39] = LPTIM1_IRQHandler, [16 + 50] = SUBGHZ_Radio_IRQHandler,
};

/* -nostartfiles: crti.o is not linked, so provide the hooks __libc_init_array expects. */
void _init (void) { }
void _fini (void) { }

void Reset_Handler (void)
{
  uint32_t *src = &_sidata, *dst = &_sdata;
  while (dst < &_edata) *dst++ = *src++;
  for (dst = &_sbss; dst < &_ebss;) *dst++ = 0u;
  __libc_init_array ();
  (void) main ();
  for (;;) { }
}
