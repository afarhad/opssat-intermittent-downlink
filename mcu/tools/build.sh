#!/bin/sh
# Builds build/histgb_double.elf (same decisions as the ground program) and build/histgb_float.elf (faster) for the NUCLEO-WL55JC1.
set -eu
cd "$(dirname "$0")/.."
TC=${TC:-$HOME/opt/arm-none-eabi/root/usr/bin}; [ -x "$TC/arm-none-eabi-gcc" ] || TC=$(dirname "$(command -v arm-none-eabi-gcc)")
A="-mcpu=cortex-m4 -mthumb -mfloat-abi=soft"; mkdir -p build
for p in float double; do
  D=; [ $p = double ] && D=-DHISTGB_DOUBLE
  o=build/obj_$p; mkdir -p $o
  for f in board/startup_wl55.c board/board.c detector/histgb_mcu.c app/main_board.c; do
    $TC/arm-none-eabi-gcc $A $D -O2 -std=gnu99 -ffp-contract=off -ffunction-sections -fdata-sections -Wall -Wextra -Wno-override-init \
      -Iboard -Idetector -c $f -o $o/$(basename $f .c).o
  done
  $TC/arm-none-eabi-gcc $A -O2 -T board/wl55_cm4.ld -nostartfiles --specs=nano.specs --specs=nosys.specs -Wl,--gc-sections \
    -Wl,-Map=build/histgb_$p.map $o/*.o -lm -o build/histgb_$p.elf
done
$TC/arm-none-eabi-size build/histgb_float.elf build/histgb_double.elf build/obj_float/histgb_mcu.o build/obj_double/histgb_mcu.o | tee build/size.txt
