# HistGB detector on a microcontroller (feasibility test for onboard use)

The frozen detector of `online/ns3_histgb` (101 descriptors, 300 trees, threshold 0.45) in plain C on a NUCLEO-WL55JC1:
STM32WL55, Arm Cortex-M4 at 48 MHz, 256 KB flash, 64 KB RAM, no floating-point unit. Nothing is retrained.
Energy is not measured. The board is not space-qualified, and in the paper the detector runs at the ground station.

## Run

| Step | Command (from `mcu/`) | Needs |
|---|---|---|
| Write the model tables | `python3 tools/make_model.py` | – |
| Check on the PC, all 2,123 segments | `python3 tools/check_pc.py` | gcc |
| Build the firmware | `tools/build.sh` | arm-none-eabi-gcc (`TC=folder` if it is elsewhere) |
| Run the firmware in an emulator | `python3 tools/run_detector.py --source emulator --split all` | Python packages unicorn, pyelftools |
| Run on the board | `python3 tools/run_detector.py --source board --split test` | openocd, pyserial, the board on USB |
| Watch the runs | `dashboard/start.sh`, then http://127.0.0.1:8766/ | – |

Add `--precision float` for the faster version. Each run writes `segments.csv`, `meta.json` and `summary.json` to `logs/`.

**Board setup:** one micro-USB cable, all jumpers as delivered, STLINK-V3PWR and its wires removed. Leave the antenna on: this
firmware never switches the radio on, but the program that was on the board before may do so when the board gets power.
`--source board` replaces the program on the board, so save it first if you still need it.

## How it works

- The PC sends one complete segment at a time with a checksum; the board returns score, decision and cycle counts. Only the computation is timed.
- Model: 47.5 KB. Every split is one integer comparison, exact for single-precision descriptors.
- No dynamic memory and no recursion.

## Double or single precision

`double` performs the operations of the C++ ground program in the same order and gives the same decisions on all segments.
`float` is faster and needs less RAM, but changes 2 of 2,123 decisions (CADC0894::1746, training; CADC0894::1756, test).
In both segments, the median and the 75th percentile of the absolute standardised values lie exactly on a split threshold
(0.0619537), and single-precision rounding moves them just above it.

Raw scores can also differ slightly between programs with double precision. Some splits of the frozen model separate values that
are zero except for rounding noise, for example a mean jump of -2.4e-20 against 0. For this reason, the C++ ground program and Python
differ by up to 1.63 in raw score, without any changed decision. `double` reproduces the ground program to within 1e-5.

`logs/` holds the runs reported in the paper: the board with 1,594 training and 529 test segments, and the emulator with all segments,
each in double and single precision. The board and the emulator gave bit-identical results.
