#!/usr/bin/env python3
"""Sends benchmark segments to the MCU detector and compares its answers with the ground program and the frozen Python model.

  run_detector.py --source board            real NUCLEO-WL55JC1 (flashes it first; needs pyserial and openocd)
  run_detector.py --source emulator         the same firmware file in an emulated Cortex-M4 (needs the unicorn package; no timing)
  options: --precision double|float, --split test|train|all, --limit N, --no-flash, --port /dev/ttyACMx

Results: logs/<date>_<time>_<source>_<precision>_<split>/{segments.csv,meta.json,summary.json}; the dashboard reads them live."""
import argparse, csv, glob, hashlib, json, shutil, statistics, struct, subprocess, sys, time, zlib
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from segments import CHANNELS, MCU, ROOT, load
HZ = 48_000_000
FIELDS = ["index", "segment", "split", "channel", "samples", "label", "raw", "decision", "reference_raw", "reference_decision",
          "ground_raw", "comparisons", "descriptor_cycles", "score_cycles", "descriptor_crc", "time_ms"]

def frame(index, channel, cadence, t, v, fmt):
    body = b"SG" + struct.pack("<HBBH", index, channel, cadence, len(v)) + struct.pack(f"<{len(t)}H", *t) + struct.pack(f"<{len(v)}{fmt}", *v)
    return body + struct.pack("<I", zlib.crc32(body))

def parse(line):
    text, _, check = line.strip().rpartition(" *")
    if not check.isdigit() or sum(text.encode()) & 0xFFFF != int(check): raise ValueError(f"damaged line: {line!r}")
    return text.split()

class Board:
    def __init__(self, elf, port, flash):
        import serial
        if not port:
            found = [p for p in glob.glob("/dev/serial/by-id/*STLINK*") if "pwr" not in p.lower()]
            if len(found) != 1: sys.exit(f"Found {len(found)} board ports; connect the NUCLEO by USB or use --port.")
            port = found[0]
        self.s = serial.Serial(port, 115200, timeout=5)
        if flash:
            r = subprocess.run(["openocd", "-f", "interface/stlink.cfg", "-f", "target/stm32wlx.cfg", "-c", "reset_config srst_only srst_nogate connect_assert_srst",
                                "-c", f"program {elf} verify reset exit"], capture_output=True, text=True)
            if r.returncode or "Verified OK" not in r.stderr + r.stdout: sys.exit("Flashing failed:\n" + r.stderr[-1500:])
            while self.s.readline().strip() != b"READY": pass
        self.s.reset_input_buffer()
    def ask(self, data):
        for _ in range(3):
            self.s.write(data)
            line = self.s.readline().decode("ascii", "replace")
            try:
                words = parse(line)
                if words[0] != "E": return words
            except ValueError: pass
            print("retry after:", line.strip() or "no answer", flush=True)
            time.sleep(1.5); self.s.reset_input_buffer()
        sys.exit("The board does not answer correctly.")

class Emulator:
    def __init__(self, elf, *_):
        from elftools.elf.elffile import ELFFile
        import unicorn as U, unicorn.arm_const as A
        self.U, self.A = U, A
        uc = self.uc = U.Uc(U.UC_ARCH_ARM, U.UC_MODE_THUMB | U.UC_MODE_MCLASS)
        uc.ctl_set_cpu_model(A.UC_CPU_ARM_CORTEX_M4)
        uc.mem_map(0x08000000, 0x40000); uc.mem_map(0x20000000, 0x10000)
        with open(elf, "rb") as f:
            for s in ELFFile(f).iter_segments():
                if s["p_type"] == "PT_LOAD" and s["p_filesz"]: uc.mem_write(s["p_paddr"], s.data())
        self.regs, self.rx, self.at, self.out, self.clock = {}, b"", 0, bytearray(), 0
        for base in (0x40000000, 0x48000000, 0x58000000, 0xE0000000):
            uc.mmio_map(base, 0x10000, self.read, base, self.write, base)
        sp, self.pc = struct.unpack("<II", uc.mem_read(0x08000000, 8))
        uc.reg_write(A.UC_ARM_REG_SP, sp)
        self.go()
        assert b"READY" in self.out, bytes(self.out)
        self.out.clear()
    def read(self, uc, off, size, base):
        a = base + off
        if a == 0x4000801C:                                   # LPUART1_ISR
            if self.at < len(self.rx): return 0xE0
            if self.out.endswith(b"\n"): self.idle += 1
            if self.idle > 3: uc.emu_stop()
            return 0xC0
        if a == 0x40008024: self.at += 1; return self.rx[self.at - 1]
        if a == 0xE0001004: self.clock += 1; return self.clock
        if a == 0x58000000: return self.regs.get(a, 0) | 2    # MSI ready
        return self.regs.get(a, 0)
    def write(self, uc, off, size, value, base):
        if base + off == 0x40008028: self.out.append(value & 255); self.idle = 0
        else: self.regs[base + off] = value
    def go(self):
        self.idle = 0
        self.uc.emu_start(self.pc | 1, 0xFFFFFFFE)
        self.pc = self.uc.reg_read(self.A.UC_ARM_REG_PC)
    def ask(self, data):
        self.out.clear(); self.rx, self.at = data, 0
        self.go()
        words = parse(self.out.decode())
        if words[0] == "E": sys.exit("Firmware error: " + " ".join(words))
        return words

def f1(rows):
    tp = sum(r["decision"] and r["label"] for r in rows); wrong = sum(r["decision"] != r["label"] for r in rows)
    return 2 * tp / (2 * tp + wrong) if tp + wrong else None

def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--source", choices=["board", "emulator"], required=True); a.add_argument("--precision", choices=["double", "float"], default="double")
    a.add_argument("--split", choices=["test", "train", "all"], default="test"); a.add_argument("--limit", type=int); a.add_argument("--port"); a.add_argument("--no-flash", action="store_true")
    a = a.parse_args()
    elf, fmt = MCU / f"build/histgb_{a.precision}.elf", "d" if a.precision == "double" else "f"
    segments = load(a.split)[:a.limit]
    ground = {r["segment_id"]: float(r["cpp_raw_end_to_end"]) for r in csv.DictReader((ROOT / "online/ns3_histgb/golden/parity/cpp_parity_per_segment.csv").open())}
    link = (Board if a.source == "board" else Emulator)(elf, a.port, not a.no_flash)
    info = link.ask(frame(0xFFFF, 0, 1, [], [], fmt))
    if info[:2] != ["I", a.precision]: sys.exit(f"Wrong firmware on the board: {info}")
    folder = MCU / "logs" / f"{datetime.now():%Y%m%d_%H%M%S}_{a.source}_{a.precision}_{a.split}"
    folder.mkdir(parents=True)
    sections = subprocess.run([shutil.which("arm-none-eabi-size") or str(Path.home() / "opt/arm-none-eabi/root/usr/bin/arm-none-eabi-size"), str(elf)], capture_output=True, text=True).stdout.split()
    meta = dict(source=a.source, precision=a.precision, split=a.split, segments=len(segments), clock_hz=HZ, firmware_sha256=hashlib.sha256(elf.read_bytes()).hexdigest(),
                flash_bytes=int(sections[6]) + int(sections[7]), static_ram_bytes=int(sections[7]) + int(sections[8]) - 0x1000, # 4 KB stack reserve is counted in bss
                model_bytes=int(info[3]), work_bytes=int(info[4]), input_bytes=int(info[5]), started=datetime.now().isoformat(timespec="seconds"))
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    rows, begin = [], time.time()
    with (folder / "segments.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS); w.writeheader()
        for s in segments:
            r = link.ask(frame(s.index, s.channel, s.cadence, s.t, s.v, fmt))
            assert r[0] == "S" and int(r[1]) == s.index and int(r[2]) == len(s.v), r
            raw = struct.unpack("<f", struct.pack("<I", int(r[3])))[0]
            dc, sc = (int(r[6]), int(r[7])) if a.source == "board" else ("", "")
            row = dict(index=s.index, segment=s.id, split=s.split, channel=CHANNELS[s.channel], samples=len(s.v), label=s.label, raw=raw, decision=int(r[4]),
                       reference_raw=s.raw, reference_decision=s.decision, ground_raw=ground[s.id], comparisons=int(r[5]), descriptor_cycles=dc, score_cycles=sc,
                       descriptor_crc=r[8], time_ms=round((dc + sc) / HZ * 1e3, 4) if dc != "" else "")
            rows.append(row); w.writerow(row); f.flush()
            if len(rows) % 100 == 0: print(f"{len(rows)}/{len(segments)}  {time.time() - begin:.0f} s", flush=True)
    end = link.ask(frame(0xFFFF, 0, 1, [], [], fmt))
    out = dict(meta, finished=datetime.now().isoformat(timespec="seconds"), stack_bytes=int(end[6]),
               decisions_different_from_reference=sum(r["decision"] != r["reference_decision"] for r in rows),
               max_score_difference_to_ground_program=max(abs(r["raw"] - r["ground_raw"]) for r in rows),
               max_score_difference_to_reference=max(abs(r["raw"] - r["reference_raw"]) for r in rows),
               test_f1=f1([r for r in rows if r["split"] == "test"]))
    if a.source == "board":
        ms = sorted(r["time_ms"] for r in rows); q = lambda p: statistics.quantiles(ms, n=100, method="inclusive")[p - 1] if len(ms) > 1 else ms[0]
        out.update(time_ms_median=statistics.median(ms), time_ms_mean=statistics.mean(ms), time_ms_p95=q(95), time_ms_max=ms[-1],
                   descriptor_ms_median=statistics.median(r["descriptor_cycles"] for r in rows) / HZ * 1e3, score_ms_median=statistics.median(r["score_cycles"] for r in rows) / HZ * 1e3,
                   descriptor_ms_max=max(r["descriptor_cycles"] for r in rows) / HZ * 1e3, score_ms_max=max(r["score_cycles"] for r in rows) / HZ * 1e3)
    (folder / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)); print("Results:", folder)

if __name__ == "__main__": main()
