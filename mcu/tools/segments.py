"""Reads the 2,123 benchmark segments and the reference scores of the frozen Python model."""
import csv
from collections import namedtuple
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
MCU = ROOT / "mcu"
GOLD = ROOT / "online/ns3_histgb/golden"
Segment = namedtuple("Segment", "index id split channel label raw decision cadence t v descriptors")
CHANNELS = ["CADC0872", "CADC0873", "CADC0874", "CADC0884", "CADC0886", "CADC0888", "CADC0890", "CADC0892", "CADC0894"]

def load(split="all"):
    samples = {}
    with (GOLD / "segment_samples.csv").open() as f:
        next(f)
        for line in f:
            sid, ch, cad, ns, val = line.rstrip().split(",")
            s = samples.setdefault(sid, (int(ch), int(cad), [], []))
            assert int(ns) % 10**9 == 0
            s[2].append(int(ns) // 10**9); s[3].append(float(val))
    out = []
    with (GOLD / "reference_scores.csv").open() as f:
        for i, r in enumerate(csv.reader(f)):
            if i == 0: continue
            ch, cad, t, v = samples[r[0]]
            assert CHANNELS[ch] == r[2]
            if split in ("all", r[1]):
                out.append(Segment(i - 1, r[0], r[1], ch, int(r[3]), float(r[4]), int(r[6]), cad, [k - t[0] for k in t], v,
                                   [float(q) for q in r[7:108]]))
    return out
