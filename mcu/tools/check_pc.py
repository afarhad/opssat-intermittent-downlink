#!/usr/bin/env python3
"""Compiles the MCU detector for the PC (float and double) and compares it with the frozen Python model on all segments."""
import csv, json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from segments import MCU, ROOT, load
segs = load()
cpp = {r["segment_id"]: r for r in csv.DictReader((ROOT / "online/ns3_histgb/golden/parity/cpp_parity_per_segment.csv").open())}
text = "".join(f"{s.index} {s.channel} {s.cadence} {len(s.v)}\n" + "".join(f"{a} {b!r}\n" for a, b in zip(s.t, s.v)) for s in segs)
def run(p):
    (MCU / "build").mkdir(exist_ok=True)
    exe = MCU / f"build/test_pc_{p}"
    subprocess.run(["gcc", "-std=gnu99", "-O2", "-Wall", "-Wextra", "-ffp-contract=off"] + (["-DHISTGB_DOUBLE"] if p == "double" else []) +
                   [f"-I{MCU}/detector", str(MCU / "tools/test_pc.c"), str(MCU / "detector/histgb_mcu.c"), "-lm", "-o", str(exe)], check=True)
    rows = [l.split(",") for l in subprocess.run([str(exe)], input=text, capture_output=True, text=True, check=True).stdout.splitlines()]
    assert len(rows) == len(segs)
    diff, worst, cells, top = 0, 0.0, {}, []
    tp = fp = fn = 0
    for s, r in zip(segs, rows):
        raw, dec, x = float(r[1]), int(r[2]), [float(q) for q in r[4:]]
        assert int(r[0]) == s.index and len(x) == 101
        diff += dec != s.decision; e = abs(raw - s.raw); worst = max(worst, e); top.append((e, s.id, s.split, s.raw, raw))
        for i, (a, b) in enumerate(zip(s.descriptors, x)):
            if abs(a - b) > 1e-4 * max(1.0, abs(a)): cells[i] = cells.get(i, 0) + 1
        if s.split == "test": tp += dec and s.label; fp += dec and not s.label; fn += (not dec) and s.label
    top.sort(reverse=True)
    ground = [abs(float(r[1]) - float(cpp[s.id]["cpp_raw_end_to_end"])) for s, r in zip(segs, rows)]
    changed = [(s.id, s.split, s.label, s.decision, int(r[2])) for s, r in zip(segs, rows) if int(r[2]) != s.decision]
    return dict(precision=p, segments=len(segs), different_decisions=diff, max_raw_score_difference=worst,
                max_raw_score_difference_to_ground_program=max(ground), segments_differing_from_ground_program=sum(e > 1e-3 for e in ground),
                changed_decisions=changed,
                segments_with_score_difference_above_0_001=sum(e > 1e-3 for e, *_ in top), test_f1=2*tp/(2*tp+fp+fn),
                descriptor_cells_differing=cells, largest=top[:5])
if __name__ == "__main__":
    with ThreadPoolExecutor(2) as ex: res = list(ex.map(run, ["float", "double"]))
    (MCU / "build/check_pc.json").write_text(json.dumps(res, indent=1))
    for r in res: print(json.dumps(r, indent=1))
    # double must give every decision of the Python model; float is known to change two (see README.md)
    sys.exit([r["different_decisions"] for r in res] != [2, 0])
