#!/usr/bin/env python3
"""Integrity verification of a (partial or complete) V4 nested-CV results directory.

Exits non-zero if any check fails. Use --expect-complete after the full run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import common
import dataset_adapter

REQUIRED_STATIC = ["RUN_MANIFEST.json", "SOURCE_HASHES.json", "FEATURE_CONTRACT.json", "fold_assignments.csv",
                   "source_and_environment.json", "cv_feasibility.json"]
REQUIRED_SUMMARY = ["per_fold_seed_metrics.csv", "fixed_threshold_summary.csv", "paired_improvements.csv",
                    "feature_ablation_summary.csv", "per_channel_results.csv", "model_complexity.csv",
                    "EXPERIMENT_SUMMARY.md", "figures", "latex_tables", "oof_predictions"]
COMPLETE_ONLY = ["nested_threshold_results.csv", "architecture_ablation_summary.csv"]


def verify(out: Path, project_root: Path, expect_complete=False, summary=True):
    fails, notes = [], []

    def need(cond, msg):
        (notes if cond else fails).append(("OK   " if cond else "FAIL ") + msg)

    for f in REQUIRED_STATIC:
        need((out / f).exists(), f"static output {f}")
    if fails:
        return fails, notes
    manifest = json.loads((out / "RUN_MANIFEST.json").read_text())
    need(manifest.get("official_test_used_for_anything") is False, "manifest declares official test unused")
    paths = dataset_adapter.discover_inputs(project_root)
    test_ids = set(dataset_adapter.official_test_ids(paths))
    fa = pd.read_csv(out / "fold_assignments.csv")
    need(not (set(fa.segment_id) & test_ids), "no official-test segment in fold_assignments.csv")
    need(fa.segment_id.is_unique, "each training segment assigned to exactly one outer fold")
    if manifest["mode"] == "full":
        need(len(fa) == common.N_OFFICIAL_TRAIN, f"fold assignments cover {common.N_OFFICIAL_TRAIN} segments")
    fold_of = dict(zip(fa.segment_id, fa.outer_fold))
    contract = json.loads((out / "FEATURE_CONTRACT.json").read_text())
    need(len(contract["feature_names"]) == 110 and contract["groups"]["spectral_4"] == [95, 96, 97, 98],
         "feature contract 110 / spectral [95..98]")

    n_done, bad_runs = 0, 0
    for done in sorted((out / "runs").glob("*/fold*/seed*/DONE.json")):
        d = done.parent
        dn = json.loads(done.read_text())
        ok = all((d / f).exists() and common.sha256_file(d / f) == h for f, h in dn["files"].items())
        rec = json.loads((d / "record.json").read_text())
        ok &= rec["fingerprint"] == dn["fingerprint"] and rec["official_test_evaluated"] is False
        ok &= rec["reload_max_abs_diff"] <= rec["reload_tolerance"]
        with np.load(d / "outer_pred.npz", allow_pickle=False) as z:
            seg = z["segment_ids"].astype(str)
            p = z["probs"]
            ok &= bool(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all())
            ok &= not (set(seg) & test_ids)
            if manifest["mode"] == "full":
                ok &= all(fold_of[s] == rec["fold"] for s in seg)
        if (d / "inner_oof.npz").exists():
            with np.load(d / "inner_oof.npz", allow_pickle=False) as z:
                ok &= not (set(z["segment_ids"].astype(str)) & set(seg))
                ok &= not (set(z["segment_ids"].astype(str)) & test_ids)
        if not ok:
            bad_runs += 1
            fails.append(f"FAIL run integrity: {d.relative_to(out)}")
        n_done += 1
    need(bad_runs == 0, f"{n_done} completed runs pass hash/fingerprint/parity/leakage checks")
    partial = list((out / "runs").glob("*/fold*/*.partial")) if (out / "runs").exists() else []
    notes.append(f"INFO {len(partial)} interrupted '.partial' task directories (ignored; cleaned on resume)")
    if expect_complete:
        expected = len(contract["configs"]) * len(manifest["fold_index_hashes"]) * len(manifest["seeds"])
        need(n_done == expected, f"all {expected} tasks complete (found {n_done})")
        failed = json.loads((out / "FAILED_TASKS.json").read_text()) if (out / "FAILED_TASKS.json").exists() else []
        need(not failed, f"no failed tasks (found {len(failed)})")
    if summary:
        for f in REQUIRED_SUMMARY + (COMPLETE_ONLY if expect_complete else []):
            need((out / f).exists(), f"summary output {f}")
    return fails, notes


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=str(common.PROJECT_ROOT_DEFAULT))
    ap.add_argument("--out", default=None)
    ap.add_argument("--expect-complete", action="store_true")
    ap.add_argument("--no-summary", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else Path(a.project_root) / common.RESULTS_REL
    fails, notes = verify(out, Path(a.project_root), a.expect_complete, not a.no_summary)
    for n in notes + fails:
        print(n)
    print("VERIFY", "PASS" if not fails else f"FAIL ({len(fails)})")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
