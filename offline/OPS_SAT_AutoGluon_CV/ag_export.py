"""Step 1 of the AutoGluon comparison: export the study's CV inputs (training partition only).

Runs in the ORIGINAL environment (python/.venv), because the fold and feature code of OPS_SAT_HistGB_Study needs it.
The original packages are imported read-only; nothing in them or in their results is modified.

For every outer fold k (5) and every level of that fold (the outer level and its 3 inner levels) it writes the exact
matrices the HistGB study gave its models: fold-local context calibration fitted on the level's training part, then the
clipped descriptor matrix (h_tr / h_va of ens_core.preprocessing), for the chosen input set (default F101, the input
of the proposed model).

Check: the study's reference HistGB is refitted on the exported matrices of all 20 levels and must reproduce the
stored study probabilities exactly (|diff| < 1e-12), so the AutoGluon runs see the same inputs, rows and labels as HistGB.
  F101 -> the locked model HGB_F101_lr0.07_it300_L15_m5_bal
  F110 -> the default model HGB_F110_lr0.035_it450_L15_m14_none

The official test split is not loaded (only its segment ids are read by the study's fold validation).

  python/.venv/bin/python OPS_SAT_AutoGluon_CV/ag_export.py [--features F101|F110]     (run from offline/)
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]                      # offline/
sys.path.insert(0, str(ROOT / "OPS_SAT_HistGB_Study"))
import hs_core as hc  # noqa: E402
import hs_cv  # noqa: E402

OUT = ROOT / "opssat_study/results/offline_campaigns/autogluon_cv"
STUDY = ROOT / hc.RESULTS_REL / "cv"
REFERENCE = {"F101": "HGB_F101_lr0.07_it300_L15_m5_bal", "F110": hc.DEFAULT_NAME}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=["F101", "F110"], default="F101")
    a = ap.parse_args()
    fs, ref_name = a.features, REFERENCE[a.features]
    t0 = time.perf_counter()
    work = OUT / "inputs" / "_study_workdir"
    (work / "fold_contexts").mkdir(parents=True, exist_ok=True)
    # Reuse the study's cached fold contexts (copies; the originals are only read). The study code accepts a cached
    # file only if its hash key and row indices match, otherwise it rebuilds it; the check below covers both cases.
    import shutil
    for src in sorted((STUDY / "fold_contexts").glob("fold*_*.npz")):
        if "_stop" not in src.name and ".stale_" not in src.name and not (work / "fold_contexts" / src.name).exists():
            shutil.copy2(src, work / "fold_contexts" / src.name)
    cv = hs_cv.CV(root=ROOT, out=work, configs=[ref_name])
    cfg = [c for c in cv.cfgs if c["name"] == ref_name][0]
    assert cfg["features"] == fs
    cv.camp.setup()                                  # training partition + the study's outer/inner folds
    print(f"setup done ({time.perf_counter() - t0:.0f} s)", flush=True)
    y = cv.camp.y
    cols = cv.ec.feature_cols(cv.camp.V, fs)
    names = [str(cv.camp.names[i]) for i in cols]
    arrays, checks = {}, []
    for k in range(len(cv.camp.outer)):
        ref = np.load(STUDY / "runs" / ref_name / f"fold{k}" / "det" / "pred.npz")
        inner_rows, inner_probs = [], []
        for j in [None] + list(range(len(cv.camp.inner[k]))):
            fit, val, tag = cv.camp.level(k, j)
            xf, xv = cv.feats(fit, val, tag, fs)
            lv = "outer" if j is None else f"inner{j}"
            print(f"  fold{k} {lv}: features ready ({time.perf_counter() - t0:.0f} s)", flush=True)
            key = f"fold{k}_{lv}"
            arrays[f"{key}_fit_rows"], arrays[f"{key}_val_rows"] = np.asarray(fit), np.asarray(val)
            arrays[f"{key}_X_fit"], arrays[f"{key}_X_val"] = np.asarray(xf, np.float64), np.asarray(xv, np.float64)
            p = hc.make_hgb(cfg, 42 if j is None else 42 + 100 * (j + 1)).fit(xf, y[fit]).predict_proba(xv)[:, 1]
            if j is None:
                assert np.array_equal(ref["outer_rows"], val), f"{key}: rows differ from the study"
                d = float(np.abs(p - ref["outer_probs"]).max())
                checks.append({"level": key, "max_abs_diff_vs_study": d})
            else:
                inner_rows.append(np.asarray(val))
                inner_probs.append(p)
        assert np.array_equal(ref["inner_rows"], np.concatenate(inner_rows)), f"fold{k}: inner rows differ"
        d = float(np.abs(np.concatenate(inner_probs) - ref["inner_probs"]).max())
        checks.append({"level": f"fold{k}_inner(all)", "max_abs_diff_vs_study": d})
        print(f"fold {k}: exported 4 levels; max |p - study| outer {checks[-2]['max_abs_diff_vs_study']:.1e}, "
              f"inner {d:.1e}", flush=True)
    worst = max(c["max_abs_diff_vs_study"] for c in checks)
    assert worst < 1e-12, f"exported inputs do not reproduce the study (max diff {worst})"
    npz = OUT / "inputs" / f"levels_{fs}.npz"
    np.savez_compressed(npz, y=y, ids=np.asarray(cv.camp.ids).astype(str), feature_names=np.asarray(names),
                        n_outer=len(cv.camp.outer), n_inner=len(cv.camp.inner[0]), **arrays)
    man = {"features": fs, "n_features": len(names), "n_train_segments": int(len(y)), "n_anomalies": int(y.sum()),
           "official_test_used": False, "reference_model": ref_name, "checks": checks,
           "max_abs_diff_vs_study": worst, "levels_npz": npz.name, "levels_npz_sha256": sha(npz),
           "study_code_sha256": hc.own_fingerprint(), "study_protocol_sha256": hc.protocol_sha(),
           "data_sha256": cv.camp.data_hashes, "seconds": round(time.perf_counter() - t0, 1)}
    (OUT / "inputs" / f"EXPORT_MANIFEST_{fs}.json").write_text(json.dumps(man, indent=1, default=str))
    print(f"wrote {npz} ({len(names)} features, {len(y)} segments); reference {ref_name} reproduced, "
          f"max diff {worst:.1e}")


if __name__ == "__main__":
    main()
