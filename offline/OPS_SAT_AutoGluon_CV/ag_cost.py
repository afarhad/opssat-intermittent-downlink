"""Step 3 (optional): inference cost of a fitted AutoGluon predictor, for comparison with the paper's Table 7.

Uses the predictor that ag_cv.py keeps (first seed, fold 0, outer level). One CPU thread, batch 1, the same 101-input
matrix; descriptor computation is excluded, as in the model rows of Table 7. It reports:
  * the deployment size (AutoGluon's clone_for_deployment: only the models the final predictor needs);
  * the number of models the final predictor evaluates;
  * the median time per segment for single-row prediction (after a warm-up), and for one batch of all rows.
The official test split is not used.

  OPS_SAT_AutoGluon_CV/.venv/bin/python OPS_SAT_AutoGluon_CV/ag_cost.py [--smoke]       (run from offline/)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"                                            # one thread, set before any numeric import

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PKG = Path(__file__).resolve().parent
OUT = PKG.parent / "opssat_study/results/offline_campaigns/autogluon_cv"


def du(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--features", choices=["F101", "F110"], default="F101")
    ap.add_argument("--n-rows", type=int, default=200)
    a = ap.parse_args()
    out = OUT / "_smoke" if a.smoke else OUT
    try:                                                            # neural-network members: one thread too
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except ImportError:
        pass
    from autogluon.tabular import TabularPredictor
    man = json.loads((out / "RUN_MANIFEST.json").read_text())
    seed, k = man["seeds"][0], man["folds"][0]
    d = out / "runs" / f"AUTOGLUON_{a.features}" / f"seed{seed}" / f"fold{k}" / "outer"
    z = np.load(OUT / "inputs" / f"levels_{a.features}.npz", allow_pickle=False)
    names = [str(n) for n in z["feature_names"]]
    X = pd.DataFrame(z[f"fold{k}_outer_X_val"], columns=names)
    tmp = Path(tempfile.mkdtemp(prefix="ag_deploy_", dir=out))
    try:
        pred = TabularPredictor.load(str(d / "ag_model"), verbosity=0)
        best = pred.model_best
        used = list(pred._trainer.get_minimum_model_set(best))
        dep = pred.clone_for_deployment(path=str(tmp / "deploy"), return_clone=True)
        size = du(tmp / "deploy")
        dep.persist(models="best")
        rows = [X.iloc[[i]] for i in range(min(a.n_rows, len(X)))]
        for r in rows[:20]:
            dep.predict_proba(r)                                    # warm-up
        t = []
        for r in rows:
            t0 = time.perf_counter()
            dep.predict_proba(r)
            t.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        dep.predict_proba(X)
        batch = (time.perf_counter() - t0) / len(X)
        res = {"predictor": str(d / "ag_model"), "best_model": best, "n_models_in_final_predictor": len(used),
               "models": used, "families": sorted({m.split("_")[0] for m in used} - {"WeightedEnsemble"}),
               "deployment_size_mb": round(size / 2**20, 2),
               "batch1_median_ms_per_segment": round(1e3 * float(np.median(t)), 3),
               "batch1_p95_ms_per_segment": round(1e3 * float(np.percentile(t, 95)), 3),
               "batch_all_ms_per_segment": round(1e3 * batch, 4), "n_rows_timed": len(rows), "threads": 1,
               "note": "model only; descriptor computation excluded (as the model rows of Table 7)",
               "not_reported_in_paper": True, "official_test_used": False}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    (out / "COST.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "models"}, indent=1))


if __name__ == "__main__":
    main()
