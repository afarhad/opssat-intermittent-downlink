"""Appendix table of the 83 engineered descriptors, generated from the feature extraction code.

The descriptor names, their order and their number are taken from the running code
(sota_recovery.features.waveform_and_features, window 128). Each definition printed in the table is also implemented
here independently (function `define`), and its value is compared with the output of the code for all 1,594 training
segments. The table is written only if every descriptor agrees. The official test partition is not read.

  python/.venv/bin/python analysis/scripts/make_descriptor_appendix.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OFF = ROOT / "offline"
sys.path.insert(0, str(OFF / "OPS_SAT_HistGB_Study"))
import hs_core as hc  # noqa: E402
import benchmark_statistics as bs  # noqa: E402

V = hc.attach(OFF).attach_v4()
da = V["dataset_adapter"]
from sota_recovery.features import CHANNELS, ORIG_FEATURES, waveform_and_features  # noqa: E402

META = OFF / "opssat_study/results/offline_campaigns/histgb_study/test_histgb/features_meta.json"
OUT, TEX = ROOT / "analysis/results/descriptor_appendix", ROOT / "analysis/output/appendix_descriptors.tex"

STATS = ["mean", "SD", "MAD", r"$Q_{0.05}$", r"$Q_{0.25}$", r"$Q_{0.50}$", r"$Q_{0.75}$", r"$Q_{0.95}$"]
SIGNALS = [("scaled_value", r"$z_i$, scaled value"), ("abs_value", r"$|z_i|$"), ("diff", r"$\delta_i=z_i-z_{i-1}$"),
           ("absdiff", r"$|\delta_i|$"), ("slope", r"$d_c\,\delta_i/\max(\Delta_i,\,0.05\,d_c)$, cadence-normalized slope"),
           ("gaplog", r"$\ln\!\big(1+\min(\Delta_i/d_c,\,10^{6})\big)$, log-normalized gap")]
# code name, definition as printed
SINGLE2 = [("amplitude_range", r"$\max_i z_i-\min_i z_i$"), ("n", r"$n$, number of samples"),
           ("duration_s", r"$t_n-t_1$ (s)"), ("nonzero_fraction", r"share of samples with $|z_i|>10^{-3}$"),
           ("zero_fraction", r"share of samples with $|v_i|<10^{-10}$"),
           *[(f"jump_gt_{k}", rf"share of differences with $|\delta_i|>{k}$") for k in (1, 2, 4)],
           *[(f"gap_gt_{k}", rf"share of gaps with $\Delta_i>{k}\,d_c$") for k in (2, 5, 10)],
           ("autocorr1", r"$\sum_{i=2}^{n}(z_{i-1}-\bar z)(z_i-\bar z)\big/\big(\sum_{i=1}^{n}(z_i-\bar z)^2+10^{-8}\big)$"),
           ("sign_flip", r"share of consecutive pairs in which $z_i-\operatorname{med}(z)$ changes its sign bit")]
BANDS = [(1, 4), (4, 12), (12, 32), (32, 65)]
FAMILY5 = [("peak_to_peak_per_std", r"$(\max_i z_i-\min_i z_i)/(\operatorname{SD}(z)+0.1)$, amplitude-to-variation ratio"),
           ("local_spikes", r"share of second differences with $|z_{i+1}-2z_i+z_{i-1}|>2$")]


def stats8(x):
    if len(x) == 0:
        return [0.] * 8
    y, n = np.sort(x), len(x)

    def q(p):
        h = p * (n - 1)
        k = int(np.floor(h))
        return y[k] + (h - k) * (y[min(k + 1, n - 1)] - y[k])
    m = sum(x) / n
    return [m, (sum((x - m) ** 2) / n) ** .5, np.median(abs(x - q(.5))), *map(q, (.05, .25, .5, .75, .95))]


def share(c):
    return np.count_nonzero(c) / len(c) if len(c) else 0.


def define(t, v, cal):
    """The printed definitions, written without the project code."""
    med, s, d = cal
    n, z = len(v), np.minimum(np.maximum((v - med) / s, -50), 50)
    D, e = t[1:] - t[:-1], z[1:] - z[:-1]
    f = {}
    sig = dict(scaled_value=z, abs_value=abs(z), diff=e, absdiff=abs(e), slope=d * e / np.maximum(D, .05 * d),
               gaplog=np.log(1 + np.minimum(D / d, 1e6)))
    for k, x in sig.items():
        f |= {f"{k}_{i}": a for i, a in enumerate(stats8(x))}
    r = z.max() - z.min()
    f |= dict(amplitude_range=r, n=n, duration_s=t[-1] - t[0], nonzero_fraction=share(abs(z) > 1e-3),
              zero_fraction=share(abs(v) < 1e-10))
    f |= {f"jump_gt_{k}": share(abs(e) > k) for k in (1, 2, 4)} | {f"gap_gt_{k}": share(D > k * d) for k in (2, 5, 10)}
    c, g = z - z.mean(), z - np.median(z)
    f["autocorr1"] = sum(c[:-1] * c[1:]) / (sum(c * c) + 1e-8) if n > 1 else 0
    f["sign_flip"] = share(np.signbit(g[1:]) != np.signbit(g[:-1]))
    for w in (4, 8, 16, 32):
        a, b = (z[n - w:], z[:w]) if n >= w else (np.zeros(1), np.zeros(1))
        f |= {f"last_mean_{w}": a.mean(), f"last_std_{w}": a.std(), f"first_mean_{w}": b.mean(), f"first_std_{w}": b.std()}
    p = np.arange(128) * (n - 1) / 127
    lo = np.minimum(p.astype(int), n - 1)
    hi = np.minimum(lo + 1, n - 1)
    u = np.minimum(np.maximum(z[lo] + (p - lo) * (z[hi] - z[lo]), -25), 25)
    kk, jj = np.arange(65)[:, None], np.arange(128)[None]
    P = abs((define.W * (u - u.mean())).sum(1)) ** 2 if hasattr(define, "W") else None
    if P is None:
        define.W = np.exp(-2j * np.pi * kk * jj / 128)
        P = abs((define.W * (u - u.mean())).sum(1)) ** 2
    f |= {f"power_{a}_{b}": P[a:b].sum() / max(P.sum(), 1e-9) for a, b in BANDS}
    f["peak_to_peak_per_std"] = r / (z.std() + .1)
    f["local_spikes"] = share(abs(z[2:] - 2 * z[1:-1] + z[:-2]) > 2)
    return f


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = da.load_training_only(da.discover_inputs(OFF), expect_counts=True)
    cal = {k: tuple(x) for k, x in json.loads(META.read_text())["calibration"].items()}
    A, B, names = [], [], None
    for r in rows:
        _, x, names = waveform_and_features(r["t"], r["v"], cal[r["channel"]], 128)
        g = define(np.asarray(r["t"], float), np.asarray(r["v"], float), cal[r["channel"]])
        assert set(g) == set(names) and len(names) == 83
        A.append(x)
        B.append([g[k] for k in names])
    A, B = np.array(A, float), np.array(B, float)
    err = np.abs(A - B)
    # the code stores 32-bit numbers; quantities at a threshold may differ by one count
    bad = err > 1e-4 * np.maximum(np.abs(A), 1) 
    chk = pd.DataFrame(dict(index=range(1, 84), input_position=range(19, 102), descriptor=names, segments_differing=bad.sum(0),
                            max_abs_difference=err.max(0)))
    chk.to_csv(OUT / "check.csv", index=False)
    print(f"{len(rows)} segments, 83 descriptors, values outside tolerance: {int(bad.sum())}, largest difference {err.max():.2e}")
    if bad.any():
        print(chk[chk.segments_differing > 0].to_string(index=False))
        sys.exit("definitions and code disagree; table not written")

    # the 18 benchmark statistics against dataset.csv
    d = pd.read_csv(da.discover_inputs(OFF)["dataset_csv"], dtype={"segment": str})
    d = d[d.train == 1].set_index("segment").loc[[r["segment"] for r in rows]]
    bn = [k for _, g in bs.PRINTED for k, _ in g]
    assert bn == list(ORIG_FEATURES)
    X = np.array([[bs.define(np.asarray(r["t"], float), np.asarray(r["v"], float), float(h))[k] for k in bn] for r, h in zip(rows, d.sampling)])
    O = d[bn].to_numpy(float)
    off = np.abs(X - O) > 1e-9 * np.maximum(np.abs(O), 1e-300)
    pd.DataFrame(dict(input_position=range(1, 19), statistic=bn, segments_differing=off.sum(0), max_abs_difference=np.abs(X - O).max(0))
                 ).to_csv(OUT / "check_benchmark_statistics.csv", index=False)
    print("benchmark statistics, segments differing:", {k: int(n) for k, n in zip(bn, off.sum(0)) if n})
    # smooth20_n_peaks: peaks at the prominence threshold or on plateaus flip with the last digit of the moving average (at most one peak)
    assert not off[:, [i for i, k in enumerate(bn) if k != "smooth20_n_peaks"]].any() and np.abs(X - O)[off].max(initial=0) <= 1 and off.sum() <= 8
    BL, i = [], 0
    for title, g in bs.PRINTED:
        BL.append((r"\midrule" if BL else "") + rf"\multicolumn{{3}}{{@{{}}l}}{{\textbf{{{title}}}}} \\")
        for k, t in g:
            i += 1
            BL.append(rf"{i} & \texttt{{{k.replace('_', chr(92) + '_')}}} & {t} \\")

    pos = {k: i + 1 for i, k in enumerate(names)}

    def rng(ks):
        p = [pos[k] for k in ks]
        assert p == list(range(p[0], p[0] + len(p))), ks
        return f"{p[0]}--{p[-1]}" if len(p) > 1 else f"{p[0]}"

    def tt(x):
        return r"\texttt{" + x.replace("_", r"\_") + "}"
    used, L = [], []

    def row(ks, code, text):
        used.extend(ks)
        L.append(f"{rng(ks)} & {code} & {text} \\\\")

    def head(t):
        L.append((r"\midrule" if L else "") + rf"\multicolumn{{3}}{{@{{}}l}}{{\textbf{{{t}}}}} \\")
    head(r"(i) Summary statistics of six signals (48): for each signal, \texttt{\_0} to \texttt{\_7} are, in this order, " + ", ".join(STATS))
    for k, t in SIGNALS:
        row([f"{k}_{i}" for i in range(8)], tt(k) + r"\texttt{\_0}--\texttt{\_7}", t)
    head("(ii) Range, counts, gaps, jumps, autocorrelation and sign changes (13)")
    for k, t in SINGLE2:
        row([k], tt(k), t)
    head(r"(iii) Local history (16): windows $w\in\{4,8,16,32\}$; all four values are 0 if $n<w$")
    for w in (4, 8, 16, 32):
        row([f"{a}_{w}" for a in ("last_mean", "last_std", "first_mean", "first_std")],
            tt("last_mean") + ", " + tt("last_std") + ", " + tt("first_mean") + ", " + tt("first_std") + rf" (\texttt{{\_{w}}})",
            f"mean and SD of the last {w} values of $z$, then mean and SD of the first {w} values")
    head("(iv) Normalized spectral band powers (4)")
    for a, b in BANDS:
        row([f"power_{a}_{b}"], tt(f"power_{a}_{b}"),
            rf"$\sum_{{k={a}}}^{{{b - 1}}}P_k\big/\max\!\big(\sum_{{k=0}}^{{64}}P_k,\,10^{{-9}}\big)$")
    head("(v) Spike indicators (2)")
    for k, t in FAMILY5:
        row([k], tt(k), t)
    assert used == names, "table order differs from the code"

    cap = (r"Definitions of the 83 engineered descriptors $\mathbf e_j$ (positions 19--101 of $\mathbf x_j$), generated from the "
           r"feature extraction code. $v_i$, $t_i$: value and acquisition time of sample $i=1,\dots,n$; $z_i$: Eq.~\eqref{eq:robust_sensor}; "
           r"$\Delta_i=t_i-t_{i-1}$; $d_c$: channel cadence (Table~\ref{tab:calibration}); SD: population standard deviation; "
           r"MAD: median absolute deviation from the median; $Q_p$: quantile with linear interpolation. "
           r"$P_k=|\sum_{j=0}^{127}(u_j-\bar u)e^{-2\pi\mathrm{i}kj/128}|^2$, where $u_0,\dots,u_{127}$ is $z$ interpolated linearly at 128 "
           r"equally spaced positions of the sample index and clipped to $\pm25$; $k$ is in cycles per segment, not a physical frequency. "
           r"Shares over an empty set are 0.")
    c = pd.DataFrame([(k, *cal[k]) for k in CHANNELS], columns=["channel", "median", "scale", "cadence_s"])
    c.to_csv(OUT / "calibration_final_model.csv", index=False)

    def num(x):
        a = f"{x:.4g}"
        if "e" in a:
            m, e = a.split("e")
            return rf"${m}\times10^{{{int(e)}}}$"
        return f"${a}$"
    cl = [f"{r.channel} & {num(r['median'])} & {num(r['scale'])} & {r.cadence_s:g} \\\\" for _, r in c.iterrows()]
    parts = "\n".join([
        "% Generated by analysis/scripts/make_descriptor_appendix.py. Do not edit by hand.",
        r"\begin{table}[!t]", r"\centering", rf"\caption{{{bs.CAPTION}}}", r"\label{tab:benchstats}", r"\scriptsize",
        r"\begin{tabularx}{\columnwidth}{@{}l>{\raggedright\arraybackslash}p{2.9cm}L@{}}", r"\toprule", r"No. & Name in the data set & Definition \\",
        r"\midrule", *BL, r"\bottomrule", r"\end{tabularx}", r"\end{table}", "",
        r"\begin{table*}[!t]", r"\centering", rf"\caption{{{cap}}}", r"\label{tab:descriptors}", r"\scriptsize",
        r"\setlength{\tabcolsep}{5pt}", r"\begin{tabularx}{\textwidth}{@{}l>{\raggedright\arraybackslash}p{7.2cm}L@{}}",
        r"\toprule", r"No. & Name in the code & Definition \\", r"\midrule", *L, r"\bottomrule", r"\end{tabularx}", r"\end{table*}", "",
        r"\begin{table}[!t]", r"\centering",
        r"\caption{Channel calibration of the final model, estimated from the nominal segments of the official training partition: "
        r"median $m_c$, scale $s_c$ and cadence $d_c$ (rounded to four significant digits).}",
        r"\label{tab:calibration}", r"\scriptsize", r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrr@{}}", r"\toprule",
        r"Channel & $m_c$ & $s_c$ & $d_c$ (s) \\", r"\midrule", *cl, r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""])
    b, d, c = [r"\begin{table" + x for x in parts.split(r"\begin{table")[1:]]
    for name, x in (("benchmark", b), ("descriptors", d), ("calibration", c)):
        TEX.with_name(f"appendix_{name}.tex").write_text(parts.split("\n")[0] + "\n" + x.rstrip("\n") + "\n")
    print("written", TEX.relative_to(ROOT))


if __name__ == "__main__":
    main()
