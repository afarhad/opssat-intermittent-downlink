"""The 18 benchmark statistics (inputs 1-18): printed definitions, and a check of each against the published values.

The definitions follow the benchmark's own generator (datasets/OPSSAT-AD-v2/original/dataset_generator.ipynb). Each one is
implemented here from its printed form and compared with dataset.csv for the 1,594 training segments. Used by
make_descriptor_appendix.py, which writes the table only if every value agrees. The official test partition is not read.
"""
import numpy as np
from scipy.signal import find_peaks

# code name in dataset.csv, definition as printed
PRINTED = [
    ("Moments", [("mean", r"$\bar v$, mean"), ("var", r"$\operatorname{var}(v)$, population variance"), ("std", r"$\sqrt{\operatorname{var}(v)}$"),
                 ("skew", r"skewness, $m_3/m_2^{3/2}$"), ("kurtosis", r"excess kurtosis, $m_4/m_2^{2}-3$")]),
    ("Length, duration and gaps", [("len", r"$n$, number of samples"), ("duration", r"$T=t_n-t_1$ (s)"), ("len_weighted", r"$h\,n$"),
                                   ("gaps_squared", r"$\sum_{i=2}^{n}\Delta_i^2$"), ("var_div_duration", r"$\operatorname{var}(v)/T$"),
                                   ("var_div_len", r"$\operatorname{var}(v)/n$")]),
    ("Peak counts", [("n_peaks", r"$N(v)$"), ("smooth10_n_peaks", r"$N(v\ast\mathbf 1_{10}/10)$"),
                     ("smooth20_n_peaks", r"$N(v\ast\mathbf 1_{20}/20)$"), ("diff_peaks", r"$N(v')$"), ("diff2_peaks", r"$N(v'')$")]),
    ("Variance of differences", [("diff_var", r"$\operatorname{var}(v')$"), ("diff2_var", r"$\operatorname{var}(v'')$")]),
]
CAPTION = (r"The 18 benchmark statistics $\mathbf b_j$ (positions 1--18 of $\mathbf x_j$), as defined by the generator code of the "
           r"benchmark \cite{ruszczak2024opssatdata}. They are computed from the raw values $v_i$, without channel calibration. "
           r"$m_k$: $k$-th central moment; $h$: sampling interval of the segment given in the benchmark (1 or 5~s); $\Delta_i$: sampling gap, "
           r"in whole seconds; $v'$, $v''$: first and second differences of $v$; $N(\cdot)$: number of local maxima whose prominence is at least 10\% of the "
           r"range of the signal; $\ast\,\mathbf 1_w/w$: moving average over $w$ samples, with zeros beyond the ends of the segment.")


def define(t, v, h):
    n, m = len(v), v.mean()
    c = [np.mean((v - m) ** k) for k in (2, 3, 4)]
    T, D, d1, d2 = np.floor(t[-1] - t[0] + 1e-6), np.floor(np.diff(t) + 1e-6), v[1:] - v[:-1], v[2:] - 2 * v[1:-1] + v[:-2]

    def peaks(x):
        return len(find_peaks(x, prominence=.1 * (x.max() - x.min()))[0])

    def smooth(w):
        return np.convolve(v, np.ones(w) / w, mode="same")

    var = lambda x: np.mean((x - x.mean()) ** 2)  # noqa: E731
    return dict(mean=m, var=c[0], std=c[0] ** .5, skew=c[1] / c[0] ** 1.5 if c[0] else 0, kurtosis=c[2] / c[0] ** 2 - 3 if c[0] else 0, len=n,
                duration=T, len_weighted=h * n, gaps_squared=(D ** 2).sum(), var_div_duration=c[0] / T, var_div_len=c[0] / n,
                n_peaks=peaks(v), smooth10_n_peaks=peaks(smooth(10)), smooth20_n_peaks=peaks(smooth(20)), diff_peaks=peaks(d1),
                diff2_peaks=peaks(d2), diff_var=var(d1), diff2_var=var(d2))
