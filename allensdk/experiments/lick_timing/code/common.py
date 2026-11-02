"""Shared constants and helpers for the lick-timing analyses (run on the droplet)."""
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path("/root/work/lick_timing")
CACHE = WORK / "cache"
RES = WORK / "results"
PER = WORK / "per_session"
FIG = WORK / "figs"
for p in (RES, PER, FIG):
    p.mkdir(parents=True, exist_ok=True)

SESS = pd.read_csv("/data/vbn/sessions_selected.csv", index_col="ecephys_session_id")
# 1077711823: 13 hits / 278 misses and never engaged (reward rate < 2/min throughout)
EXCLUDED = [1077711823]
FLAGGED = list(SESS.index[SESS.thalamus_histology_flag])
TASK_SESSIONS = [s for s in SESS.index if s not in EXCLUDED]

THAL = ["LGd", "LP", "MG", "post_thal", "other_thal"]
GROUPS = ["LGd", "LP", "VISp", "VIS_higher", "SC_MRN", "MG", "post_thal", "other_thal"]
COLORS = {
    "LGd": "#2a78d6", "LP": "#eb6834", "VISp": "#1baf7a", "VIS_higher": "#eda100",
    "MG": "#e87ba4", "SC_MRN": "#008300", "other_thal": "#6250d6", "post_thal": "#6250d6",
    "hippocampus": "#e34948", "ref": "#8a8984",
}
LABELS = {"LGd": "LGd", "LP": "LP", "VISp": "VISp", "VIS_higher": "Higher visual",
          "SC_MRN": "SC/MRN", "MG": "MG", "post_thal": "Posterior thal.", "other_thal": "Other thal."}


def sessions_for(group, include_flagged=False):
    """Session set used for a region: thalamic groups drop histology-flagged sessions by default."""
    out = TASK_SESSIONS
    if group in THAL and not include_flagged:
        out = [s for s in out if s not in FLAGGED]
    return out


def load(sid):
    return np.load(CACHE / f"{sid}.npz", allow_pickle=True)


def flash_t(d):
    w, b = d["flash_win"], float(d["bin"])
    return np.arange(w[0], w[1] - b / 2, b) + b / 2  # bin centres


def lick_t(d):
    w, b = d["lick_win"], float(d["bin"])
    return np.arange(w[0], w[1] - b / 2, b) + b / 2


def gauss_smooth(x, sigma_bins, axis=-1):
    if sigma_bins <= 0:
        return x
    r = int(np.ceil(4 * sigma_bins))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_bins) ** 2)
    k /= k.sum()
    pad = [(0, 0)] * x.ndim
    pad[axis] = (r, r)
    xp = np.pad(x, pad, mode="edge")
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), axis, xp)


def pop_psth(C, trial_mask, bin_size, sigma_bins=1.0):
    """Population PSTH (Hz): mean over units of the trial-averaged rate. C: (units, trials, bins)."""
    if C is None or C.shape[0] == 0 or trial_mask.sum() == 0:
        return None
    r = C[:, trial_mask].mean(axis=1).mean(axis=0) / bin_size
    return gauss_smooth(r, sigma_bins)


def onset_latency(x, t, base=(-0.2, 0.0), k=3.0, sustain=0.010, search=(0.0, 0.15)):
    """First time in `search` where x stays above baseline mean + k*SD for `sustain` seconds."""
    dt = t[1] - t[0]
    b = x[(t >= base[0]) & (t < base[1])]
    thr = b.mean() + k * b.std()
    ns = max(1, int(round(sustain / dt)))
    above = x > thr
    for i in np.where((t >= search[0]) & (t < search[1]))[0]:
        if above[i:i + ns].all():
            return t[i]
    return np.nan


def halfmax_latency(x, t, base=(-0.2, 0.0), k=3.0, sustain=0.010, search=(0.0, 0.15)):
    """Time the baseline-subtracted response first reaches, and stays for `sustain` s at, half its
    peak within `search` (the peak must exceed k*SD of the baseline)."""
    dt = t[1] - t[0]
    b = x[(t >= base[0]) & (t < base[1])]
    y = x - b.mean()
    m = np.where((t >= search[0]) & (t < search[1]))[0]
    ip = m[np.argmax(y[m])]
    if y[ip] < k * b.std():
        return np.nan
    ns = max(1, int(round(sustain / dt)))
    above = y >= 0.5 * y[ip]
    for i in range(m[0], ip + 1):
        if above[i:i + ns].all() or i == ip:
            return t[i]
    return np.nan


def boot_ci(vals, stat=np.nanmedian, B=5000, seed=0, alpha=0.05):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan, 0
    rng = np.random.default_rng(seed)
    bs = np.array([stat(rng.choice(v, len(v))) for _ in range(B)])
    return stat(v), np.nanpercentile(bs, 100 * alpha / 2), np.nanpercentile(bs, 100 * (1 - alpha / 2)), len(v)


def dprime(h, n_go, f, n_catch):
    from scipy.stats import norm
    hr = (h + 0.5) / (n_go + 1)
    fr = (f + 0.5) / (n_catch + 1)
    return norm.ppf(hr) - norm.ppf(fr)
