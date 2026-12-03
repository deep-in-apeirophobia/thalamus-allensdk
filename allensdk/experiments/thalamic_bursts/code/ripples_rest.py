"""Ripple-triggered thalamic burst rates restricted to rest (follow-up droplet).

probe.py detected CA1 ripple-band events over the whole session; 63% fell during running, where
high-frequency power from other sources passes the same threshold. Awake sharp-wave ripples occur
mostly at rest, so here only events with running speed < 2 cm/s (+-1 s) are kept, and burst rates
around them are normalised by each type's rate during rest rather than over the whole session.

Writes results/probe/ripples_rest.csv (per session) and ripples_rest_curves.csv (mean and 95% CI).
"""

from __future__ import annotations

import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe as P  # noqa: E402

WORK, RESULTS = P.WORK, Path(os.environ.get("BURST_RESULTS", HERE.parent / "results"))
EDGES = np.arange(-1.0, 1.0 + 1e-9, 0.02)


def one(sid: int):
    lp = WORK / "lfp" / f"{sid}.npz"
    if not lp.exists():
        return None
    z = np.load(lp)
    if "CA1" not in z.files:
        return None
    t0, fs = float(z["t0"]), float(z["fs"])
    from scipy.signal import butter, hilbert, sosfiltfilt
    sos = butter(3, [150, 250], btype="band", fs=fs, output="sos")
    e = np.abs(hilbert(sosfiltfilt(sos, z["CA1"].astype(np.float64)))).astype(np.float32)
    s = P.load(sid)
    lo, hi = s.analysis_window()
    beh = P.Behavior(s)
    # z-score the envelope on rest samples only, so running does not set the scale
    tt = t0 + np.arange(len(e)) / fs
    speed = np.interp(tt, beh.run_t, beh.run_v)
    rest_s = speed < 2
    ez = (e - e[rest_s].mean()) / e[rest_s].std()
    rip = P.ripples(np.convolve(ez, np.ones(10) / 10, "same"), fs, t0)
    rip = rip[(rip > lo + 1) & (rip < hi - 1)]
    sp = np.interp(rip[:, None] + np.linspace(-1, 1, 21), beh.run_t, beh.run_v)
    rip = rip[(sp < 2).all(1)]
    lab = pd.read_parquet(WORK / "labels" / f"{sid}.parquet", columns=["group", "type", "t_start", "run_speed"])
    rest_time = float((np.diff(tt[::1250]) * (speed[::1250][:-1] < 2)).sum())
    rows, curves = [dict(session=sid, n_rest_ripples=len(rip), rest_s=rest_time,
                         rate_per_min=60 * len(rip) / max(rest_time, 1))], []
    if len(rip) < 20 or rest_time < 120:
        return rows, curves
    for src in P.SOURCES:
        for ty in range(P.N_TYPES):
            t = np.sort(lab.t_start[(lab.group == src) & (lab.type == ty)].to_numpy())
            rest_n = int(((lab.group == src) & (lab.type == ty) & (lab.run_speed < 2)).sum())
            if rest_n < 20:
                continue
            h = np.zeros(len(EDGES) - 1)
            for r in rip:
                a, b = np.searchsorted(t, [r - 1.0, r + 1.0])
                h += np.histogram(t[a:b] - r, EDGES)[0]
            base = rest_n / rest_time
            curves.append(dict(session=sid, src=src, type=ty, ratio=(h / (len(rip) * 0.02) / base).astype(np.float32)))
    return rows, curves


def main() -> None:
    sel = pd.read_csv(RESULTS / "sessions_selected.csv")
    sids = sel.ecephys_session_id[~sel.thalamus_histology_flag].astype(int).tolist()
    rows, curves = [], []
    with Pool(int(os.environ.get("N_PROC", "4"))) as pool:
        for res in pool.imap_unordered(one, sids):
            if res:
                rows += res[0]
                curves += res[1]
    out = RESULTS / "probe"
    pd.DataFrame(rows).to_csv(out / "ripples_rest.csv", index=False)
    rng = np.random.default_rng(0)
    t = (EDGES[:-1] + EDGES[1:]) / 2
    summ = []
    cv = pd.DataFrame(curves)
    for (src, ty), g in cv.groupby(["src", "type"]):
        m = np.vstack(g.ratio.to_numpy())
        if len(m) < 5:
            continue
        bs = np.nanmean(m[rng.integers(0, len(m), (1000, len(m)))], 1)
        for k in range(len(t)):
            summ.append(dict(src=src, type=ty, t=t[k], mean=float(np.nanmean(m[:, k])),
                             lo=float(np.nanpercentile(bs[:, k], 2.5)), hi=float(np.nanpercentile(bs[:, k], 97.5)),
                             n=len(m)))
        pre = m[:, (t > -0.3) & (t < -0.05)].mean(1)
        post = m[:, (t > 0.05) & (t < 0.3)].mean(1)
        summ.append(dict(src=src, type=ty, t=np.nan, mean=float(np.nanmean(pre)), lo=float(np.nanmean(post)),
                         hi=np.nan, n=len(m)))
    pd.DataFrame(summ).to_csv(out / "ripples_rest_curves.csv", index=False)
    print(len(rows), "sessions", sum(r["n_rest_ripples"] for r in rows), "rest ripples", flush=True)


if __name__ == "__main__":
    main()
