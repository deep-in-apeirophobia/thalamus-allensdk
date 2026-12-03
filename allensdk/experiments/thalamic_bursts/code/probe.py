"""Thalamic bursts as a probe of activity elsewhere in the brain (follow-up droplet).

Per session (all 75; the summary drops the 13 histology-flagged ones):

1. Burst-triggered population activity. For each source region x burst type x context, the mean
   firing rate per unit of 10 target regions in a +-1 s window (10-ms bins) and a -50..+100 ms
   window (1-ms bins). Every burst has a control time at the same phase of the stimulus cycle
   (same offset after a stimulus onset 2-6 presentations earlier or later in the same block); in
   the spontaneous block the control is a random shift of 3-30 s inside the block. When the
   target is the source region, the bursting unit's own spikes are removed.
   Contexts: `all` (every block) and `spont` (the 5-min gray-screen block: no stimulus at all).
2. Burst-triggered behaviour: running speed, pupil, lick rate and saccade rate, +-5 s.
3. LFP (sessions with an LFP file): burst-triggered LFP and band envelopes (delta 1-4, theta 6-10,
   beta 15-30, gamma 30-80, ripple 150-250 Hz) in visual cortex, CA1 and thalamus; CA1 ripple
   detection and ripple-triggered burst rates.
4. Decoding: 1-s and 10-s bins. Ridge regression with 10 contiguous cross-validation folds
   predicts each target (regional firing rates, cortical synchrony, LFP band power, behaviour)
   from burst counts by type (B), untyped event counts (U), thalamic firing rates (R) or R + B.
   A circularly shifted copy of the targets gives the null.
5. Examples for the burst gallery and a 1-s summary series for a session-at-a-glance figure.

Writes work/probe/<sid>.npz and work/probe/<sid>_*.parquet; summarize_probe.py aggregates them.
"""

from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from regions import THALAMUS_GROUPS  # noqa: E402
from session import Behavior, load  # noqa: E402
from timing import log_timing  # noqa: E402

ROOT = HERE.parent
WORK = Path(os.environ.get("BURST_WORK", ROOT / "work"))
N_PROC = int(os.environ.get("N_PROC", "3"))

SOURCES = THALAMUS_GROUPS
TARGETS = ["VISp", "VIS_higher", "SC_MRN", "other_midbrain", "hippocampus"] + THALAMUS_GROUPS
CONTEXTS = ["all", "spont"]
N_TYPES = 7
CAP = 3000
DT, HALF = 0.010, 100            # +-1 s at 10 ms
FDT, F_LO, F_HI = 0.001, -50, 100  # -50..+100 ms at 1 ms
BDT, BHALF = 0.1, 50             # behaviour +-5 s at 100 ms
LFP_HALF = 625                   # +-0.5 s raw LFP at 1250 Hz (stored decimated x5)
BANDS = {"delta": (1, 4), "theta": (6, 10), "beta": (15, 30), "gamma": (30, 80), "ripple": (150, 250)}
MIN_UNITS = 5


# ------------------------------------------------------------------ helpers
def series(times: np.ndarray, lo: float, n: int, dt: float, dtype=np.int32) -> np.ndarray:
    idx = np.floor((times - lo) / dt).astype(np.int64)
    idx = idx[(idx >= 0) & (idx < n)]
    return np.bincount(idx, minlength=n).astype(dtype)


def triggered(x: np.ndarray, t: np.ndarray, lo: float, dt: float, a: int, b: int) -> tuple[np.ndarray, int]:
    """Mean of x[i + a : i + b] over event bins i; events whose window leaves x are dropped."""
    i = np.floor((t - lo) / dt).astype(np.int64)
    i = i[(i + a >= 0) & (i + b <= len(x))]
    if not len(i):
        return np.full(b - a, np.nan, np.float32), 0
    return x[i[:, None] + np.arange(a, b)].mean(0).astype(np.float32), len(i)


def control_times(ev: pd.DataFrame, stim: pd.DataFrame, blocks: pd.DataFrame, rng) -> np.ndarray:
    """Same phase of the stimulus cycle 2-6 presentations away, or a 3-30 s shift in spontaneous blocks."""
    out = np.full(len(ev), np.nan)
    t = ev.t_start.to_numpy()
    bid = ev.block_id.to_numpy()
    for b in np.unique(bid):
        m = bid == b
        on = np.sort(stim.start_time[stim.stimulus_block == b].to_numpy())
        tb = t[m]
        if len(on) >= 20:
            k = np.searchsorted(on, tb, side="right") - 1
            k = np.clip(k, 0, len(on) - 1)
            phase = tb - on[k]
            j = rng.choice([-6, -5, -4, -3, -2, 2, 3, 4, 5, 6], size=len(tb))
            kk = k + j
            kk = np.where((kk < 0) | (kk >= len(on)), k - j, kk)
            out[m] = on[np.clip(kk, 0, len(on) - 1)] + phase
        else:
            s, e = blocks.loc[b, "start"], blocks.loc[b, "end"]
            d = rng.uniform(3, 30, len(tb)) * rng.choice([-1, 1], len(tb))
            c = tb + d
            c = np.where((c < s) | (c > e), tb - d, c)
            out[m] = np.clip(c, s, e)
    return out


def own_unit_peth(s, ev: pd.DataFrame, lo_w: float, dt: float, nb: int) -> np.ndarray:
    """Summed spike counts of each event's own unit around the event (to subtract from its region)."""
    acc = np.zeros(nb)
    for uid, g in ev.groupby("unit_id"):
        sp = s.spikes(uid)
        for t in g.t_start.to_numpy():
            a, b = np.searchsorted(sp, [t + lo_w, t + lo_w + nb * dt])
            if b > a:
                acc += np.bincount(((sp[a:b] - t - lo_w) / dt).astype(int).clip(0, nb - 1), minlength=nb)
    return acc


def band_envelopes(x: np.ndarray, fs: float) -> dict:
    out = {}
    for name, (f1, f2) in BANDS.items():
        sos = butter(3, [f1, f2], btype="band", fs=fs, output="sos")
        out[name] = np.abs(hilbert(sosfiltfilt(sos, x.astype(np.float64)))).astype(np.float32)
    return out


def on_grid(x: np.ndarray, t0: float, fs: float, lo: float, n: int, dt: float) -> np.ndarray:
    """Block-average a regularly sampled trace onto the lo + k*dt grid (length n)."""
    grid = lo + (np.arange(n) + 0.5) * dt
    cs = np.r_[0.0, np.cumsum(x, dtype=np.float64)]
    a = np.clip(((grid - dt / 2 - t0) * fs).astype(np.int64), 0, len(x))
    b = np.clip(((grid + dt / 2 - t0) * fs).astype(np.int64), 0, len(x))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > a, (cs[b] - cs[a]) / (b - a), np.nan).astype(np.float32)


def ripples(env_z: np.ndarray, fs: float, t0: float) -> np.ndarray:
    """CA1 ripple peaks: ripple-band envelope z > 3 for >= 15 ms with a peak z > 5."""
    above = env_z > 3
    d = np.diff(np.r_[0, above.astype(np.int8), 0])
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    keep = (en - st) >= int(0.015 * fs)
    peaks = []
    for a, b in zip(st[keep], en[keep]):
        k = a + int(np.argmax(env_z[a:b]))
        if env_z[k] > 5:
            peaks.append(t0 + k / fs)
    p = np.array(peaks)
    return p[np.r_[True, np.diff(p) > 0.05]] if len(p) else p


def cv_r2(X: np.ndarray, y: np.ndarray, folds: int = 10) -> float:
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    n = len(y)
    if n < 200 or np.nanstd(y) == 0:
        return np.nan
    pred = np.empty(n)
    edges = np.linspace(0, n, folds + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        tr = np.r_[0:a, b:n]
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 11)))
        m.fit(X[tr], y[tr])
        pred[a:b] = m.predict(X[a:b])
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


# ------------------------------------------------------------------ per session
def analyze(sid: int) -> None:
    rng = np.random.default_rng(sid)
    s = load(sid)
    lo, hi = s.analysis_window()
    n10, n1 = int((hi - lo) / DT), int((hi - lo) / FDT)
    beh = Behavior(s)
    blocks = s.blocks
    lab = pd.read_parquet(WORK / "labels" / f"{sid}.parquet")
    lab = lab[lab.group.isin(SOURCES)]
    qc = s.units[s.units.qc & s.units.index.map(s.has_spikes)]
    n_units = qc.group.value_counts().to_dict()

    pop10, pop1 = {}, {}
    for g in TARGETS:
        if n_units.get(g, 0) < MIN_UNITS:
            continue
        sp = np.concatenate([s.spikes(u) for u in qc.index[qc.group == g]])
        pop10[g] = series(sp, lo, n10, DT)
        pop1[g] = series(sp, lo, n1, FDT, np.int16)
        del sp

    # LFP
    lfp_path = WORK / "lfp" / f"{sid}.npz"
    env10, lfp_raw, rip = {}, {}, np.array([])
    if lfp_path.exists():
        z = np.load(lfp_path)
        t0, fs = float(z["t0"]), float(z["fs"])
        for ch in ("VIS", "CA1", "TH"):
            if ch not in z.files:
                continue
            x = z[ch]
            lfp_raw[ch] = (x, t0, fs)
            for band, e in band_envelopes(x, fs).items():
                if band == "ripple" and ch == "CA1":
                    ez = (e - e.mean()) / e.std()
                    rip = ripples(np.convolve(ez, np.ones(10) / 10, "same"), fs, t0)
                    rip = rip[(rip > lo) & (rip < hi)]
                g = on_grid(e, t0, fs, lo, n10, DT)
                env10[f"{ch}_{band}"] = (g - np.nanmean(g)) / np.nanstd(g)

    arrays, rows = {}, []
    # 1-3. triggered averages
    for src in SOURCES:
        if n_units.get(src, 0) < MIN_UNITS:
            continue
        for ty in range(N_TYPES):
            for ctx in CONTEXTS:
                ev = lab[(lab.group == src) & (lab.type == ty)]
                if ctx == "spont":
                    ev = ev[ev.block == "spontaneous"]
                if len(ev) < 20:
                    continue
                if len(ev) > CAP:
                    ev = ev.iloc[np.sort(rng.choice(len(ev), CAP, replace=False))]
                tb = ev.t_start.to_numpy()
                tc = control_times(ev, s.stim, blocks, rng)
                key = f"{src}|{ty}|{ctx}"
                rows.append(dict(kind="n_events", key=key, src=src, type=ty, ctx=ctx, n=len(ev)))
                for g, x in pop10.items():
                    m_b, nb = triggered(x, tb, lo, DT, -HALF, HALF)
                    m_c, _ = triggered(x, tc[np.isfinite(tc)], lo, DT, -HALF, HALF)
                    f_b, _ = triggered(pop1[g], tb, lo, FDT, F_LO, F_HI)
                    f_c, _ = triggered(pop1[g], tc[np.isfinite(tc)], lo, FDT, F_LO, F_HI)
                    if g == src:  # remove the bursting unit's own spikes
                        m_b = m_b - own_unit_peth(s, ev, -HALF * DT, DT, 2 * HALF) / max(nb, 1)
                        f_b = f_b - own_unit_peth(s, ev, F_LO * FDT, FDT, F_HI - F_LO) / max(nb, 1)
                        nu = n_units[g] - 1
                    else:
                        nu = n_units[g]
                    arrays[f"peth|{key}|{g}|burst"] = (m_b / (nu * DT)).astype(np.float32)
                    arrays[f"peth|{key}|{g}|control"] = (m_c / (nu * DT)).astype(np.float32)
                    arrays[f"fine|{key}|{g}|burst"] = (f_b / (nu * FDT)).astype(np.float32)
                    arrays[f"fine|{key}|{g}|control"] = (f_c / (nu * FDT)).astype(np.float32)
                for name, x in env10.items():
                    arrays[f"env|{key}|{name}|burst"] = triggered(x, tb, lo, DT, -HALF, HALF)[0]
                    arrays[f"env|{key}|{name}|control"] = triggered(x, tc[np.isfinite(tc)], lo, DT, -HALF, HALF)[0]
                if ctx == "all":
                    for ch, (x, t0, fs) in lfp_raw.items():
                        for lbl, tt in (("burst", tb), ("control", tc[np.isfinite(tc)])):
                            m, _ = triggered(x, tt, t0, 1 / fs, -LFP_HALF, LFP_HALF)
                            arrays[f"lfp|{key}|{ch}|{lbl}"] = m.reshape(-1, 5).mean(1)
                    for lbl, tt in (("burst", tb), ("control", tc[np.isfinite(tc)])):
                        rel = np.arange(-BHALF, BHALF + 1) * BDT
                        q = tt[:, None] + rel
                        run = np.interp(q, beh.run_t, beh.run_v, left=np.nan, right=np.nan)
                        pup = np.interp(q, beh.eye_t, beh.pupil_z, left=np.nan, right=np.nan)
                        arrays[f"beh|{key}|run|{lbl}"] = np.nanmean(run, 0).astype(np.float32)
                        arrays[f"beh|{key}|pupil|{lbl}"] = np.nanmean(pup, 0).astype(np.float32)
                        for nm, evt in (("lick", beh.licks), ("saccade", beh.saccades)):
                            h = np.zeros(2 * BHALF + 1)
                            for x0 in tt:
                                a, b = np.searchsorted(evt, [x0 - (BHALF + 0.5) * BDT, x0 + (BHALF + 0.5) * BDT])
                                if b > a:
                                    h += np.bincount(np.round((evt[a:b] - x0) / BDT).astype(int) + BHALF,
                                                     minlength=2 * BHALF + 1)[: 2 * BHALF + 1]
                            arrays[f"beh|{key}|{nm}|{lbl}"] = (h / (len(tt) * BDT)).astype(np.float32)

    # ripple-triggered burst rates (all events, not capped)
    if len(rip):
        rows.append(dict(kind="ripples", n=len(rip), rate_hz=len(rip) / (hi - lo),
                         running_frac=float(np.nanmean(np.interp(rip, beh.run_t, beh.run_v) > 5))))
        edges = np.arange(-1.0, 1.0 + 1e-9, 0.02)
        for src in SOURCES:
            if n_units.get(src, 0) < MIN_UNITS:
                continue
            for ty in range(N_TYPES):
                t = np.sort(lab.t_start[(lab.group == src) & (lab.type == ty)].to_numpy())
                if len(t) < 20:
                    continue
                h = np.zeros(len(edges) - 1)
                for r in rip:
                    a, b = np.searchsorted(t, [r - 1.0, r + 1.0])
                    h += np.histogram(t[a:b] - r, edges)[0]
                base = len(t) / (hi - lo)
                arrays[f"ripxc|{src}|{ty}"] = (h / (len(rip) * 0.02) / base).astype(np.float32)

    # 4. decoding and correlation maps
    for bin_s in (1.0, 10.0):
        edges = np.arange(lo, hi - bin_s, bin_s)
        nb = len(edges)
        st = beh.at(edges + bin_s / 2)
        ok = (~st.invalid.to_numpy()) & (st.block.to_numpy() != "between")
        feats_b, feats_u, feats_r, names_b = [], [], [], []
        for src in SOURCES:
            nu = n_units.get(src, 0)
            if nu < MIN_UNITS:
                continue
            sub = lab[lab.group == src]
            for ty in range(N_TYPES):
                c = series(sub.t_start[sub.type == ty].to_numpy(), lo, nb, bin_s)
                feats_b.append(np.sqrt(c / nu))
                names_b.append(f"{src}|{ty}")
            feats_u.append(np.sqrt(series(sub.t_start.to_numpy(), lo, nb, bin_s) / nu))
            sp = np.concatenate([s.spikes(u) for u in qc.index[qc.group == src]])
            feats_r.append(np.sqrt(series(sp, lo, nb, bin_s) / nu))
        if not feats_b:
            continue
        B, U, R = np.array(feats_b).T, np.array(feats_u).T, np.array(feats_r).T
        targets = {}
        for g in ["VISp", "VIS_higher", "SC_MRN", "other_midbrain", "hippocampus"]:
            if g in pop10:
                k = int(round(bin_s / DT))
                targets[f"rate_{g}"] = pop10[g][: nb * k].reshape(nb, k).sum(1) / (n_units[g] * bin_s)
        vis = [g for g in ("VISp", "VIS_higher") if g in pop10]
        if vis:
            k2 = int(round(bin_s / 0.02))
            c20 = sum(pop10[g][: (len(pop10[g]) // 2) * 2].reshape(-1, 2).sum(1) for g in vis)[: nb * k2]
            c20 = c20.reshape(nb, k2).astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                targets["cortex_synchrony"] = c20.var(1) / c20.mean(1)
        for name in ("VIS_delta", "VIS_gamma", "CA1_theta", "TH_delta"):
            if name in env10:
                k = int(round(bin_s / DT))
                targets[name] = np.nanmean(env10[name][: nb * k].reshape(nb, k), 1)
        if len(rip):
            targets["CA1_ripples"] = series(rip, lo, nb, bin_s).astype(float)
        targets["run_speed"] = st.run_speed.to_numpy()
        targets["pupil"] = st.pupil_z.to_numpy()
        targets["licks"] = series(beh.licks, lo, nb, bin_s).astype(float)
        targets["saccades"] = series(beh.saccades, lo, nb, bin_s).astype(float)
        shift = nb // 2
        for tname, y in targets.items():
            m = ok & np.isfinite(y)
            if m.sum() < 200:
                continue
            yy = y[m]
            r = dict(kind="decode", bin_s=bin_s, target=tname, n_bins=int(m.sum()))
            for mname, X in (("B", B), ("U", U), ("R", R), ("RB", np.c_[R, B])):
                r[mname] = cv_r2(X[m], yy)
            r["B_null"] = cv_r2(B[m], np.roll(yy, shift))
            rows.append(r)
            if bin_s == 1.0:
                for j, nm in enumerate(names_b):
                    x = B[m, j]
                    if np.std(x) > 0:
                        rows.append(dict(kind="corr", target=tname, feature=nm, rho=float(spearmanr(x, yy)[0])))
        if bin_s == 1.0:
            glance = pd.DataFrame({"t": edges, "ok": ok, "block": st.block.to_numpy(), "running": st.running.to_numpy(),
                                   **{k: np.asarray(v, np.float32) for k, v in targets.items()}})
            allc = lab.groupby("type").t_start.apply(lambda t: series(t.to_numpy(), lo, nb, bin_s))
            for ty, c in allc.items():
                glance[f"n_type{ty}"] = c.astype(np.int32)
            glance.to_parquet(WORK / "probe" / f"{sid}_glance.parquet")

    # 5. gallery examples
    ex = []
    for ty in range(N_TYPES):
        sub = lab[lab.type == ty]
        for i in rng.choice(len(sub), min(3, len(sub)), replace=False) if len(sub) else []:
            e = sub.iloc[i]
            sp, amp = s.spikes(e.unit_id), s.amplitudes(e.unit_id)
            a, b = np.searchsorted(sp, [e.t_start - 0.3, e.t_start + 0.3])
            ref = np.nanmedian(amp) if np.isfinite(amp).any() else np.nan
            ex.append(dict(session=sid, unit_id=int(e.unit_id), group=e.group, type=ty, t=float(e.t_start),
                           n_spikes=int(e.n_spikes), block=e.block, running=bool(e.running),
                           pupil_z=float(e.pupil_z), rel=(sp[a:b] - e.t_start).round(5).tolist(),
                           amp=(amp[a:b] / ref).round(3).tolist()))
    t5 = lab[(lab.type == 5)].sort_values("sync_thal", ascending=False).head(1)
    if len(t5):
        e = t5.iloc[0]
        snap = []
        for uid, u in qc.iterrows():
            if u.group not in TARGETS:
                continue
            sp = s.spikes(uid)
            a, b = np.searchsorted(sp, [e.t_start - 0.5, e.t_start + 0.5])
            snap.append(dict(unit_id=int(uid), group=u.group, depth=float(u.get("probe_vertical_position", np.nan)),
                             probe=str(u.get("probe_id", "")), rel=(sp[a:b] - e.t_start).round(5).tolist()))
        (WORK / "probe" / f"{sid}_snapshot.json").write_text(json.dumps(dict(
            session=sid, unit_id=int(e.unit_id), group=e.group, t=float(e.t_start), sync_thal=int(e.sync_thal),
            block=e.block, running=bool(e.running), units=snap)))
    (WORK / "probe" / f"{sid}_examples.json").write_text(json.dumps(ex))
    np.savez_compressed(WORK / "probe" / f"{sid}.npz", **arrays)
    pd.DataFrame(rows).assign(session=sid).to_parquet(WORK / "probe" / f"{sid}_rows.parquet")


def _run(sid):
    with log_timing("probe_session", session=sid, run="probe"):
        try:
            analyze(sid)
            return sid, "ok"
        except Exception as exc:  # noqa: BLE001
            import traceback
            return sid, "error " + traceback.format_exc()[-1500:]


def main() -> None:
    (WORK / "probe").mkdir(parents=True, exist_ok=True)
    sids = [int(a) for a in sys.argv[1:]] or sorted(int(p.stem) for p in (WORK / "labels").glob("*.parquet"))
    if os.environ.get("SKIP_EXISTING"):
        sids = [s for s in sids if not (WORK / "probe" / f"{s}_rows.parquet").exists()]
    with Pool(N_PROC) as pool:
        for sid, status in pool.imap_unordered(_run, sids):
            print(sid, status, flush=True)


if __name__ == "__main__":
    main()
