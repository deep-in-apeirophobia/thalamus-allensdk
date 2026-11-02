"""Per-session behaviour, change-aligned PSTHs, lick-aligned activity and RT links.

Writes /root/work/lick_timing/per_session/psth_<sid>.npz (one per session).

Usage:  OMP_NUM_THREADS=2 python analyze.py [sid ...]
"""
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from common import (GROUPS, PER, SESS, dprime, flash_t, gauss_smooth, halfmax_latency, lick_t, load,
                    onset_latency, pop_psth)

warnings.filterwarnings("ignore", category=RuntimeWarning)
N_MATCH, N_DRAWS = 10, 20
MIN_UNITS = 5
# a-priori early-response windows (s) for single-trial magnitude, from the reference latencies
MAG_WIN = {"LGd": (0.03, 0.13), "LP": (0.03, 0.13), "VISp": (0.03, 0.13), "VIS_higher": (0.04, 0.14),
           "SC_MRN": (0.05, 0.15), "MG": (0.03, 0.13), "post_thal": (0.03, 0.13), "other_thal": (0.03, 0.13)}
LAT_WIN = (0.0, 0.15)


def rebin(x, f=5):
    n = x.shape[-1] // f * f
    return x[..., :n].reshape(x.shape[:-1] + (n // f, f)).mean(-1)


def flash_index(lick_rel, lick_typ, tl, tf):
    """For each lick event and lick-window bin: which kernel applies (0 repeat, 1 change, -1 none)
    and the kernel bin index (time since the most recent flash)."""
    dt = tf[1] - tf[0]
    i0 = np.searchsorted(tf, 0.0)  # first bin with centre >= 0
    typ = np.full((lick_rel.shape[0], len(tl)), -1)
    idx = np.zeros((lick_rel.shape[0], len(tl)), int)
    for e in range(lick_rel.shape[0]):
        ok = np.isfinite(lick_rel[e])
        fr, ty = lick_rel[e][ok], lick_typ[e][ok]
        if len(fr) == 0:
            continue
        j = np.searchsorted(fr, tl, side="right") - 1
        jj = np.clip(j, 0, None)
        tau = tl - fr[jj]
        v = (j >= 0) & (tau < 0.75 - dt) & (ty[jj] != 2)
        typ[e, v] = np.where(ty[jj][v] == 1, 1, 0)
        idx[e, v] = i0 + (tau[v] / dt).astype(int)
    return typ, idx


def predicted_visual(typ, idx, k_rep, k_chg):
    """Flash-locked prediction (events, bins): kernel of the most recent flash, NaN where undefined."""
    kc = k_chg if k_chg is not None else np.full_like(k_rep, np.nan)
    return np.where(typ == 0, k_rep[idx], np.where(typ == 1, kc[idx], np.nan))


def partial_spearman(x, y, Z):
    """Spearman correlation of x and y after regressing the ranks of both on the ranks of Z."""
    ok = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(Z), axis=1)
    if ok.sum() < 10:
        return np.nan
    rx, ry = rankdata(x[ok]), rankdata(y[ok])
    rz = np.column_stack([np.ones(ok.sum())] + [rankdata(z) for z in Z[ok].T])
    ex = rx - rz @ np.linalg.lstsq(rz, rx, rcond=None)[0]
    ey = ry - rz @ np.linalg.lstsq(rz, ry, rcond=None)[0]
    return np.corrcoef(ex, ey)[0, 1]


def analyze(sid):
    d = load(sid)
    T = pd.DataFrame.from_records(d["trials"])
    L = pd.DataFrame.from_records(d["licks"])
    B = pd.DataFrame.from_records(d["behavior"])
    tf, tl = flash_t(d), lick_t(d)
    b = float(d["bin"])
    out = dict(tf=tf, tl10=rebin(tl))

    # ---- behaviour
    eng = T.engaged.astype(bool).to_numpy()
    for tag, m in (("all", np.ones(len(T), bool)), ("eng", eng)):
        oc = T.outcome[m].value_counts()
        h, mi, fa, cr = (int(oc.get(k, 0)) for k in ("hit", "miss", "fa", "cr"))
        out[f"beh_{tag}"] = np.array([h, mi, fa, cr, h / max(h + mi, 1), fa / max(fa + cr, 1), dprime(h, h + mi, fa, fa + cr)])
    out["rt_hit"] = T.loc[T.outcome == "hit", "rt"].to_numpy()
    out["rt_hit_eng"] = T.loc[(T.outcome == "hit") & eng, "rt"].to_numpy()
    out["rt_fa"] = T.loc[T.outcome == "fa", "rt"].to_numpy()
    out["reward_lat"] = (T.loc[T.outcome == "hit", "reward_t"] - T.loc[T.outcome == "hit", "change_t"]).to_numpy()
    out["early_phase"] = L.loc[L.label == "early", "phase"].to_numpy()
    out["fa_phase"] = L.loc[L.label == "fa", "phase"].to_numpy()

    # running speed before the change, for partial correlations
    run = pd.read_parquet(f"/data/vbn/compact/{sid}/running_speed.parquet")
    rt_, rs_ = run.timestamps.to_numpy(), run.speed.to_numpy()
    T["run_pre"] = [rs_[(rt_ >= t - 0.5) & (rt_ < t)].mean() for t in T.change_t]

    go_eng = T.outcome.isin(["hit", "miss"]).to_numpy() & eng
    hit_eng = (T.outcome == "hit").to_numpy() & eng
    miss_eng = (T.outcome == "miss").to_numpy() & eng
    miss_any = (T.outcome == "miss").to_numpy()
    out["n_go_eng"] = np.array([go_eng.sum(), hit_eng.sum(), miss_eng.sum()])

    # RT tertiles among engaged hits
    rts = T.rt.to_numpy()
    q = np.nanpercentile(rts[hit_eng], [100 / 3, 200 / 3]) if hit_eng.sum() >= 15 else None
    tert = {}
    if q is not None:
        tert = {"fast": hit_eng & (rts <= q[0]), "mid": hit_eng & (rts > q[0]) & (rts <= q[1]), "slow": hit_eng & (rts > q[1])}
        out["rt_tertile_median"] = np.array([np.median(rts[m]) for m in tert.values()])

    rng = np.random.default_rng(sid % 100000)
    ktyp, kidx = flash_index(d["lick_flash_rel"], d["lick_flash_type"], tl, tf)
    for g in GROUPS:
        if f"chg_{g}" not in d.files or len(d[f"units_{g}"]) < MIN_UNITS:
            continue
        C, Cp, Cl = d[f"chg_{g}"], d[f"pre_{g}"], d[f"lick_{g}"]
        nu = C.shape[0]
        out[f"{g}_nunits"] = nu
        ps = {k: pop_psth(C, m, b) for k, m in (("all", go_eng), ("hit", hit_eng), ("miss", miss_eng))}
        ps["pre"] = pop_psth(Cp, go_eng, b)
        for k, v in ps.items():
            if v is not None and (k != "miss" or miss_eng.sum() >= 5):
                out[f"{g}_psth_{k}"] = v
        for k, m in tert.items():
            out[f"{g}_psth_{k}"] = pop_psth(C, m, b)
            out[f"{g}_onset_{k}"] = onset_latency(out[f"{g}_psth_{k}"], tf)
            out[f"{g}_half_{k}"] = halfmax_latency(out[f"{g}_psth_{k}"], tf)
        # latencies on all units
        out[f"{g}_onset"] = onset_latency(ps["all"], tf)
        out[f"{g}_half"] = halfmax_latency(ps["all"], tf)
        diff = ps["all"] - ps["pre"]
        out[f"{g}_diff"] = diff
        out[f"{g}_chg_onset"] = onset_latency(diff, tf, search=(0.0, 0.2))
        out[f"{g}_chg_half"] = halfmax_latency(diff, tf, search=(0.0, 0.2))
        # unit-matched onset
        if nu >= N_MATCH:
            on, hm = [], []
            for _ in range(N_DRAWS):
                u = rng.choice(nu, N_MATCH, replace=False)
                p = pop_psth(C[u], go_eng, b)
                on.append(onset_latency(p, tf))
                hm.append(halfmax_latency(p, tf))
            out[f"{g}_onset_N{N_MATCH}"] = np.nanmedian(on) if np.isfinite(on).sum() >= N_DRAWS / 2 else np.nan
            out[f"{g}_half_N{N_MATCH}"] = np.nanmedian(hm) if np.isfinite(hm).sum() >= N_DRAWS / 2 else np.nan

        # ---- lick-aligned: observed, flash-locked prediction, residual (per event, then mean)
        k_rep = ps["pre"]
        k_chg = pop_psth(C, miss_eng if miss_eng.sum() >= 5 else miss_any, b) if miss_any.sum() >= 5 else None
        obs = Cl.mean(axis=0) / b  # (events, bins) population rate
        obs = gauss_smooth(obs, 1.0)
        pred = predicted_visual(ktyp, kidx, k_rep, k_chg)
        res = obs - pred
        labs = L.label.to_numpy()
        for lab in ("hit", "fa", "early"):
            m = labs == lab
            if m.sum() == 0:
                continue
            out[f"{g}_lick_obs_{lab}"] = rebin(obs[m].mean(0))
            with np.errstate(invalid="ignore"):
                valid = np.isfinite(pred[m]).mean(0) >= 0.5
                r = np.where(valid, np.nanmean(res[m], axis=0), np.nan)
                pr = np.where(valid, np.nanmean(pred[m], axis=0), np.nan)
            out[f"{g}_lick_res_{lab}"] = rebin(r)
            out[f"{g}_lick_pred_{lab}"] = rebin(pr)
            out[f"n_lick_{lab}"] = int(m.sum())
        # lick-aligned by RT tertile (hits): first-lick times map to trials by value
        if tert:
            hit_lick_t = L.t.to_numpy()
            for k, m in tert.items():
                fl = T.first_lick.to_numpy()[m]
                sel = np.isin(np.round(hit_lick_t, 6), np.round(fl, 6)) & (labs == "hit")
                if sel.sum():
                    out[f"{g}_lick_obs_{k}"] = rebin(obs[sel].mean(0))

        # ---- single-trial link to RT (engaged hits)
        if hit_eng.sum() >= 15:
            Ch = C[:, hit_eng].astype(np.float32)
            w = MAG_WIN[g]
            mag = Ch[:, :, (tf >= w[0]) & (tf < w[1])].sum(axis=(0, 2))
            base = Ch[:, :, tf < 0].sum(axis=(0, 2))
            # median spike time of the pooled population in [0, 150] ms (single-trial latency index)
            win = (tf >= LAT_WIN[0]) & (tf < LAT_WIN[1])
            cs = np.cumsum(Ch[:, :, win].sum(0), axis=1)
            tot = cs[:, -1]
            lat = np.array([tf[win][np.searchsorted(c, c[-1] / 2)] if c[-1] >= 5 else np.nan for c in cs])
            rt_h = rts[hit_eng]
            Z = np.column_stack([T.change_t.to_numpy()[hit_eng], T.run_pre.to_numpy()[hit_eng]])
            out[f"{g}_rho"] = np.array([
                spearmanr(mag, rt_h).correlation, partial_spearman(mag, rt_h, Z),
                spearmanr(lat, rt_h, nan_policy="omit").correlation, partial_spearman(lat, rt_h, Z),
                spearmanr(base, rt_h).correlation, partial_spearman(base, rt_h, Z),
                spearmanr(mag - base * (w[1] - w[0]) / 0.25, rt_h).correlation,
            ])
            out[f"{g}_n_tot_spikes"] = np.nanmean(tot)
    np.savez_compressed(PER / f"psth_{sid}.npz", **out)
    print(sid, "done", out["beh_all"].round(2), out["n_go_eng"], flush=True)


if __name__ == "__main__":
    sids = [int(x) for x in sys.argv[1:]] or list(SESS.index)
    for sid in sids:
        analyze(sid)
