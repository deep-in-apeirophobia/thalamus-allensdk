"""Burst-type rates per behavioural state, with sessions as the unit of replication.

    python behaviour.py

Reads work/occ_types (1-s bins with per-type event counts), work/trigger (10-ms stimulus-trigger
states) and work/peri (saccade and lick-bout aligned counts) written by label_events.py.

Rate = events / (QC units x seconds in the state), per session x region x type. Sessions with the
thalamus histology flag are left out of the main tables (`flagged` sensitivity tables add them).
Comparisons are paired across sessions: Wilcoxon signed-rank on log rate ratios, geometric-mean
ratio with a bootstrap 95% CI over sessions, Benjamini-Hochberg FDR within each family.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from regions import THALAMUS_GROUPS as THAL  # noqa: E402
from timing import log_timing  # noqa: E402

ROOT = HERE.parent
WORK, RESULTS = ROOT / "work", ROOT / "results"
SEL = pd.read_csv(RESULTS / "sessions_selected.csv").set_index("ecephys_session_id")
FLAGGED = set(int(s) for s in SEL.index[SEL.thalamus_histology_flag.astype(bool)])
RNG = np.random.default_rng(0)
MIN_SECONDS = 60  # a session enters a comparison only with >= 60 s in each state
MIN_N = int(os.environ.get("MIN_N", "5"))  # minimum sessions per test (lower only for smoke tests)
ALL = "all_thal"


def n_types():
    return int(json.loads((RESULTS / "consensus_summary.json").read_text())["k"])


def load_occ():
    parts = []
    for p in sorted((WORK / "occ_types").glob("*.parquet")):
        o = pd.read_parquet(p)
        o = o[~o.invalid & (o.block != "between") & np.isfinite(o.run_speed)]
        parts.append(o)
    occ = pd.concat(parts, ignore_index=True)
    occ["flagged"] = occ.session.isin(FLAGGED)
    occ["engaged"] = np.where(occ.block == "active", np.where(occ.rewards_last_2min >= 2, "engaged", "disengaged"), "na")
    # pupil tertiles within session x running state
    occ["pupil_tertile"] = -1
    for (sid, run), idx in occ.groupby(["session", "running"]).groups.items():
        pz = occ.loc[idx, "pupil_z"]
        ok = pz.notna()
        if ok.sum() >= 30:
            occ.loc[pz.index[ok], "pupil_tertile"] = pd.qcut(pz[ok].rank(method="first"), 3, labels=False).to_numpy()
    return occ


def rates(occ, by, K):
    """Rate per session x state(s) x region x type (events per unit-second)."""
    rows = []
    for key, sub in occ.groupby(["session", *by], observed=True):
        key = key if isinstance(key, tuple) else (key,)
        secs = len(sub)
        base = dict(zip(["session", *by], key), seconds=secs)
        tot_units = 0
        tot_counts = np.zeros(K + 1)
        for g in THAL:
            nu = int(sub[f"units_{g}"].iloc[0])
            if nu == 0:
                continue
            c = np.r_[[sub[f"ev_{g}_t{k}"].sum() for k in range(K)], sub[f"evall_{g}"].sum()]
            tot_units += nu
            tot_counts += c
            for k in range(K + 1):
                rows.append(dict(base, group=g, type=k if k < K else "all", n_units=nu, events=int(c[k]),
                                 rate=c[k] / (nu * secs)))
        if tot_units:
            for k in range(K + 1):
                rows.append(dict(base, group=ALL, type=k if k < K else "all", n_units=tot_units,
                                 events=int(tot_counts[k]), rate=tot_counts[k] / (tot_units * secs)))
    r = pd.DataFrame(rows)
    r["type"] = r["type"].astype(str)
    return r


def boot_ci(x, f=np.mean, n=2000):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, np.nan
    b = np.array([f(RNG.choice(x, len(x))) for _ in range(n)])
    return tuple(np.percentile(b, [2.5, 97.5]))


def paired(r, col, a, b, family, extra=None, min_seconds=MIN_SECONDS):
    """Paired comparison of state a vs state b of column `col`, per region x type."""
    rows = []
    w = r[r[col].isin([a, b]) & (r.seconds >= min_seconds)]
    piv = w.pivot_table(index=["session", "group", "type"], columns=col, values="rate")
    if a not in piv.columns or b not in piv.columns:
        return rows
    piv = piv[[a, b]].dropna()
    for (g, t), sub in piv.groupby(level=["group", "type"]):
        ra, rb = sub[a].to_numpy(), sub[b].to_numpy()
        eps = 1e-4
        d = np.log10(rb + eps) - np.log10(ra + eps)
        if len(d) < MIN_N:
            continue
        p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        lo, hi = boot_ci(d)
        rows.append(dict(family=family, group=g, type=t, a=a, b=b, n_sessions=len(d),
                         rate_a=ra.mean(), rate_b=rb.mean(), ratio_b_over_a=10 ** d.mean(),
                         ratio_lo=10 ** lo, ratio_hi=10 ** hi, p=p, **(extra or {})))
    return rows


def fdr(df):
    if not len(df):
        return df.assign(family=[], q=[])
    df = df.copy()
    df["q"] = np.nan
    for fam, idx in df.groupby("family").groups.items():
        ok = df.loc[idx, "p"].notna()
        if ok.any():
            df.loc[idx[ok.to_numpy()], "q"] = multipletests(df.loc[idx, "p"][ok], method="fdr_bh")[1]
    return df


def summarise(r, by):
    rows = []
    for key, sub in r.groupby([*by, "group", "type"], observed=True):
        lo, hi = boot_ci(sub.rate)
        rows.append(dict(zip([*by, "group", "type"], key), n_sessions=len(sub), rate=sub.rate.mean(),
                         lo=lo, hi=hi, seconds_median=sub.seconds.median()))
    return pd.DataFrame(rows)


def composition(r, by):
    """Share of each type among all events in each state (per session, then mean)."""
    w = r[(r.type != "all") & (r.group == ALL)]
    tot = w.groupby(["session", *by]).events.transform("sum")
    w = w.assign(share=w.events / tot.replace(0, np.nan))
    return summarise(w.drop(columns="rate").rename(columns={"share": "rate"}), by)


def trigger_tables(K, sids):
    parts = [pd.read_parquet(WORK / "trigger" / f"{s}.parquet") for s in sids]
    t = pd.concat(parts, ignore_index=True)
    t[["block", "trig"]] = t.state.str.split("|", expand=True)
    t = t[t.block.isin(["active", "passive"])]
    units = pd.concat([pd.read_parquet(p, columns=["session"] + [f"units_{g}" for g in THAL]).iloc[:1]
                       for p in sorted((WORK / "occ_types").glob("*.parquet"))]).set_index("session")
    rows = []
    for (sid, blk, trig), sub in t.groupby(["session", "block", "trig"]):
        secs = sub.seconds.iloc[0]
        tot_n = np.zeros(K)
        tot_u = 0
        for g in THAL:
            nu = int(units.loc[sid, f"units_{g}"])
            if not nu:
                continue
            tot_u += nu
            for k in range(K):
                n = sub[(sub.group == g) & (sub.type == k)].n.sum()
                tot_n[k] += n
                rows.append(dict(session=sid, block=blk, trigger=trig, group=g, type=str(k), seconds=secs,
                                 rate=n / (nu * secs), events=int(n)))
        for k in range(K):
            rows.append(dict(session=sid, block=blk, trigger=trig, group=ALL, type=str(k), seconds=secs,
                             rate=tot_n[k] / (tot_u * secs), events=int(tot_n[k])))
    return pd.DataFrame(rows)


def peri_tables(K, sids):
    parts = [pd.read_parquet(WORK / "peri" / f"{s}.parquet") for s in sids]
    p = pd.concat(parts, ignore_index=True)
    units = pd.concat([pd.read_parquet(f, columns=["session"] + [f"units_{g}" for g in THAL]).iloc[:1]
                       for f in sorted((WORK / "occ_types").glob("*.parquet"))]).set_index("session")
    bcols = [c for c in p.columns if c.startswith("b") and c[1:].isdigit()]
    p["n_units"] = [units.loc[s, f"units_{g}"] for s, g in zip(p.session, p.group)]
    # pool regions per session for the all-thalamus curve
    agg = p.groupby(["session", "trigger", "running", "type"]).agg(
        **{c: (c, "sum") for c in bcols}, n_units=("n_units", "sum"), n_trig=("n_trig", "first")).reset_index()
    agg["group"] = ALL
    p = pd.concat([p, agg], ignore_index=True)
    rate = p[bcols].to_numpy(float) / (p.n_trig.to_numpy()[:, None] * p.n_units.to_numpy()[:, None] * 0.05)
    out = p[["session", "trigger", "running", "group", "type", "n_trig", "n_units"]].copy()
    centers = np.round(np.arange(-1.0, 1.0, 0.05) + 0.025, 3)
    base = rate[:, centers < -0.5].mean(1, keepdims=True)
    for i, c in enumerate(centers):
        out[f"r{c:+.3f}"] = rate[:, i]
        out[f"m{c:+.3f}"] = rate[:, i] / np.where(base[:, 0] > 0, base[:, 0], np.nan)
    out["type"] = out["type"].astype(str)
    return out, centers


def main():
    with log_timing("behaviour"):
        K = n_types()
        occ = load_occ()
        sids_all = sorted(occ.session.unique())
        res_main, res_flag = [], []
        for label, sub in (("main", occ[~occ.flagged]), ("with_flagged", occ)):
            r_run = rates(sub, ["running"], K)
            r_run["running"] = r_run.running.map({True: "running", False: "stationary"})
            r_pup = rates(sub[sub.pupil_tertile >= 0], ["running", "pupil_tertile"], K)
            r_blk = rates(sub, ["block"], K)
            r_eng = rates(sub[sub.block == "active"], ["engaged"], K)
            r_out = rates(sub[sub.trial_outcome.isin(["hit", "miss", "false_alarm", "correct_reject", "aborted"])],
                          ["trial_outcome"], K)
            tests = []
            tests += paired(r_run, "running", "running", "stationary", "running")
            for run in (True, False):
                rp = r_pup[r_pup.running == run]
                tests += paired(rp, "pupil_tertile", 0, 2, "pupil", dict(running=run))
            for b in ("passive", "spontaneous", "gabor", "full_field_flash"):
                tests += paired(r_blk, "block", "active", b, "block")
            tests += paired(r_eng, "engaged", "disengaged", "engaged", "engagement")
            tests += paired(r_out, "trial_outcome", "miss", "hit", "outcome")
            tests += paired(r_out, "trial_outcome", "correct_reject", "false_alarm", "outcome")
            tt = trigger_tables(K, [s for s in sids_all if label == "with_flagged" or s not in FLAGGED])
            for blk in ("active", "passive"):
                for trig in ("onset", "offset", "change_onset", "omission"):
                    # change windows total only ~10-20 s per session, so the floor is 5 s here
                    tests += paired(tt[tt.block == blk], "trigger", "spontaneous", trig, "trigger", dict(block=blk),
                                    min_seconds=5)
            tests = fdr(pd.DataFrame(tests))
            (res_main if label == "main" else res_flag).append(tests)
            if label == "main":
                summarise(r_run, ["running"]).to_csv(RESULTS / "rates_running.csv", index=False)
                summarise(r_pup, ["running", "pupil_tertile"]).to_csv(RESULTS / "rates_pupil.csv", index=False)
                summarise(r_blk, ["block"]).to_csv(RESULTS / "rates_block.csv", index=False)
                summarise(r_eng, ["engaged"]).to_csv(RESULTS / "rates_engagement.csv", index=False)
                summarise(r_out, ["trial_outcome"]).to_csv(RESULTS / "rates_outcome.csv", index=False)
                summarise(tt, ["block", "trigger"]).to_csv(RESULTS / "rates_trigger.csv", index=False)
                composition(r_run, ["running"]).to_csv(RESULTS / "composition_running.csv", index=False)
                composition(r_blk, ["block"]).to_csv(RESULTS / "composition_block.csv", index=False)
                r_run.to_csv(RESULTS / "rates_running_per_session.csv", index=False)
                tests.to_csv(RESULTS / "behaviour_tests.csv", index=False)
            else:
                tests.to_csv(RESULTS / "behaviour_tests_with_flagged.csv", index=False)
        # running fraction per session
        occ.groupby("session").agg(running_frac=("running", "mean"), flagged=("flagged", "first"),
                                   seconds=("t", "size")).to_csv(RESULTS / "running_fraction.csv")
        # peri-saccade / peri-lick
        sids = [s for s in sids_all if s not in FLAGGED]
        peri, centers = peri_tables(K, sids)
        peri.to_parquet(RESULTS / "peri_event_rates.parquet")
        rows = []
        mcols = [f"m{c:+.3f}" for c in centers]
        post = [f"m{c:+.3f}" for c in centers if 0 <= c < 0.2]
        pre = [f"m{c:+.3f}" for c in centers if -0.2 <= c < 0]
        for (trig, run, g, t), sub in peri.groupby(["trigger", "running", "group", "type"]):
            sub = sub[sub.n_trig >= 20]
            if len(sub) < MIN_N:
                continue
            curve = sub[mcols].to_numpy(float)
            for i, c in enumerate(centers):
                lo, hi = boot_ci(curve[:, i])
                rows.append(dict(trigger=trig, running=run, group=g, type=t, t=c, mod=np.nanmean(curve[:, i]),
                                 lo=lo, hi=hi, n_sessions=len(sub)))
        pc = pd.DataFrame(rows)
        pc.to_csv(RESULTS / "peri_event_curves.csv", index=False)
        prow = []
        for (trig, run, g, t), sub in peri.groupby(["trigger", "running", "group", "type"]):
            sub = sub[sub.n_trig >= 20]
            if len(sub) < MIN_N:
                continue
            for win, cols in (("post_0_200ms", post), ("pre_200_0ms", pre)):
                d = np.log10(sub[cols].mean(1).to_numpy(float) + 1e-3)
                d = d[np.isfinite(d)]
                if len(d) < MIN_N:
                    continue
                lo, hi = boot_ci(d)
                prow.append(dict(family="peri", trigger=trig, running=run, group=g, type=t, window=win,
                                 n_sessions=len(d), ratio=10 ** d.mean(), ratio_lo=10 ** lo, ratio_hi=10 ** hi,
                                 p=stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0))
        pt = fdr(pd.DataFrame(prow))
        pt.to_csv(RESULTS / "peri_event_tests.csv", index=False)
        print(res_main[0].sort_values("q").head(40).to_string(), flush=True)


if __name__ == "__main__":
    main()
