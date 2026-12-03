"""Aggregate probe.py outputs over the 62 unflagged sessions (follow-up droplet).

Writes to results/probe/:
  curves.parquet     mean and 95% bootstrap CI over sessions of every triggered curve
                     (kind = peth, fine, env, lfp, beh, ripxc), as burst/control ratio or difference
  windows.csv        burst vs control in fixed windows per source x type x target, with Wilcoxon
                     signed-rank p (sessions paired) and Benjamini-Hochberg q
  decode.csv         per-session cross-validated R2 per target, model and bin size
  decode_summary.csv median R2 and bootstrap CI per target x model x bin
  corr.csv           mean Spearman rho (over sessions) between burst-type rates and each target
  ripples.csv        CA1 ripple counts and rates per session
  examples.json      gallery examples (12 per type), snapshot.json, glance.parquet
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from probe import BDT, BHALF, DT, F_HI, F_LO, HALF, LFP_HALF  # noqa: E402
from timing import log_timing  # noqa: E402

ROOT = HERE.parent
WORK = Path(os.environ.get("BURST_WORK", ROOT / "work"))
RESULTS = Path(os.environ.get("BURST_RESULTS", ROOT / "results"))
OUT = RESULTS / "probe"
RNG = np.random.default_rng(0)

AXES = {
    "peth": (np.arange(-HALF, HALF) + 0.5) * DT,
    "fine": (np.arange(F_LO, F_HI) + 0.5) * 0.001,
    "env": (np.arange(-HALF, HALF) + 0.5) * DT,
    "lfp": (np.arange(-LFP_HALF, LFP_HALF).reshape(-1, 5).mean(1) + 0.5) / 1250.0,
    "beh": np.arange(-BHALF, BHALF + 1) * BDT,
}
# kinds compared as burst/control ratio (rates); others as burst - control difference (z or uV)
RATIO = {"peth", "fine"}
WINDOWS = {"pre_300_50": (-0.300, -0.050), "early_0_50": (0.0, 0.050), "late_50_300": (0.050, 0.300)}


def boot_ci(m: np.ndarray, n: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    k = m.shape[0]
    idx = RNG.integers(0, k, (n, k))
    bs = np.nanmean(m[idx], axis=1)
    return np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)


def unflagged() -> list[int]:
    t = pd.read_csv(RESULTS / "sessions_selected.csv")
    return t.ecephys_session_id[~t.thalamus_histology_flag].astype(int).tolist()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sids = [s for s in unflagged() if (WORK / "probe" / f"{s}_rows.parquet").exists()]
    per = {}  # (kind, rest-of-key, part) -> {sid: array}
    for sid in sids:
        # probe_fix.py outputs (own-region firing, behaviour vs session mean) replace the originals
        for path in (WORK / "probe" / f"{sid}.npz", WORK / "probe" / f"{sid}_fix.npz"):
            if not path.exists():
                continue
            with np.load(path) as z:
                for k in z.files:
                    kind, rest = k.split("|", 1)
                    base, part = rest.rsplit("|", 1) if kind != "ripxc" else (rest, "value")
                    per.setdefault((kind, base), {}).setdefault(part, {})[sid] = z[k]

    curves, wins = [], []
    for (kind, base), parts in per.items():
        if kind == "ripxc":
            m = np.array(list(parts["value"].values()))
            lo, hi = boot_ci(m)
            src, ty = base.split("|")
            t = (np.arange(len(m[0])) + 0.5) * 0.02 - 1.0
            curves.append(pd.DataFrame(dict(kind=kind, src=src, type=int(ty), ctx="all", target="ripple", t=t,
                                            mean=np.nanmean(m, 0), lo=lo, hi=hi, n=len(m))))
            continue
        common = sorted(set(parts.get("burst", {})) & set(parts.get("control", {})))
        if len(common) < 5:
            continue
        b = np.array([parts["burst"][s] for s in common], float)
        c = np.array([parts["control"][s] for s in common], float)
        if kind in RATIO:
            with np.errstate(invalid="ignore", divide="ignore"):
                v = b / c.mean(1, keepdims=True)  # burst curve relative to the mean control rate
        else:
            v = b - c
        lo, hi = boot_ci(v)
        src, ty, ctx, target = base.split("|")
        t = AXES[kind]
        curves.append(pd.DataFrame(dict(kind=kind, src=src, type=int(ty), ctx=ctx, target=target, t=t,
                                        mean=np.nanmean(v, 0), lo=lo, hi=hi, n=len(common))))
        if kind in ("peth", "env"):
            for wname, (a, z) in WINDOWS.items():
                m = (t >= a) & (t < z)
                if kind == "peth":
                    with np.errstate(invalid="ignore", divide="ignore"):
                        eff = b[:, m].mean(1) / c[:, m].mean(1) - 1
                else:
                    eff = b[:, m].mean(1) - c[:, m].mean(1)
                eff = eff[np.isfinite(eff)]
                p = wilcoxon(eff).pvalue if len(eff) >= 6 and np.any(eff != 0) else np.nan
                elo, ehi = boot_ci(eff[:, None]) if len(eff) else (np.array([np.nan]), np.array([np.nan]))
                wins.append(dict(kind=kind, src=src, type=int(ty), ctx=ctx, target=target, window=wname,
                                 effect=float(np.mean(eff)) if len(eff) else np.nan, lo=float(elo[0]),
                                 hi=float(ehi[0]), n=len(eff), p=p))
    cv = pd.concat(curves, ignore_index=True)
    for c in ("t", "mean", "lo", "hi"):
        cv[c] = cv[c].astype(np.float32)
    cv.to_parquet(OUT / "curves.parquet", compression="zstd")
    w = pd.DataFrame(wins)
    ok = w.p.notna()
    w.loc[ok, "q"] = multipletests(w.p[ok], method="fdr_bh")[1]
    w.to_csv(OUT / "windows.csv", index=False)

    rows = pd.concat([pd.read_parquet(WORK / "probe" / f"{s}_rows.parquet") for s in sids], ignore_index=True)
    dec = rows[rows.kind == "decode"].dropna(axis=1, how="all")
    dec.to_csv(OUT / "decode.csv", index=False)
    summ = []
    for (bin_s, target), g in dec.groupby(["bin_s", "target"]):
        for mname in ("B", "U", "R", "RB", "B_null"):
            v = g[mname].dropna().to_numpy()
            if len(v) < 5:
                continue
            bs = np.median(v[RNG.integers(0, len(v), (1000, len(v)))], 1)
            summ.append(dict(bin_s=bin_s, target=target, model=mname, median=float(np.median(v)),
                             lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=len(v)))
        both = g[["RB", "R"]].dropna()
        if len(both) >= 6:
            d = both.RB - both.R
            summ.append(dict(bin_s=bin_s, target=target, model="RB_minus_R", median=float(np.median(d)),
                             lo=float(np.percentile(np.median(d.to_numpy()[RNG.integers(0, len(d), (1000, len(d)))], 1), 2.5)),
                             hi=float(np.percentile(np.median(d.to_numpy()[RNG.integers(0, len(d), (1000, len(d)))], 1), 97.5)),
                             n=len(d), p=float(wilcoxon(d).pvalue)))
    pd.DataFrame(summ).to_csv(OUT / "decode_summary.csv", index=False)
    corr = rows[rows.kind == "corr"].groupby(["target", "feature"]).rho.agg(["mean", "count"]).reset_index()
    corr.to_csv(OUT / "corr.csv", index=False)
    rows[rows.kind == "ripples"].dropna(axis=1, how="all").to_csv(OUT / "ripples.csv", index=False)
    rows[rows.kind == "n_events"].dropna(axis=1, how="all").to_csv(OUT / "n_events.csv", index=False)

    # gallery, snapshot and glance
    ex = []
    for s in sids:
        ex += json.loads((WORK / "probe" / f"{s}_examples.json").read_text())
    ex = pd.DataFrame(ex)
    (OUT / "examples.json").write_text(ex.to_json(orient="records"))  # all (about 3 per type per session)
    snaps = []
    for s in sids:
        p = WORK / "probe" / f"{s}_snapshot.json"
        if p.exists():
            d = json.loads(p.read_text())
            groups = {u["group"] for u in d["units"]}
            snaps.append((d["sync_thal"] + 5 * len(groups & {"VISp", "VIS_higher", "hippocampus"}), d))
    if snaps:
        best = max(snaps, key=lambda x: x[0])[1]
        (OUT / "snapshot.json").write_text(json.dumps(best))
    lfp_sids = {int(p.stem) for p in (WORK / "lfp").glob("*.npz")}
    units = pd.read_csv(RESULTS / "sessions_selected.csv").set_index("ecephys_session_id")
    cand = [s for s in sids if s in lfp_sids]
    if cand:
        ex_sid = max(cand, key=lambda s: units.loc[s, "n_LGd"] + units.loc[s, "n_LP"])
        g = pd.read_parquet(WORK / "probe" / f"{ex_sid}_glance.parquet")
        g.assign(session=ex_sid).to_parquet(OUT / "glance.parquet")
    print(f"{len(sids)} sessions; curves {len(cv)} rows; windows {len(w)}; decode {len(dec)}", flush=True)


if __name__ == "__main__":
    with log_timing("summarize_probe", run="probe"):
        main()
