"""Summaries over all labelled events: type rates by region, flagged-session sensitivity, and the
agreement of the consensus type with single-method labels on every event.

    python summaries.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from timing import log_timing  # noqa: E402

ROOT = HERE.parent
WORK, RESULTS = ROOT / "work", ROOT / "results"
SEL = pd.read_csv(RESULTS / "sessions_selected.csv").set_index("ecephys_session_id")
FLAGGED = set(int(s) for s in SEL.index[SEL.thalamus_histology_flag.astype(bool)])
RNG = np.random.default_rng(0)


def ari_from_table(n):
    """Adjusted Rand index from a contingency table."""
    n = np.asarray(n, float)
    c2 = lambda x: x * (x - 1) / 2  # noqa: E731
    sij, a, b = c2(n).sum(), c2(n.sum(1)).sum(), c2(n.sum(0)).sum()
    tot = c2(n.sum())
    exp = a * b / tot
    return (sij - exp) / (0.5 * (a + b) - exp)


def ci(x):
    x = np.asarray(x, float)
    b = RNG.choice(x, (2000, len(x))).mean(1)
    return np.percentile(b, [2.5, 97.5])


def block_check(K):
    """Active vs passive replay within running state, with the mean pupil in each block (LGd, LP, all)."""
    rows = []
    for p in sorted((WORK / "occ_types").glob("*.parquet")):
        o = pd.read_parquet(p)
        sid = int(o.session.iloc[0])
        if sid in FLAGGED:
            continue
        o = o[~o.invalid & o.block.isin(["active", "passive"]) & np.isfinite(o.run_speed) & o.pupil_z.notna()]
        for g in ("LGd", "LP", "MG", "post_thal", "other_thal"):
            nu = int(o[f"units_{g}"].iloc[0])
            if nu == 0:
                continue
            for run in (True, False):
                for blk in ("active", "passive"):
                    sub = o[(o.running == run) & (o.block == blk)]
                    if len(sub) < 60:
                        continue
                    rows.append(dict(session=sid, group=g, running=run, block=blk, seconds=len(sub),
                                     pupil_z=sub.pupil_z.mean(),
                                     **{f"rate_t{k}": sub[f"ev_{g}_t{k}"].sum() / (nu * len(sub)) for k in range(K)}))
    d = pd.DataFrame(rows)
    out = []
    for (g, run), sub in d.groupby(["group", "running"]):
        for k in range(K):
            pv = sub.pivot(index="session", columns="block", values=f"rate_t{k}").dropna()
            pu = sub.pivot(index="session", columns="block", values="pupil_z").dropna()
            if len(pv) < 5:
                continue
            r = np.log10(pv.passive + 1e-4) - np.log10(pv.active + 1e-4)
            lo, hi = ci(r)
            out.append(dict(group=g, running=run, type=k, n_sessions=len(pv), ratio_passive_over_active=10 ** r.mean(),
                            lo=10 ** lo, hi=10 ** hi, pupil_active=pu.active.mean(), pupil_passive=pu.passive.mean()))
    pd.DataFrame(out).to_csv(RESULTS / "active_vs_passive_within_running.csv", index=False)


def main():
    with log_timing("summaries"):
        import json
        block_check(int(json.loads((RESULTS / "consensus_summary.json").read_text())["k"]))
        xt = pd.concat([pd.read_parquet(p) for p in sorted((WORK / "label_xtab").glob("*.parquet"))])
        rows = []
        for m in ("kmeans", "gmm"):
            for flag in (False, True, None):
                sub = xt if flag is None else xt[xt.session.isin(FLAGGED) == flag]
                tab = sub.groupby(["type", m]).n.sum().unstack(fill_value=0)
                rows.append(dict(method=m, sessions="all" if flag is None else ("flagged" if flag else "unflagged"),
                                 ari_with_consensus=ari_from_table(tab.to_numpy()), n_events=int(tab.to_numpy().sum())))
        pd.DataFrame(rows).to_csv(RESULTS / "label_agreement_all_events.csv", index=False)

        # type shares per session x region, flagged vs unflagged
        sh = xt.groupby(["session", "group", "type"]).n.sum().reset_index()
        sh["share"] = sh.n / sh.groupby(["session", "group"]).n.transform("sum")
        sh["flagged"] = sh.session.isin(FLAGGED)
        rows = []
        for (g, t, f), sub in sh.groupby(["group", "type", "flagged"]):
            lo, hi = ci(sub.share)
            rows.append(dict(group=g, type=t, flagged=f, n_sessions=len(sub), share=sub.share.mean(), lo=lo, hi=hi))
        pd.DataFrame(rows).to_csv(RESULTS / "type_share_flagged_vs_not.csv", index=False)
        tot = xt.groupby(["type"]).n.sum()
        (tot / tot.sum()).rename("share_all_events").to_csv(RESULTS / "type_share_all_events.csv")
        print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
