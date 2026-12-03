"""Corrections to two probe.py outputs (follow-up droplet); written to work/probe/<sid>_fix.npz.

1. Firing in the burst's own region. probe.py removed the bursting unit's spikes around the burst
   but not around its control time, which biased the comparison downwards. Here the unit's own
   spikes are removed around both, from a fresh sample of events.
2. Behaviour around bursts. probe.py subtracted the behaviour around control times 1.5-4.5 s
   away; for slow signals over a +-5 s window that creates side lobes. Here the burst-triggered
   trace is compared with the session's mean over valid time (the `control` entry is that constant).

summarize_probe.py loads these files after the main ones, so their keys replace the originals.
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
from timing import log_timing  # noqa: E402

WORK = P.WORK


def fix(sid: int) -> None:
    rng = np.random.default_rng(sid + 7)
    s = P.load(sid)
    lo, hi = s.analysis_window()
    n10, n1 = int((hi - lo) / P.DT), int((hi - lo) / P.FDT)
    beh = P.Behavior(s)
    blocks = s.blocks
    lab = pd.read_parquet(WORK / "labels" / f"{sid}.parquet")
    lab = lab[lab.group.isin(P.SOURCES)]
    qc = s.units[s.units.qc & s.units.index.map(s.has_spikes)]
    n_units = qc.group.value_counts().to_dict()

    grid = np.arange(lo, hi - 1, 1.0) + 0.5
    st = beh.at(grid)
    ok = (~st.invalid.to_numpy()) & (st.block.to_numpy() != "between")
    base = {"run": float(np.nanmean(st.run_speed.to_numpy()[ok])),
            "pupil": float(np.nanmean(st.pupil_z.to_numpy()[ok])),
            "lick": float(((beh.licks > lo) & (beh.licks < hi)).sum() / (hi - lo)),
            "saccade": float(((beh.saccades > lo) & (beh.saccades < hi)).sum() / (hi - lo))}
    arrays = {}
    for src in P.SOURCES:
        nu = n_units.get(src, 0)
        if nu < P.MIN_UNITS:
            continue
        sp = np.concatenate([s.spikes(u) for u in qc.index[qc.group == src]])
        pop10, pop1 = P.series(sp, lo, n10, P.DT), P.series(sp, lo, n1, P.FDT, np.int16)
        del sp
        for ty in range(P.N_TYPES):
            for ctx in P.CONTEXTS:
                ev = lab[(lab.group == src) & (lab.type == ty)]
                if ctx == "spont":
                    ev = ev[ev.block == "spontaneous"]
                if len(ev) < 20:
                    continue
                if len(ev) > P.CAP:
                    ev = ev.iloc[np.sort(rng.choice(len(ev), P.CAP, replace=False))]
                tc = P.control_times(ev, s.stim, blocks, rng)
                fin = np.isfinite(tc)
                evc = pd.DataFrame({"unit_id": ev.unit_id.to_numpy()[fin], "t_start": tc[fin]})
                key = f"{src}|{ty}|{ctx}"
                for kind, x, dt, a, b in (("peth", pop10, P.DT, -P.HALF, P.HALF),
                                          ("fine", pop1, P.FDT, P.F_LO, P.F_HI)):
                    for part, e in (("burst", ev), ("control", evc)):
                        m, n = P.triggered(x, e.t_start.to_numpy(), lo, dt, a, b)
                        own = P.own_unit_peth(s, e, a * dt, dt, b - a) / max(n, 1)
                        arrays[f"{kind}|{key}|{src}|{part}"] = ((m - own) / ((nu - 1) * dt)).astype(np.float32)
                if ctx == "all":
                    tb = ev.t_start.to_numpy()
                    rel = np.arange(-P.BHALF, P.BHALF + 1) * P.BDT
                    q = tb[:, None] + rel
                    run = np.interp(q, beh.run_t, beh.run_v, left=np.nan, right=np.nan)
                    pup = np.interp(q, beh.eye_t, beh.pupil_z, left=np.nan, right=np.nan)
                    curves = {"run": np.nanmean(run, 0), "pupil": np.nanmean(pup, 0)}
                    for nm, evt in (("lick", beh.licks), ("saccade", beh.saccades)):
                        h = np.zeros(2 * P.BHALF + 1)
                        for x0 in tb:
                            i, j = np.searchsorted(evt, [x0 - (P.BHALF + 0.5) * P.BDT, x0 + (P.BHALF + 0.5) * P.BDT])
                            if j > i:
                                h += np.bincount(np.round((evt[i:j] - x0) / P.BDT).astype(int) + P.BHALF,
                                                 minlength=2 * P.BHALF + 1)[: 2 * P.BHALF + 1]
                        curves[nm] = h / (len(tb) * P.BDT)
                    for nm, c in curves.items():
                        arrays[f"beh|{key}|{nm}|burst"] = np.asarray(c, np.float32)
                        arrays[f"beh|{key}|{nm}|control"] = np.full(2 * P.BHALF + 1, base[nm], np.float32)
    np.savez_compressed(WORK / "probe" / f"{sid}_fix.npz", **arrays)


def _run(sid):
    with log_timing("probe_fix_session", session=sid, run="probe"):
        try:
            fix(sid)
            return sid, "ok"
        except Exception:  # noqa: BLE001
            import traceback
            return sid, "error " + traceback.format_exc()[-1500:]


def main() -> None:
    sids = sorted(int(p.stem) for p in (WORK / "labels").glob("*.parquet"))
    with Pool(int(os.environ.get("N_PROC", "4"))) as pool:
        for sid, status in pool.imap_unordered(_run, sids):
            print(sid, status, flush=True)


if __name__ == "__main__":
    main()
