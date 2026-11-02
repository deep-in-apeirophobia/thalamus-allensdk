"""Repeated (non-change) flashes that are followed by a lick vs flashes that are not.

A "lick flash" is a non-change image flash (engaged period) followed by a lick-bout onset
150-750 ms later with no lick in the 1 s before the flash. A "no-lick flash" has no lick from
1 s before to 750 ms after onset. Flashes within 1.5 s after a change are excluded. Neither class
contains an image change, so a difference between them is a lick-related (decision or
preparatory) signal locked to the flash.

Writes per_session/flashlick_<sid>.npz: population PSTHs per region for both classes, and
time-resolved decoding (lick vs no-lick flash, 10 units) with its shuffle null.

Usage:  OMP_NUM_THREADS=1 python flash_lick.py <worker index> <n workers>
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/root/allen")
from vbn_cache import load_session  # noqa: E402

from common import GROUPS, PER, TASK_SESSIONS, load, pop_psth  # noqa: E402
from decode import N_PERM, run_hitmiss, window_feats  # noqa: E402
from extract import BIN, FLASH_WIN, aligned  # noqa: E402

MAX_NOLICK = 800


def events(sid):
    s = load_session(sid)
    st = s.stim[(s.stim.stimulus_block == 0) & s.stim.active].copy()
    lk = np.sort(s.licks.timestamps.to_numpy())
    eng = pd.DataFrame.from_records(load(sid)["behavior"]).engaged.to_numpy()
    tr_eng = pd.Series(eng, index=s.trials.index)
    chg = st.loc[st.is_change, "start_time"].to_numpy()
    f = st[~st.omitted & ~st.is_change].copy()
    f["engaged"] = tr_eng.reindex(f.trials_id).to_numpy().astype(bool)
    t = f.start_time.to_numpy()
    # time since the last change, licks around the flash
    j = np.searchsorted(chg, t) - 1
    since_chg = np.where(j >= 0, t - chg[np.clip(j, 0, None)], np.inf)
    i0 = np.searchsorted(lk, t - 1.0)
    i1 = np.searchsorted(lk, t)
    i2 = np.searchsorted(lk, t + 0.15)
    i3 = np.searchsorted(lk, t + 0.75)
    quiet_before = i1 == i0
    lick_after = (i3 > i2) & (i2 == i1)  # first lick after onset falls in [150, 750) ms
    no_lick = quiet_before & (i3 == i1)
    ok = f.engaged.to_numpy() & (since_chg > 1.5)
    lick_t = t[ok & quiet_before & lick_after]
    nolick_t = t[ok & no_lick]
    rng = np.random.default_rng(sid % 100000)
    if len(nolick_t) > MAX_NOLICK:
        nolick_t = np.sort(rng.choice(nolick_t, MAX_NOLICK, replace=False))
    first = lk[np.searchsorted(lk, lick_t + 0.15)]
    return s, lick_t, nolick_t, first - lick_t


if __name__ == "__main__":
    wi, nw = int(sys.argv[1]), int(sys.argv[2])
    for sid in TASK_SESSIONS[wi::nw]:
        s, lt, nt, lat = events(sid)
        ev = np.r_[lt, nt]
        y = np.r_[np.ones(len(lt), bool), np.zeros(len(nt), bool)]
        out = dict(n_lick=len(lt), n_nolick=len(nt), lick_latency=lat)
        tf = np.arange(FLASH_WIN[0], FLASH_WIN[1] - BIN / 2, BIN) + BIN / 2
        out["tf"] = tf
        for g in GROUPS:
            ids = s.units.index[s.units.group == g].to_numpy()
            if len(ids) < 5:
                continue
            C = np.stack([aligned(s.spikes(i), ev, FLASH_WIN) for i in ids])
            out[f"{g}_psth_lick"] = pop_psth(C, y, BIN)
            out[f"{g}_psth_nolick"] = pop_psth(C, ~y, BIN)
            out[f"{g}_nunits"] = len(ids)
            if len(ids) >= 10 and len(lt) >= 10:
                X = window_feats(C, FLASH_WIN[0], BIN)
                rng = np.random.default_rng(sid % 100000 + 7)
                out[f"{g}_acc"] = run_hitmiss(X, y, 10, rng)
                out[f"{g}_null"] = np.stack([run_hitmiss(X, y, 10, rng, perm=True) for _ in range(N_PERM)])
        np.savez_compressed(PER / f"flashlick_{sid}.npz", **out)
        print(sid, "lick flashes", len(lt), "no-lick flashes", len(nt), flush=True)
