"""Per-session extraction for the lick-timing experiment.

For every session, writes /root/work/lick_timing/cache/<sid>.npz with
  - a trial table (go and catch trials of the active block, not aborted, not auto-rewarded):
    change-flash onset (display-corrected stim.start_time), preceding-flash onset,
    outcome, first lick (licks.parquet), RT, reward time, engagement flag;
  - lick events (bout onsets: no lick in the previous 1 s) labelled hit / fa / early,
    with the onsets and types of nearby flashes;
  - spike counts in 2 ms bins per region group, aligned to the change flash, the
    preceding flash, and the lick event.

Usage:  OMP_NUM_THREADS=2 python extract.py [sid ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/root/allen")
from vbn_cache import SESSIONS, load_session  # noqa: E402

OUT = Path("/root/work/lick_timing/cache")
OUT.mkdir(parents=True, exist_ok=True)

BIN = 0.002
FLASH_WIN = (-0.25, 0.75)
LICK_WIN = (-1.0, 0.5)
BOUT_GAP = 1.0  # s without licks before a lick counts as a bout onset
GROUPS = ["LGd", "LP", "MG", "post_thal", "other_thal", "VISp", "VIS_higher", "SC_MRN"]


def aligned(spk, events, win, bin_size=BIN):
    """Counts (n_events, n_bins) of one unit's spikes around each event, vectorised."""
    nb = int(round((win[1] - win[0]) / bin_size))
    lo = np.searchsorted(spk, events + win[0])
    hi = np.searchsorted(spk, events + win[1])
    n = hi - lo
    out = np.zeros(len(events) * nb, dtype=np.int32)
    if n.sum():
        ev = np.repeat(np.arange(len(events)), n)
        idx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi) if b > a])
        b = np.floor((spk[idx] - events[ev] - win[0]) / bin_size).astype(int)
        ok = (b >= 0) & (b < nb)
        np.add.at(out, ev[ok] * nb + b[ok], 1)
    return np.minimum(out, 255).astype(np.uint8).reshape(len(events), nb)


def reward_rate(hit_rt, start, trial_window=25, initial_trials=10):
    """AllenSDK-style rolling reward rate (rewards / min) over +-25 trials."""
    rr = np.full(len(start), np.inf)
    for i in range(initial_trials, len(start)):
        a, b = max(0, i - trial_window), min(i + trial_window, len(start))
        correct = np.sum(hit_rt[a:b] < 0.75)
        rr[i] = correct / (start[b - 1] - start[a]) * 60
    return rr


def extract(sid):
    s = load_session(sid)
    st = s.stim[(s.stim.stimulus_block == 0) & s.stim.active].copy()
    tr = s.trials.copy()
    lk = np.sort(s.licks.timestamps.to_numpy())

    # engagement over all trials, as in AllenSDK (response latency of hits)
    ch_all = st[st.is_change].set_index("trials_id").start_time
    rt_all = np.full(len(tr), np.nan)
    for k, (tid, row) in enumerate(tr.iterrows()):
        if row.hit and tid in ch_all.index:
            t0 = ch_all[tid]
            j = np.searchsorted(lk, t0)
            if j < len(lk):
                rt_all[k] = lk[j] - t0
    rr = reward_rate(np.nan_to_num(rt_all, nan=np.inf), tr.start_time.to_numpy())
    tr["reward_rate"] = rr
    tr["engaged"] = rr >= 2

    # change / sham-change flash per go or catch trial
    keep = (tr.go | tr.catch) & ~tr.aborted & ~tr.auto_rewarded
    rows = []
    for tid, row in tr[keep].iterrows():
        sel = st[(st.trials_id == tid) & (st.is_change if row.go else st.is_sham_change)]
        if len(sel) != 1:
            continue
        i = sel.index[0]
        prev = st.loc[i - 1] if (i - 1) in st.index else None
        if prev is None or prev.omitted or prev.is_change:
            continue
        t0 = sel.start_time.iloc[0]
        j = np.searchsorted(lk, t0)
        fl = lk[j] if j < len(lk) else np.nan
        prevlick = t0 - lk[j - 1] if j > 0 else np.inf
        outcome = "hit" if row.hit else "miss" if row.miss else "fa" if row.false_alarm else "cr"
        rows.append(dict(
            trial_id=tid, stim_id=i, change_t=t0, pre_t=prev.start_time, outcome=outcome,
            image=sel.image_name.iloc[0], pre_image=prev.image_name,
            first_lick=fl, rt=fl - t0, prev_lick_gap=prevlick,
            reward_t=row.reward_time, engaged=row.engaged, reward_rate=row.reward_rate,
            flashes_since_change=int(prev.flashes_since_change) + 1,
        ))
    T = pd.DataFrame(rows)

    # lick bout onsets in the active block
    a0, a1 = st.start_time.min(), st.end_time.max()
    gaps = np.diff(np.r_[-np.inf, lk])
    onsets = lk[(gaps >= BOUT_GAP) & (lk > a0 + 1) & (lk < a1)]
    hit_l = T.loc[T.outcome == "hit", "first_lick"].to_numpy()
    fa_l = T.loc[T.outcome == "fa", "first_lick"].to_numpy()
    chg_times = np.r_[st.loc[st.is_change, "start_time"].to_numpy(), st.loc[st.is_sham_change, "start_time"].to_numpy()]
    ev = []
    for t in onsets:
        if np.any(np.isclose(t, hit_l)):
            lab = "hit"
        elif np.any(np.isclose(t, fa_l)):
            lab = "fa"
        else:
            # any change or sham change within 1.5 s before the lick: not a spontaneous lick
            if np.any((chg_times < t) & (chg_times > t - 1.5)):
                continue
            lab = "early"
        ev.append((t, lab))
    L = pd.DataFrame(ev, columns=["t", "label"])
    # nearby flashes: onsets relative to the lick and type (0 repeat, 1 change, 2 omitted, 3 sham change)
    ftimes = st.start_time.to_numpy()
    ftype = np.where(st.omitted, 2, np.where(st.is_change, 1, np.where(st.is_sham_change, 3, 0)))
    NF = 4
    fl_rel = np.full((len(L), NF), np.nan)
    fl_typ = np.full((len(L), NF), -1)
    for k, t in enumerate(L.t):
        m = np.where((ftimes > t - 2.3) & (ftimes < t + 0.5))[0]
        m = m[-NF:]
        fl_rel[k, : len(m)] = ftimes[m] - t
        fl_typ[k, : len(m)] = ftype[m]
    L["phase"] = [t - ftimes[np.searchsorted(ftimes, t) - 1] for t in L.t]

    data = dict(
        trials=T.to_records(index=False), licks=L.to_records(index=False),
        lick_flash_rel=fl_rel, lick_flash_type=fl_typ,
        flash_win=np.array(FLASH_WIN), lick_win=np.array(LICK_WIN), bin=np.array(BIN),
    )
    u = s.units
    for g in GROUPS:
        ids = u.index[u.group == g].to_numpy()
        data[f"units_{g}"] = ids
        data[f"acr_{g}"] = u.loc[ids, "structure_acronym"].to_numpy().astype(str)
        if len(ids) == 0:
            continue
        data[f"chg_{g}"] = np.stack([aligned(s.spikes(i), T.change_t.to_numpy(), FLASH_WIN) for i in ids])
        data[f"pre_{g}"] = np.stack([aligned(s.spikes(i), T.pre_t.to_numpy(), FLASH_WIN) for i in ids])
        data[f"lick_{g}"] = np.stack([aligned(s.spikes(i), L.t.to_numpy(), LICK_WIN) for i in ids])
    # all-trial behaviour (for hit/FA rates and d'), active block
    B = tr[["go", "catch", "hit", "miss", "false_alarm", "correct_reject", "aborted", "auto_rewarded", "engaged", "reward_rate", "start_time"]].copy()
    data["behavior"] = B.to_records(index=False)
    np.savez_compressed(OUT / f"{sid}.npz", **data)
    print(sid, "trials", T.outcome.value_counts().to_dict(), "engaged", int(T.engaged.sum()),
          "licks", L.label.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    sids = [int(x) for x in sys.argv[1:]] or list(SESSIONS.index)
    for sid in sids:
        extract(sid)
