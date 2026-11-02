"""Sanity checks on timing conventions before any latency is computed.

For each session: offset of display-corrected change-flash onset (stim.start_time)
relative to trials.change_time_no_display_delay, agreement of licks.parquet with
trials.lick_times / response_time, reward timing on hits, stimulus blocks, and a
quick LGd onset check on the corrected clock.

Run on the droplet:  OMP_NUM_THREADS=2 python check_timing.py > check_timing.json
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/root/allen")
from vbn_cache import SESSIONS, load_session  # noqa: E402

out = {}
for sid in SESSIONS.index:
    s = load_session(sid)
    st, tr = s.stim, s.trials
    blocks = st.groupby("stimulus_block").agg(name=("stimulus_name", "first"), active=("active", "first"), n=("start_time", "size"))
    act = st[st.active & (st.stimulus_block == 0)]
    ch = act[act.is_change]
    # change flash per trial
    m = ch.merge(tr[["change_time_no_display_delay", "response_time", "reward_time", "hit"]], left_on="trials_id", right_index=True)
    off = (m.start_time - m.change_time_no_display_delay).to_numpy()
    lk = s.licks.timestamps.to_numpy()
    # first lick (licks.parquet) after the corrected change onset, hit trials only
    hits = m[m.hit]
    fl = np.array([lk[np.searchsorted(lk, t)] for t in hits.start_time])
    d_resp = fl - hits.response_time.to_numpy()
    d_rew = hits.reward_time.to_numpy() - fl
    # time since the previous lick, for the first lick on hits
    prev = np.array([t - lk[np.searchsorted(lk, t) - 1] if np.searchsorted(lk, t) > 0 else np.nan for t in fl])
    # preceding flash omitted?
    idx = ch.index.to_numpy()
    prev_omit = st.loc[idx - 1, "omitted"].to_numpy()
    prev_dt = ch.start_time.to_numpy() - st.loc[idx - 1, "start_time"].to_numpy()
    # LGd quick onset: mean rate across units, 1 ms bins, change flashes
    u = s.units.index[s.units.group == "LGd"]
    edges = np.arange(-0.05, 0.15 + 1e-9, 0.001)
    cnt = np.zeros(len(edges) - 1)
    for uid in u:
        t = s.spikes(uid)
        for t0 in ch.start_time.to_numpy():
            a, b = np.searchsorted(t, [t0 - 0.05, t0 + 0.15])
            cnt += np.histogram(t[a:b] - t0, edges)[0]
    rate = cnt / (len(u) * len(ch) * 0.001)
    sm = np.convolve(rate, np.ones(5) / 5, mode="same")
    base = sm[(edges[:-1] < 0) & (edges[:-1] > -0.045)]
    thr = base.mean() + 3 * base.std()
    post = np.where((edges[:-1] > 0) & (sm > thr))[0]
    out[int(sid)] = dict(
        blocks=blocks.reset_index().to_dict(orient="records"),
        n_change_active=int(len(ch)),
        offset_ms=dict(median=float(np.median(off) * 1e3), min=float(off.min() * 1e3), max=float(off.max() * 1e3)),
        firstlick_minus_response_time_ms=dict(median=float(np.nanmedian(d_resp) * 1e3), p5=float(np.nanpercentile(d_resp, 5) * 1e3), p95=float(np.nanpercentile(d_resp, 95) * 1e3)),
        reward_minus_firstlick_ms=dict(median=float(np.nanmedian(d_rew) * 1e3), p5=float(np.nanpercentile(d_rew, 5) * 1e3), p95=float(np.nanpercentile(d_rew, 95) * 1e3)),
        hit_firstlick_time_since_prev_lick_s=dict(min=float(np.nanmin(prev)), p5=float(np.nanpercentile(prev, 5)), median=float(np.nanmedian(prev))),
        prechange_flash_omitted=int(prev_omit.sum()),
        prechange_flash_dt_ms=dict(min=float(prev_dt.min() * 1e3), max=float(prev_dt.max() * 1e3)),
        lgd_onset_ms_quick=float(edges[post[0]] * 1e3) if len(post) else None,
        lgd_peak_ms=float(edges[np.argmax(sm)] * 1e3),
    )
    print(sid, json.dumps(out[int(sid)]["offset_ms"]), out[int(sid)]["lgd_onset_ms_quick"], out[int(sid)]["firstlick_minus_response_time_ms"], out[int(sid)]["reward_minus_firstlick_ms"], file=sys.stderr, flush=True)
    del s
json.dump(out, sys.stdout, indent=1, default=str)
