"""Burst detection for every thalamic unit, with per-burst features and behaviour.

Three passes, all per session in parallel:

  --returnmaps   ISI return maps (pre-ISI vs post-ISI, log10 s) per region group and nucleus,
                 QC units and all units separately -> work/returnmaps/<sid>.npz
  --thresholds   pools the maps and picks each region's intraburst ISI threshold at the valley
                 between the burst mode and the tonic mode of the post-ISI distribution of
                 spikes that follow >= 100 ms of silence -> results/thresholds.json
  --events       candidate bursts = maximal runs of >= 2 spikes whose ISIs are all <= the region
                 threshold. No silence requirement: pre-burst silence is a feature, so the
                 classical low-threshold (LTS) burst (Lu, Guido & Sherman 1992: >= 100 ms silence,
                 ISIs <= 4 ms) is a label inside the set, not the detector.
                 -> work/events/<sid>.parquet, work/units/<sid>.parquet, work/occupancy/<sid>.parquet

--all runs the three passes in order. Session ids may follow any flag to restrict the run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from regions import THALAMUS_GROUPS  # noqa: E402
from session import ROOT, Behavior, load  # noqa: E402
from timing import log_timing  # noqa: E402

WORK = Path(os.environ.get("BURST_WORK", str(HERE.parent / "work")))
RESULTS = Path(os.environ.get("BURST_RESULTS", str(HERE.parent / "results")))
N_PROC = int(os.environ.get("N_PROC", "3"))  # 5 workers ran out of memory on 16 GB

LOG_EDGES = np.linspace(-3.5, 1.5, 101)  # log10 seconds, 0.32 ms to 32 s
CLASSIC_SILENCE, CLASSIC_ISI = 0.100, 0.004
MAX_ISI_COLS = 8  # intraburst ISIs stored per event (isi_1 .. isi_8)
SYNC_WINDOW = 0.010
DEFAULT_THRESHOLD = 0.004


def thalamic_units(s, qc_only=False) -> pd.DataFrame:
    u = s.units[s.units.group.isin(THALAMUS_GROUPS)]
    u = u[[s.has_spikes(i) for i in u.index]]
    return u[u.qc] if qc_only else u


DUPLICATE_ISI = 0.0002  # spikes < 0.2 ms after the previous one are sorter duplicates


def windowed_spikes(s, uid, lo, hi):
    """Spikes in [lo, hi) with duplicates removed; returns times, amplitudes, n_duplicates."""
    t = s.spikes(uid)
    a, b = np.searchsorted(t, [lo, hi])
    t, amp = t[a:b], s.amplitudes(uid)[a:b]
    keep = np.ones(len(t), bool)  # an empty window must give an empty mask
    keep[1:] = np.diff(t) >= DUPLICATE_ISI
    return t[keep], amp[keep], int((~keep).sum())


# ---------------------------------------------------------------- pass 1: return maps
def returnmaps(sid: int) -> None:
    s = load(sid)
    lo, hi = s.analysis_window()
    maps = {}
    for uid, row in thalamic_units(s).iterrows():
        t, _, _ = windowed_spikes(s, uid, lo, hi)
        if len(t) < 3:
            continue
        isi = np.log10(np.clip(np.diff(t), 1e-4, None))
        h = np.histogram2d(isi[:-1], isi[1:], [LOG_EDGES, LOG_EDGES])[0].astype(np.int64)
        for key in (f"group:{row.group}", f"nucleus:{row.structure_acronym}"):
            for q in (["all", "qc"] if row.qc else ["all"]):
                k = f"{q}|{key}"
                maps[k] = maps.get(k, 0) + h
    out = WORK / "returnmaps"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{sid}.npz", **maps)


def pick_threshold(h2: np.ndarray) -> dict:
    """Intraburst ISI threshold from the return map.

    Take the ISIs that follow >= 100 ms of silence (first ISI of a putative LTS burst) and
    convert counts per log bin to density per ms. The burst peak (1.5-6 ms) sits on a flat tonic
    background (median density at 15-40 ms). The threshold is where the density falls to half
    the peak height above that background, interpolated in log time and clipped to 3-8 ms.
    """
    centers = (LOG_EDGES[:-1] + LOG_EDGES[1:]) / 2
    width_ms = np.diff(10 ** LOG_EDGES) * 1e3
    counts = h2[centers >= np.log10(CLASSIC_SILENCE)].sum(axis=0).astype(float)
    dens = counts / width_ms
    ms = 10 ** centers * 1e3
    pk_rng = (ms >= 1.5) & (ms <= 6)
    bg = float(np.median(dens[(ms >= 15) & (ms <= 40)]))
    if counts.sum() < 200 or not pk_rng.any():
        return dict(threshold_s=DEFAULT_THRESHOLD, method="default", n=int(counts.sum()))
    pk = np.flatnonzero(pk_rng)[np.argmax(dens[pk_rng])]
    peak = float(dens[pk])
    if peak < 1.5 * bg:
        return dict(threshold_s=DEFAULT_THRESHOLD, method="no_peak", peak=peak, background=bg,
                    n=int(counts.sum()))
    half = bg + 0.5 * (peak - bg)
    after = np.flatnonzero((np.arange(len(ms)) > pk) & (dens < half))
    k = after[0]
    x0, x1 = centers[k - 1], centers[k]  # interpolate the crossing in log time
    y0, y1 = dens[k - 1], dens[k]
    xc = x0 + (y0 - half) / (y0 - y1) * (x1 - x0) if y0 != y1 else x1
    thr = float(np.clip(10 ** xc, 0.003, 0.008))
    return dict(threshold_s=thr, method="half_height", peak_ms=float(ms[pk]), peak=peak,
                background=bg, peak_to_background=peak / bg, n=int(counts.sum()))


def thresholds(sids) -> dict:
    pooled = {}
    for sid in sids:
        p = WORK / "returnmaps" / f"{sid}.npz"
        if not p.exists():
            continue
        with np.load(p) as z:
            for k in z.files:
                pooled[k] = pooled.get(k, 0) + z[k]
    out = {}
    for g in THALAMUS_GROUPS:
        k = f"qc|group:{g}"
        if k in pooled:
            out[g] = pick_threshold(pooled[k])
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "thresholds.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(WORK / "returnmaps_pooled.npz", edges=LOG_EDGES, **pooled)
    return out


# ---------------------------------------------------------------- pass 2: events
def find_events(t: np.ndarray, thr: float):
    """First and last spike index of each maximal run of ISIs <= thr (>= 2 spikes)."""
    isi = np.diff(t)
    short = np.r_[False, isi <= thr, False]
    d = np.diff(short.astype(np.int8))
    first = np.flatnonzero(d == 1)
    last = np.flatnonzero(d == -1)  # run of isi[first:last] -> spikes first..last
    return first, last, isi


def unit_events(t, amp, thr, lo, hi):
    first, last, isi = find_events(t, thr)
    n = last - first + 1
    if len(first) == 0:
        return None
    pre = np.where(first > 0, t[first] - t[np.clip(first - 1, 0, None)], np.inf)
    post = np.where(last < len(t) - 1, t[np.clip(last + 1, None, len(t) - 1)] - t[last], np.inf)
    pre = np.where(first > 0, pre, t[first] - lo)  # censored at the window edge
    post = np.where(last < len(t) - 1, post, hi - t[last])
    f = {
        "t_start": t[first], "t_end": t[last], "n_spikes": n.astype(np.int16),
        "duration_ms": ((t[last] - t[first]) * 1e3).astype(np.float32),
        "pre_silence_ms": (pre * 1e3).astype(np.float32),
        "post_silence_ms": (post * 1e3).astype(np.float32),
        "pre_censored": first == 0, "post_censored": last == len(t) - 1,
    }
    # intraburst ISIs
    for k in range(MAX_ISI_COLS):
        ok = n - 1 > k
        col = np.full(len(first), np.nan, np.float32)
        col[ok] = isi[first[ok] + k] * 1e3
        f[f"isi_{k + 1}"] = col
    f["isi_last"] = (isi[last - 1] * 1e3).astype(np.float32)
    f["isi_mean"] = (f["duration_ms"] / (n - 1)).astype(np.float32)
    # slope of log10 ISI against ISI index (deceleration > 0), events with >= 3 spikes
    seg = np.repeat(np.arange(len(first)), n - 1)
    idx = (np.arange(seg.size) - np.repeat(np.cumsum(n - 1) - (n - 1), n - 1)).astype(float)
    y = np.log10(isi[np.repeat(first, n - 1) + idx.astype(np.int64)])
    m = (n - 1).astype(float)
    sx, sy = np.bincount(seg, idx), np.bincount(seg, y)
    sxx, sxy = np.bincount(seg, idx * idx), np.bincount(seg, idx * y)
    den = m * sxx - sx * sx
    with np.errstate(invalid="ignore", divide="ignore"):
        f["isi_log_slope"] = np.where(m >= 2, (m * sxy - sx * sy) / den, np.nan).astype(np.float32)
    # spike amplitudes relative to the unit's median amplitude outside events
    in_event = np.zeros(len(t), bool)
    in_event[np.repeat(first, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)] = True
    ref = np.nanmedian(amp[~in_event]) if np.isfinite(amp).any() and (~in_event).any() else np.nan
    for k in range(MAX_ISI_COLS + 1):
        ok = n > k
        col = np.full(len(first), np.nan, np.float32)
        col[ok] = amp[first[ok] + k] / ref
        f[f"amp_{k + 1}"] = col
    f["amp_last"] = (amp[last] / ref).astype(np.float32)
    # firing context: spikes in the second before the event and the second after it
    f["rate_before_hz"] = (np.searchsorted(t, t[first]) - np.searchsorted(t, t[first] - 1.0)).astype(np.float32)
    f["rate_after_hz"] = (np.searchsorted(t, t[last] + 1.0, side="right")
                          - np.searchsorted(t, t[last], side="right")).astype(np.float32)
    # interval since the previous event of the same unit (inter-burst interval)
    ibi = np.r_[np.inf, t[first[1:]] - t[last[:-1]]]
    f["prev_event_ms"] = (ibi * 1e3).astype(np.float32)
    f["next_event_ms"] = (np.r_[t[first[1:]] - t[last[:-1]], np.inf] * 1e3).astype(np.float32)
    f["lts_classic"] = (pre >= CLASSIC_SILENCE) & (isi[first] <= CLASSIC_ISI)
    return pd.DataFrame(f), in_event


def synchrony(ev: pd.DataFrame, n_units: dict) -> pd.DataFrame:
    """Co-occurring event onsets (other units, +-10 ms) in the same group and in any thalamic group."""
    out = {}
    t_all = np.sort(ev.t_start.to_numpy())
    own = np.ones(len(ev))
    allc = np.searchsorted(t_all, ev.t_start + SYNC_WINDOW, side="right") - np.searchsorted(
        t_all, ev.t_start - SYNC_WINDOW)
    out["sync_thal"] = (allc - own).astype(np.int16)
    same = np.zeros(len(ev), np.int16)
    for g, sub in ev.groupby("group", observed=True):
        tg = np.sort(sub.t_start.to_numpy())
        c = np.searchsorted(tg, sub.t_start + SYNC_WINDOW, side="right") - np.searchsorted(tg, sub.t_start - SYNC_WINDOW)
        same[ev.index.get_indexer(sub.index)] = c - 1
    out["sync_group"] = same
    denom = ev.group.map(lambda g: max(n_units.get(g, 1) - 1, 1)).to_numpy(float)
    out["sync_group_frac"] = (same / denom).astype(np.float32)
    return pd.DataFrame(out, index=ev.index)


def events(sid: int, thr: dict) -> None:
    s = load(sid)
    lo, hi = s.analysis_window()
    units = thalamic_units(s)
    n_qc = units[units.qc].group.value_counts().to_dict()
    frames, urows = [], []
    for uid, row in units.iterrows():
        t, amp, n_dup = windowed_spikes(s, uid, lo, hi)
        th = thr.get(row.group, {}).get("threshold_s", DEFAULT_THRESHOLD)
        res = unit_events(t, amp, th, lo, hi) if len(t) >= 3 else None
        n_ev = 0
        if res is not None:
            df, in_event = res
            df.insert(0, "unit_id", np.int64(uid))
            frames.append(df)
            n_ev = len(df)
            lts_spikes = int(df.n_spikes[df.lts_classic].sum())
            ev_spikes = int(in_event.sum())
        else:
            lts_spikes = ev_spikes = 0
        urows.append(dict(
            session=sid, unit_id=int(uid), group=row.group, nucleus=row.structure_acronym, qc=bool(row.qc),
            quality=row.quality, amplitude_cutoff=row.amplitude_cutoff, isi_violations=row.isi_violations,
            presence_ratio=row.presence_ratio, waveform_duration=row.get("waveform_duration", np.nan),
            snr=row.get("snr", np.nan), threshold_s=th, n_spikes=len(t), n_duplicates=n_dup, rate_hz=len(t) / (hi - lo),
            n_events=n_ev, n_lts=int(frames[-1].lts_classic.sum()) if n_ev else 0,
            event_spike_fraction=ev_spikes / max(len(t), 1), lts_spike_fraction=lts_spikes / max(len(t), 1),
            dv=row.get("dorsal_ventral_ccf_coordinate", np.nan),
            ap=row.get("anterior_posterior_ccf_coordinate", np.nan),
            ml=row.get("left_right_ccf_coordinate", np.nan)))
    ev = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    meta = units[["group", "structure_acronym", "qc"]].rename(columns={"structure_acronym": "nucleus"})
    for d in ("events", "units", "occupancy"):
        (WORK / d).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(urows).to_parquet(WORK / "units" / f"{sid}.parquet")
    if not len(ev):
        return
    ev = ev.join(meta, on="unit_id")
    ev["group"] = ev.group.astype("category")
    ev = ev.join(synchrony(ev[ev.qc], n_qc)).fillna({"sync_thal": -1, "sync_group": -1})
    beh = Behavior(s)
    ev = pd.concat([ev, beh.at(ev.t_start.to_numpy())], axis=1)
    ev.insert(0, "session", np.int64(sid))
    ev.insert(1, "mouse", np.int64(s.meta["metadata"].get("mouse_id", -1)))
    ev.to_parquet(WORK / "events" / f"{sid}.parquet")

    # occupancy: 1-s bins with behaviour, for rates per unit time in each state
    edges = np.arange(lo, hi, 1.0)
    occ = beh.at(edges + 0.5)
    occ.insert(0, "t", edges)
    occ["licks"] = np.histogram(beh.licks, np.r_[edges, edges[-1] + 1])[0]
    occ["saccades"] = np.histogram(beh.saccades, np.r_[edges, edges[-1] + 1])[0]
    q = ev[ev.qc]
    for g in THALAMUS_GROUPS:
        sub = q[q.group == g]
        occ[f"units_{g}"] = n_qc.get(g, 0)
        occ[f"ev_{g}"] = np.histogram(sub.t_start, np.r_[edges, edges[-1] + 1])[0]
        occ[f"lts_{g}"] = np.histogram(sub.t_start[sub.lts_classic], np.r_[edges, edges[-1] + 1])[0]
    occ.insert(0, "session", np.int64(sid))
    occ.to_parquet(WORK / "occupancy" / f"{sid}.parquet")


# ---------------------------------------------------------------- driver
def _returnmaps(sid):
    with log_timing("returnmap", session=sid):
        returnmaps(sid)
    return sid


def _events(args):
    sid, thr = args
    if os.environ.get("SKIP_EXISTING") and (WORK / "occupancy" / f"{sid}.parquet").exists():
        return sid  # occupancy is written last, so its presence means the session finished
    with log_timing("events", session=sid):
        events(sid, thr)
    return sid


def available_sessions() -> list[int]:
    return sorted(int(p.parent.name) for p in ROOT.glob("*/meta.json"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--returnmaps", action="store_true")
    ap.add_argument("--thresholds", action="store_true")
    ap.add_argument("--events", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("sessions", nargs="*", type=int)
    a = ap.parse_args()
    sids = a.sessions or available_sessions()
    if a.all or a.returnmaps:
        with Pool(N_PROC) as pool:
            for sid in pool.imap_unordered(_returnmaps, sids):
                print("returnmap", sid, flush=True)
    if a.all or a.thresholds:
        with log_timing("thresholds"):
            thr = thresholds(sids)
        print(json.dumps(thr, indent=1), flush=True)
    if a.all or a.events:
        thr = json.loads((RESULTS / "thresholds.json").read_text())
        with Pool(N_PROC) as pool:
            for sid in pool.imap_unordered(_events, [(s, thr) for s in sids]):
                print("events", sid, flush=True)


if __name__ == "__main__":
    main()
