"""Label every valid QC event with its burst type and build the per-session behaviour tables.

    python label_events.py            all sessions (N_PROC workers), then the per-burst table

Per session:
  work/labels/<sid>.parquet     QC events at valid times: type (consensus), k-means and GMM labels,
                                intrinsic features and behaviour
  work/occ_types/<sid>.parquet  1-s occupancy bins with event counts per region x type
  work/trigger/<sid>.parquet    events and time per stimulus-trigger state (10-ms grid)
  work/peri/<sid>.parquet       event counts around saccades and lick-bout onsets (+-1 s, 50 ms)
Then results/bursts_table.parquet (zstd): every event except plain tonic doublets (2 spikes,
< 100 ms pre-silence), plus a 10% random sample of those, with a `weight` column (10 or 1).
"""

from __future__ import annotations

import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402
from regions import THALAMUS_GROUPS  # noqa: E402
from session import Behavior, load  # noqa: E402
from timing import log_timing  # noqa: E402

ROOT = HERE.parent
WORK, RESULTS = ROOT / "work", ROOT / "results"
N_PROC = int(os.environ.get("N_PROC", "3"))
PERI_EDGES = np.round(np.arange(-1.0, 1.0001, 0.05), 3)
BEH = ["block", "block_id", "run_speed", "running", "pupil_z", "pupil_dz", "trigger", "since_onset",
       "since_saccade", "until_saccade", "since_lick", "until_lick", "since_reward",
       "rewards_last_2min", "trial_outcome"]
KEEP_RAW = ["n_spikes", "duration_ms", "isi_1", "isi_2", "isi_last", "pre_silence_ms", "post_silence_ms",
            "amp_1", "amp_last", "prev_event_ms", "next_event_ms", "rate_before_hz", "rate_after_hz", "sync_thal"]
# columns of the per-burst table (and of work/labels); floats stored as float32
TABLE_COLS = ["session", "mouse", "unit_id", "group", "nucleus", "t_start", "type", "n_spikes", "duration_ms",
              "isi_1", "isi_2", "isi_last", "isi_prog", "pre_silence_ms", "post_silence_ms", "prev_event_ms",
              "rate_before_hz", "rate_after_hz", "amp_dec", "sync_thal", "sync_rel", "lts_classic",
              "plain_tonic_doublet", "block", "running", "run_speed", "pupil_z", "trigger", "since_onset",
              "since_saccade", "since_lick", "since_reward", "rewards_last_2min", "trial_outcome"]

_MODELS = {}


class _Unpickler(pickle.Unpickler):
    """models.pkl was written by `python cluster.py`, so its classes live in __main__."""

    def find_class(self, module, name):
        if module == "__main__":
            import cluster
            return getattr(cluster, name)
        return super().find_class(module, name)


def models():
    if not _MODELS:
        with open(WORK / "cluster" / "consensus.pkl", "rb") as f:
            _MODELS.update(pickle.load(f))
        with open(WORK / "cluster" / "models.pkl", "rb") as f:
            m = _Unpickler(f).load()
        _MODELS["kmeans"], _MODELS["gmm"] = m["kmeans"], m["gmm"]
        _MODELS["sync_base"] = pd.read_csv(RESULTS / "sync_base.csv").set_index("session").sync_base
    return _MODELS


def label_session(sid: int):
    M = models()
    cols = list(dict.fromkeys(F.KEY_COLS + KEEP_RAW + BEH))
    ev = pd.read_parquet(WORK / "events" / f"{sid}.parquet", columns=cols)
    ev = ev[F.valid_mask(ev)].reset_index(drop=True)
    X = F.compute(ev, M["sync_base"].loc[sid])
    X["log_n"] = F.dequantise_n(ev.n_spikes.to_numpy(), sid)
    Z = ((X[M["features"]] - M["mu"][M["features"]]) / M["sd"][M["features"]]).to_numpy(np.float32)
    M["knn"].n_jobs = 2
    ev["type"] = M["knn"].predict(Z).astype(np.int8)
    # k-means and GMM labels for the sensitivity check (types as single methods would give them)
    kmeans_lab = M["kmeans"].predict(Z).astype(np.int8)
    gmm_lab = M["gmm"].predict(Z).astype(np.int8)
    ev["amp_dec"], ev["sync_rel"], ev["isi_prog"] = X.amp_dec.values, X.sync_rel.values, X.isi_prog.values
    del X, Z
    ev["group"] = ev.group.astype(str)
    ev["plain_tonic_doublet"] = (ev.n_spikes == 2) & (ev.pre_silence_ms < 100)
    (WORK / "labels").mkdir(exist_ok=True)
    tab = ev[TABLE_COLS].copy()
    for c in tab.columns:
        if tab[c].dtype == np.float64 and c != "t_start":
            tab[c] = tab[c].astype(np.float32)
    tab["sync_thal"] = tab.sync_thal.astype(np.int16)
    tab["rewards_last_2min"] = tab.rewards_last_2min.astype(np.int8)
    tab["session"], tab["mouse"] = tab.session.astype(np.int32), tab.mouse.astype(np.int32)
    tab.to_parquet(WORK / "labels" / f"{sid}.parquet", compression="zstd")
    del tab
    K = len(np.unique(M["labels_eac"]))
    # agreement of the consensus type with k-means / GMM labels on all events of this session
    (WORK / "label_xtab").mkdir(exist_ok=True)
    pd.DataFrame({"type": ev.type.to_numpy(), "kmeans": kmeans_lab, "gmm": gmm_lab, "group": ev.group.to_numpy()}
                 ).value_counts().rename("n").reset_index().assign(session=sid).to_parquet(
        WORK / "label_xtab" / f"{sid}.parquet")
    ev = ev[["group", "type", "t_start", "block", "trigger", "n_spikes", "lts_classic"]]

    # 1-s occupancy with per-type counts
    occ = pd.read_parquet(WORK / "occupancy" / f"{sid}.parquet")
    edges = np.r_[occ.t.to_numpy(), occ.t.to_numpy()[-1] + 1.0]
    for g in THALAMUS_GROUPS:
        sub = ev[ev.group == g]
        for k in range(K):
            occ[f"ev_{g}_t{k}"] = np.histogram(sub.t_start[sub.type == k], edges)[0].astype(np.int32)
        occ[f"evall_{g}"] = np.histogram(sub.t_start, edges)[0].astype(np.int32)
    (WORK / "occ_types").mkdir(exist_ok=True)
    occ.to_parquet(WORK / "occ_types" / f"{sid}.parquet")

    # stimulus-trigger states on a 10-ms grid (time per state) and event counts per state
    s = load(sid)
    beh = Behavior(s)
    lo, hi = s.analysis_window()
    grid = np.arange(lo, hi, 0.01) + 0.005
    gb = beh.at(grid)
    ok = ~gb.invalid.to_numpy() & (gb.block != "between").to_numpy()
    state = (gb.block.astype(str) + "|" + gb.trigger.astype(str))[ok]
    tt = state.value_counts().rename("seconds") * 0.01
    est = ev.block.astype(str) + "|" + ev.trigger.astype(str)
    cnt = ev.assign(state=est).groupby(["group", "type", "state"]).size().rename("n").reset_index()
    cnt = cnt.merge(tt, left_on="state", right_index=True, how="left")
    cnt["session"] = sid
    (WORK / "trigger").mkdir(exist_ok=True)
    cnt.to_parquet(WORK / "trigger" / f"{sid}.parquet")

    # peri-saccade and peri-lick-bout counts (valid triggers only)
    def valid_times(t):
        t = np.asarray(t)
        b = beh.at(t)
        return t[~b.invalid.to_numpy() & (b.block != "between").to_numpy()], b[~b.invalid.to_numpy() & (b.block != "between").to_numpy()]

    lk = beh.licks
    bouts = lk[np.r_[True, np.diff(lk) > 1.0]] if len(lk) else lk
    rows = []
    for name, trig in (("saccade", beh.saccades), ("lick_bout", bouts)):
        trig, tb = valid_times(trig)
        if not len(trig):
            continue
        for run_state in (True, False):
            tsel = trig[tb.running.to_numpy() == run_state]
            if not len(tsel):
                continue
            for (g, k), sub in ev.groupby(["group", "type"]):
                ts = np.sort(sub.t_start.to_numpy())
                lo_i = np.searchsorted(ts, tsel - 1.0)
                hi_i = np.searchsorted(ts, tsel + 1.0)
                rel = np.concatenate([ts[a:b] - t0 for a, b, t0 in zip(lo_i, hi_i, tsel)]) if len(tsel) else np.array([])
                h = np.histogram(rel, PERI_EDGES)[0]
                rows.append(dict(session=sid, trigger=name, running=run_state, group=g, type=int(k),
                                 n_trig=len(tsel), **{f"b{i}": int(v) for i, v in enumerate(h)}))
    (WORK / "peri").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_parquet(WORK / "peri" / f"{sid}.parquet")
    return sid, len(ev)


def _run(sid):
    with log_timing("label_session", session=sid):
        return label_session(sid)


def burst_table(sids):
    """Concatenate labelled events into one zstd parquet, thinning plain tonic doublets to 10%."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    out = RESULTS / "bursts_table.parquet"
    writer, n_full, n_kept = None, 0, 0
    for sid in sids:
        ev = pd.read_parquet(WORK / "labels" / f"{sid}.parquet")
        n_full += len(ev)
        rng = np.random.default_rng(sid)
        keep = ~ev.plain_tonic_doublet.to_numpy() | (rng.random(len(ev)) < 0.10)
        ev = ev[keep].copy()
        ev["weight"] = np.where(ev.plain_tonic_doublet, 10, 1).astype(np.int8)
        for c in ("group", "nucleus", "block", "trigger", "trial_outcome"):
            ev[c] = ev[c].astype(str)
        ev = ev.drop(columns=["nucleus", "since_onset", "duration_ms"])
        n_kept += len(ev)
        t = pa.Table.from_pandas(ev, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out, t.schema, compression="zstd")
        writer.write_table(t.cast(writer.schema))
    writer.close()
    return n_full, n_kept, out.stat().st_size


def main():
    sids = sorted(int(p.stem) for p in (WORK / "events").glob("*.parquet"))
    if len(sys.argv) > 1 and sys.argv[1] != "table":
        sids = [int(a) for a in sys.argv[1:]]
    if not (len(sys.argv) > 1 and sys.argv[1] == "table"):
        with log_timing("label_events"):
            with Pool(N_PROC) as pool:
                for sid, n in pool.imap_unordered(_run, sids):
                    print("labelled", sid, n, flush=True)
    with log_timing("burst_table"):
        n_full, n_kept, size = burst_table(sids)
    print(f"burst table: {n_kept} of {n_full} events kept, {size / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
