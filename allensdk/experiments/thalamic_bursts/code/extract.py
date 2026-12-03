"""Verify, extract and delete one VBN NWB file at a time (droplet, allensdk environment).

For each session in <nwb_dir>/<sid>/ecephys_session_<sid>.nwb:
  1. check its BLAKE2b hash against droplet/hashes.json (Allen manifest);
  2. write a compact cache to <out_dir>/<sid>/:
       units.parquet         every in-brain unit with quality metrics, waveform metrics,
                             structure, CCF coordinates and probe position
       spikes.npz            spike times (s) and amplitudes for thalamic, visual cortex and
                             SC/MRN units of any quality (unit k = times[offsets[k]:offsets[k+1]])
       stimulus_presentations, trials, licks, rewards, running_speed, eye_tracking,
       optotagging, invalid_times (.parquet), meta.json
  3. delete the NWB file once the cache is written, to keep disk use low.

Usage: python extract.py <nwb_dir> <out_dir> <hashes.json> [session_id ...]
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from allensdk.brain_observatory.ecephys.behavior_ecephys_session import (
    BehaviorEcephysSession,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regions import ACRONYM_TO_GROUP, CORTEX_GROUPS, REGION_GROUPS, THALAMUS_GROUPS  # noqa: E402
from timing import log_timing  # noqa: E402

# The first run kept thalamus, visual cortex and SC/MRN. The follow-up (bursts as a probe of other
# brain activity) sets ALL_SPIKE_GROUPS=1 to keep every region group, hippocampus included.
SPIKE_GROUPS = (set(REGION_GROUPS) if os.environ.get("ALL_SPIKE_GROUPS")
                else set(THALAMUS_GROUPS) | set(CORTEX_GROUPS) | {"SC_MRN"})


def blake2b(path: Path) -> str:
    h = hashlib.blake2b()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def to_parquet(df: pd.DataFrame, path: Path) -> None:
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].map(lambda v: v if v is None or isinstance(v, str) else str(v))
    df.to_parquet(path)


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def nwb_amplitudes(nwb_path: Path) -> dict:
    """Spike amplitudes per unit id straight from the NWB units table, if present."""
    out = {}
    with h5py.File(nwb_path, "r") as f:
        units = f["units"]
        if "spike_amplitudes" not in units:
            return out
        ids = units["id"][:]
        index = units["spike_amplitudes_index"][:]
        data = units["spike_amplitudes"]
        start = 0
        for uid, stop in zip(ids, index):
            out[int(uid)] = (start, int(stop))
            start = int(stop)
        out["_data"] = data[:]
    return out


def extract(nwb_path: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    session = BehaviorEcephysSession.from_nwb_path(str(nwb_path))

    units = session.get_units(filter_by_validity=False, filter_out_of_brain_units=False)
    channels = session.get_channels(filter_by_validity=False)
    keep = ["structure_acronym", "anterior_posterior_ccf_coordinate",
            "dorsal_ventral_ccf_coordinate", "left_right_ccf_coordinate",
            "probe_vertical_position", "probe_horizontal_position", "probe_id"]
    keep = [c for c in keep if c in channels.columns]
    units = units.drop(columns=[c for c in keep if c in units.columns]).merge(
        channels[keep], left_on="peak_channel_id", right_index=True, how="left")
    units = units[units.structure_acronym.notna() & (units.structure_acronym != "root")]
    units.index.name = "unit_id"
    units["group"] = units.structure_acronym.map(ACRONYM_TO_GROUP).fillna("other")
    to_parquet(units, out / "units.parquet")

    amps = nwb_amplitudes(nwb_path)
    ids = units.index[units.group.isin(SPIKE_GROUPS)].to_numpy()
    times, amp_chunks = [], []
    for u in ids:
        t = np.asarray(session.spike_times[u], dtype=np.float64)
        times.append(t)
        if int(u) in amps:
            a, b = amps[int(u)]
            amp = amps["_data"][a:b].astype(np.float32)
            amp_chunks.append(amp if len(amp) == len(t) else np.full(len(t), np.nan, np.float32))
        else:
            amp_chunks.append(np.full(len(t), np.nan, np.float32))
    offsets = np.concatenate([[0], np.cumsum([len(c) for c in times])])
    np.savez(out / "spikes.npz", unit_ids=ids, offsets=offsets,
             times=np.concatenate(times) if times else np.array([]),
             amplitudes=np.concatenate(amp_chunks) if amp_chunks else np.array([], np.float32))

    to_parquet(session.stimulus_presentations, out / "stimulus_presentations.parquet")
    to_parquet(session.trials, out / "trials.parquet")
    to_parquet(session.licks, out / "licks.parquet")
    to_parquet(session.rewards, out / "rewards.parquet")
    to_parquet(session.running_speed, out / "running_speed.parquet")
    to_parquet(session.eye_tracking, out / "eye_tracking.parquet")
    opto = getattr(session, "optotagging_table", None)
    if opto is not None and len(opto):
        to_parquet(opto, out / "optotagging.parquet")
    invalid = getattr(session, "invalid_times", None)
    if callable(invalid):
        invalid = invalid()
    if invalid is not None and len(invalid):
        to_parquet(pd.DataFrame(invalid), out / "invalid_times.parquet")

    meta = {"metadata": jsonable(session.metadata),
            "n_units_in_brain": int(len(units)), "n_units_with_spikes": int(len(ids)),
            "amplitudes_available": bool(amps)}
    try:
        meta["performance"] = jsonable(session.get_performance_metrics())
    except Exception as exc:  # noqa: BLE001
        meta["performance_error"] = repr(exc)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    nwb_dir, out_dir, hash_file = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    hashes = json.loads(hash_file.read_text())
    wanted = sys.argv[4:] or sorted(hashes)
    for sid in wanted:
        nwb = nwb_dir / sid / f"ecephys_session_{sid}.nwb"
        if (out_dir / sid / "meta.json").exists():
            print(sid, "already extracted", flush=True)
            continue
        if not nwb.exists() or Path(str(nwb) + ".aria2").exists():
            print(sid, "not downloaded yet, skipped", flush=True)
            continue
        with log_timing("hash", session=sid, bytes=nwb.stat().st_size):
            ok = blake2b(nwb) == hashes[sid]
        if not ok:
            print(sid, "HASH MISMATCH, file kept for inspection", flush=True)
            continue
        t0 = time.time()
        with log_timing("extract", session=sid):
            meta = extract(nwb, out_dir / sid)
        nwb.unlink()
        print(sid, f"extracted in {time.time() - t0:.0f}s, amplitudes={meta['amplitudes_available']}",
              flush=True)


if __name__ == "__main__":
    main()
