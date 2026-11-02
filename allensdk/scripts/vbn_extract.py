"""Extract a compact per-session cache from Visual Behavior Neuropixels NWB files.

For each session, writes to <out>/<session_id>/:
  units.parquet          all in-brain units with quality metrics, structure, CCF, depth
  spikes.npz             spike times for every unit in units.parquet
                         (unit_ids, offsets, times; unit k = times[offsets[k]:offsets[k+1]])
  stimulus_presentations.parquet, trials.parquet, licks.parquet, rewards.parquet,
  running_speed.parquet, eye_tracking.parquet, invalid_times.parquet
  meta.json              session metadata and performance metrics

Usage: python vbn_extract.py <sessions_dir> <out_dir> [session_id ...]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from allensdk.brain_observatory.ecephys.behavior_ecephys_session import (
    BehaviorEcephysSession,
)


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
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def extract(nwb_path: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    session = BehaviorEcephysSession.from_nwb_path(str(nwb_path))

    units = session.get_units(filter_by_validity=False, filter_out_of_brain_units=False)
    channels = session.get_channels(filter_by_validity=False)
    keep = [
        "structure_acronym",
        "anterior_posterior_ccf_coordinate",
        "dorsal_ventral_ccf_coordinate",
        "left_right_ccf_coordinate",
        "probe_vertical_position",
        "probe_horizontal_position",
        "probe_id",
    ]
    keep = [c for c in keep if c in channels.columns]
    units = units.merge(
        channels[keep], left_on="peak_channel_id", right_index=True, how="left"
    )
    in_brain = units["structure_acronym"].notna() & (units["structure_acronym"] != "root")
    units = units[in_brain]
    units.index.name = "unit_id"
    to_parquet(units, out / "units.parquet")

    spike_times = session.spike_times
    ids = units.index.to_numpy()
    chunks = [np.asarray(spike_times[u], dtype=np.float64) for u in ids]
    offsets = np.concatenate([[0], np.cumsum([len(c) for c in chunks])])
    np.savez(
        out / "spikes.npz",
        unit_ids=ids,
        offsets=offsets,
        times=np.concatenate(chunks) if chunks else np.array([]),
    )

    to_parquet(session.stimulus_presentations, out / "stimulus_presentations.parquet")
    to_parquet(session.trials, out / "trials.parquet")
    to_parquet(session.licks, out / "licks.parquet")
    to_parquet(session.rewards, out / "rewards.parquet")
    to_parquet(session.running_speed, out / "running_speed.parquet")
    to_parquet(session.eye_tracking, out / "eye_tracking.parquet")
    invalid = None
    for name in ("invalid_times", "get_invalid_times"):
        attr = getattr(session, name, None)
        if attr is not None:
            invalid = attr() if callable(attr) else attr
            break
    if invalid is not None and len(invalid):
        to_parquet(pd.DataFrame(invalid), out / "invalid_times.parquet")

    meta = {"metadata": jsonable(session.metadata)}
    try:
        meta["performance"] = jsonable(session.get_performance_metrics())
    except Exception as exc:  # noqa: BLE001
        meta["performance_error"] = repr(exc)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


def main() -> None:
    sessions_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    wanted = set(sys.argv[3:])
    for nwb in sorted(sessions_dir.glob("*/ecephys_session_*.nwb")):
        sid = nwb.parent.name
        if wanted and sid not in wanted:
            continue
        if nwb.with_suffix(".nwb.aria2").exists():
            print(sid, "still downloading, skipped", flush=True)
            continue
        if (out_dir / sid / "meta.json").exists():
            print(sid, "already done", flush=True)
            continue
        t0 = time.time()
        extract(nwb, out_dir / sid)
        print(sid, f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
