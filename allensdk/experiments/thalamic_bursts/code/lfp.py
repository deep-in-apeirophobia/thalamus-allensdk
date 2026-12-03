"""Extract three LFP channels per session from one VBN probe LFP file (follow-up droplet).

For each probe in droplet/lfp_probes.json (one per unflagged session: the probe with the most
thalamic units that also crosses visual cortex and CA1), keep:

  VIS   the visual-cortex channel at the median depth of the probe's VIS channels
  CA1   the CA1 channel with the most 150-250 Hz (ripple-band) power in a 5-min segment
  TH    the LGd/LP channel at the median depth of those channels (other thalamus if none)

Data are resampled onto a regular 1250 Hz grid and written to work/lfp/<sid>.npz in microvolts.
The NWB file is hash-checked first and deleted afterwards.

Usage: python lfp.py <lfp_dir> <n_workers> [session ...]
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from timing import log_timing  # noqa: E402

ROOT = HERE.parent
WORK = Path(os.environ.get("BURST_WORK", ROOT / "work"))
FS = 1250.0
PROBES = {p["session"]: p for p in json.loads((ROOT / "droplet" / "lfp_probes.json").read_text())}
VISUAL_THAL = ("LGd", "LGd-sh", "LGd-co", "LGd-ip", "LP")
OTHER_THAL = ("MGv", "MGd", "MGm", "SGN", "PIL", "POL", "PoT", "PP", "TH", "Eth", "LGv", "IntG")


def blake2b(path: Path) -> str:
    h = hashlib.blake2b()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def median_depth(cands: list[int], vpos: np.ndarray) -> int | None:
    if not cands:
        return None
    order = np.argsort(vpos[cands])
    return cands[order[len(order) // 2]]


def process(sid: int, lfp_dir: Path) -> dict:
    p = PROBES[sid]
    path = lfp_dir / f"{sid}_{p['probe']}.nwb"
    if blake2b(path) != p["hash"]:
        return dict(session=sid, status="hash mismatch")
    with h5py.File(path, "r") as f:
        acq = f["acquisition"]
        key = next(iter(acq.keys()))
        ds = acq[key][f"{key}_data"]
        el = f["general/extracellular_ephys/electrodes"]
        row = ds["electrodes"][:]
        loc = el["location"][:].astype(str)[row]
        vpos = el["probe_vertical_position"][:][row]
        valid = el["valid_data"][:][row]
        ts = ds["timestamps"][:]
        n_t = len(ts)
        ok = lambda names: [i for i in range(len(loc)) if valid[i] and loc[i] in names]  # noqa: E731
        vis = median_depth([i for i in range(len(loc)) if valid[i] and loc[i].startswith("VIS")], vpos)
        th = median_depth(ok(VISUAL_THAL), vpos)
        if th is None:
            th = median_depth(ok(OTHER_THAL), vpos)
        ca1_c = ok(("CA1",))
        ca1 = None
        if ca1_c:
            a = n_t // 2
            seg = ds["data"][a:a + int(300 * FS), :][:, ca1_c].astype(np.float64)
            sos = butter(4, [150, 250], btype="band", fs=FS, output="sos")
            ca1 = ca1_c[int(np.argmax((sosfiltfilt(sos, seg, axis=0) ** 2).mean(0)))]
        chans = {"VIS": vis, "CA1": ca1, "TH": th}
        picked = sorted({c for c in chans.values() if c is not None})
        raw = ds["data"][:, picked] if picked else np.zeros((n_t, 0), np.float32)
    grid = ts[0] + np.arange(int((ts[-1] - ts[0]) * FS)) / FS
    out = {}
    scale = 1e6 if np.nanmedian(np.abs(raw)) < 1e-2 else 1.0  # volts -> microvolts
    for name, c in chans.items():
        if c is None:
            continue
        out[name] = (np.interp(grid, ts, raw[:, picked.index(c)]) * scale).astype(np.float32)
    jitter = float(np.max(np.abs(np.diff(ts[: min(n_t, 200000)]) - 1 / FS)))
    (WORK / "lfp").mkdir(parents=True, exist_ok=True)
    np.savez(WORK / "lfp" / f"{sid}.npz", t0=ts[0], fs=FS, **out)
    meta = dict(session=sid, status="ok", probe=p["probe"], n_samples=int(len(grid)), max_dt_jitter_s=jitter,
                scale=scale, **{f"{k}_location": (str(loc[c]) if c is not None else None) for k, c in chans.items()},
                **{f"{k}_vpos": (int(vpos[c]) if c is not None else None) for k, c in chans.items()})
    path.unlink()
    return meta


def _run(args):
    sid, lfp_dir = args
    with log_timing("lfp_extract", session=sid, run="probe"):
        try:
            return process(sid, lfp_dir)
        except Exception as exc:  # noqa: BLE001
            return dict(session=sid, status=f"error: {exc!r}")


def main() -> None:
    lfp_dir, n = Path(sys.argv[1]), int(sys.argv[2])
    sids = [int(s) for s in sys.argv[3:]] or sorted(PROBES)
    sids = [s for s in sids if (lfp_dir / f"{s}_{PROBES[s]['probe']}.nwb").exists()]
    log = WORK / "lfp_meta.jsonl"
    with Pool(n) as pool:
        for meta in pool.imap_unordered(_run, [(s, lfp_dir) for s in sids]):
            print(json.dumps(meta), flush=True)
            with open(log, "a") as f:
                f.write(json.dumps(meta) + "\n")


if __name__ == "__main__":
    main()
