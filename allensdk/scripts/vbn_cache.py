"""Shared loader for the compact Visual Behavior Neuropixels cache built by vbn_extract.py.

    from vbn_cache import SESSIONS, load_session, bin_counts

    s = load_session(1064639378)            # QC-filtered by default
    s.units                                  # DataFrame indexed by unit_id, with 'group' column
    s.spikes(unit_id)                        # np.ndarray of spike times (s)
    s.stim, s.trials, s.licks, s.rewards     # DataFrames
    s.running, s.eye                         # running speed (cm/s), eye tracking
    counts = bin_counts(s, s.units.index[s.units.group == "LGd"], edges)

Region groups follow the Allen CCF acronyms in units.structure_acronym. Motor thalamus
(VAL, VM) was not recorded in this dataset; SC deep layers and MRN are the closest
movement-related structures available.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/data/vbn/compact")
SESSIONS_CSV = Path("/data/vbn/sessions_selected.csv")

REGION_GROUPS = {
    # first-order and higher-order visual thalamus
    "LGd": ["LGd", "LGd-sh", "LGd-co", "LGd-ip"],
    "LP": ["LP"],
    # auditory and multisensory posterior thalamus
    "MG": ["MGv", "MGd", "MGm"],
    "post_thal": ["SGN", "PIL", "POL", "PoT", "PP"],
    # other thalamus, including the unassigned 'TH' label
    "other_thal": ["TH", "Eth", "LGv", "IntG", "IGL", "SPFp", "DT", "VPLpc", "LT", "RT", "LD", "PO", "VPM", "VPL"],
    "VISp": ["VISp"],
    "VIS_higher": ["VISl", "VISal", "VISrl", "VISam", "VISpm", "VISli", "VISmma", "VISmmp", "VISrll", "VIS"],
    # movement-related midbrain
    "SC_MRN": ["SCig", "SCiw", "SCdg", "SCdw", "SCm", "MRN"],
    "other_midbrain": ["APN", "MB", "NOT", "SNr", "SNc", "PPT", "RN", "NB", "OP", "SAG", "ICe"],
    "hippocampus": ["CA1", "CA2", "CA3", "DG", "DG-mo", "DG-po", "DG-sg", "SUB", "ProS", "POST", "PRE", "HPF"],
}
ACRONYM_TO_GROUP = {a: g for g, acrs in REGION_GROUPS.items() for a in acrs}
THALAMUS_GROUPS = ["LGd", "LP", "MG", "post_thal", "other_thal"]

QC_DEFAULT = dict(amplitude_cutoff=0.1, presence_ratio=0.9, isi_violations=0.5)


def _sessions() -> pd.DataFrame:
    if SESSIONS_CSV.exists():
        return pd.read_csv(SESSIONS_CSV, index_col="ecephys_session_id")
    return pd.DataFrame(index=sorted(int(p.name) for p in ROOT.iterdir() if (p / "meta.json").exists()))


SESSIONS = _sessions()


@dataclass
class Session:
    session_id: int
    units: pd.DataFrame
    stim: pd.DataFrame
    trials: pd.DataFrame
    licks: pd.DataFrame
    rewards: pd.DataFrame
    running: pd.DataFrame
    eye: pd.DataFrame
    invalid_times: pd.DataFrame | None
    meta: dict
    _times: np.ndarray = field(repr=False)
    _offsets: dict = field(repr=False)

    def spikes(self, unit_id: int) -> np.ndarray:
        a, b = self._offsets[int(unit_id)]
        return self._times[a:b]


def load_session(session_id: int, qc: bool = True, root: Path = ROOT) -> Session:
    d = Path(root) / str(session_id)
    units = pd.read_parquet(d / "units.parquet")
    units["group"] = units["structure_acronym"].map(ACRONYM_TO_GROUP).fillna("other")
    if qc:
        units = units[
            (units["quality"] == "good")
            & (units["amplitude_cutoff"] < QC_DEFAULT["amplitude_cutoff"])
            & (units["presence_ratio"] > QC_DEFAULT["presence_ratio"])
            & (units["isi_violations"] < QC_DEFAULT["isi_violations"])
        ]
    npz = np.load(d / "spikes.npz")
    ids, offsets = npz["unit_ids"], npz["offsets"]
    off = {int(u): (int(offsets[k]), int(offsets[k + 1])) for k, u in enumerate(ids)}
    invalid = d / "invalid_times.parquet"
    return Session(
        session_id=int(session_id),
        units=units,
        stim=pd.read_parquet(d / "stimulus_presentations.parquet"),
        trials=pd.read_parquet(d / "trials.parquet"),
        licks=pd.read_parquet(d / "licks.parquet"),
        rewards=pd.read_parquet(d / "rewards.parquet"),
        running=pd.read_parquet(d / "running_speed.parquet"),
        eye=pd.read_parquet(d / "eye_tracking.parquet"),
        invalid_times=pd.read_parquet(invalid) if invalid.exists() else None,
        meta=json.loads((d / "meta.json").read_text()),
        _times=npz["times"],
        _offsets=off,
    )


def bin_counts(session: Session, unit_ids, edges: np.ndarray) -> np.ndarray:
    """Spike counts, shape (n_units, len(edges) - 1)."""
    out = np.zeros((len(unit_ids), len(edges) - 1), dtype=np.int32)
    for k, u in enumerate(unit_ids):
        out[k] = np.histogram(session.spikes(u), bins=edges)[0]
    return out


def aligned_counts(session: Session, unit_ids, event_times, window=(-0.5, 1.0), bin_size=0.01) -> np.ndarray:
    """Event-aligned spike counts, shape (n_units, n_events, n_bins)."""
    rel = np.arange(window[0], window[1] + bin_size / 2, bin_size)
    out = np.zeros((len(unit_ids), len(event_times), len(rel) - 1), dtype=np.int16)
    event_times = np.asarray(event_times)
    for k, u in enumerate(unit_ids):
        t = session.spikes(u)
        lo = np.searchsorted(t, event_times + window[0])
        hi = np.searchsorted(t, event_times + window[1])
        for j, (a, b) in enumerate(zip(lo, hi)):
            if b > a:
                out[k, j] = np.histogram(t[a:b] - event_times[j], bins=rel)[0]
    return out
