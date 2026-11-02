"""Small, lazy data adapter for the Allen Brain Observatory releases.

Catalog calls only read release metadata. A session NWB is fetched only when
``load_session(..., allow_download=True)`` is called explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd


class Dataset(str, Enum):
    SYNTHETIC = "synthetic"
    VISUAL_CODING_NEUROPIXELS = "visual-coding-neuropixels"
    VISUAL_BEHAVIOR_NEUROPIXELS = "visual-behavior-neuropixels"
    VISUAL_BEHAVIOR_OPHYS = "visual-behavior-ophys"


DATASET_LABELS = {
    Dataset.SYNTHETIC: "Synthetic demo (generated data)",
    Dataset.VISUAL_CODING_NEUROPIXELS: "Visual Coding Neuropixels",
    Dataset.VISUAL_BEHAVIOR_NEUROPIXELS: "Visual Behavior Neuropixels",
    Dataset.VISUAL_BEHAVIOR_OPHYS: "Visual Behavior Ophys",
}


def _dataset(value: Dataset | str) -> Dataset:
    try:
        return Dataset(value)
    except ValueError as error:
        choices = ", ".join(item.value for item in Dataset)
        raise ValueError(f"Unknown dataset {value!r}. Choose one of: {choices}") from error


def _cache(dataset: Dataset, cache_dir: str | Path) -> Any:
    """Build an SDK cache while keeping AllenSDK imports off the import path."""
    cache_dir = Path(cache_dir).expanduser()
    if dataset is Dataset.VISUAL_CODING_NEUROPIXELS:
        from allensdk.brain_observatory.ecephys.ecephys_project_cache import (
            EcephysProjectCache,
        )

        return EcephysProjectCache.from_warehouse(
            manifest=str(cache_dir / "manifest.json")
        )
    if dataset is Dataset.VISUAL_BEHAVIOR_NEUROPIXELS:
        from allensdk.brain_observatory.behavior.behavior_project_cache import (
            VisualBehaviorNeuropixelsProjectCache,
        )

        return VisualBehaviorNeuropixelsProjectCache.from_s3_cache(cache_dir=cache_dir)
    if dataset is Dataset.VISUAL_BEHAVIOR_OPHYS:
        from allensdk.brain_observatory.behavior.behavior_project_cache import (
            VisualBehaviorOphysProjectCache,
        )

        return VisualBehaviorOphysProjectCache.from_s3_cache(cache_dir=cache_dir)
    raise ValueError("The synthetic dataset does not use an AllenSDK cache")


def _first_file(cache_dir: Path, names: Iterable[str]) -> Path | None:
    for name in names:
        matches = sorted(cache_dir.glob(name))
        if matches:
            return matches[-1]
    return None


def _nwb_path(dataset: Dataset, cache_dir: Path, item_id: int) -> Path | None:
    patterns = {
        Dataset.VISUAL_CODING_NEUROPIXELS: [
            f"session_{item_id}/session_{item_id}.nwb"
        ],
        Dataset.VISUAL_BEHAVIOR_NEUROPIXELS: [
            f"**/ecephys_sessions/ecephys_session_{item_id}.nwb"
        ],
        Dataset.VISUAL_BEHAVIOR_OPHYS: [
            f"**/behavior_ophys_experiments/behavior_ophys_experiment_{item_id}.nwb"
        ],
    }
    return _first_file(cache_dir, patterns[dataset])


def _read_local_catalog(dataset: Dataset, cache_dir: Path) -> pd.DataFrame | None:
    patterns = {
        Dataset.VISUAL_CODING_NEUROPIXELS: ["sessions.csv"],
        Dataset.VISUAL_BEHAVIOR_NEUROPIXELS: ["**/project_metadata/ecephys_sessions.csv"],
        Dataset.VISUAL_BEHAVIOR_OPHYS: ["**/project_metadata/ophys_experiment_table.csv"],
    }
    path = _first_file(cache_dir, patterns[dataset])
    if path is None:
        return None
    table = pd.read_csv(path)
    id_columns = {
        Dataset.VISUAL_CODING_NEUROPIXELS: ("id", "ecephys_session_id"),
        Dataset.VISUAL_BEHAVIOR_NEUROPIXELS: (
            "ecephys_session_id",
            "ecephys_session_id",
        ),
        Dataset.VISUAL_BEHAVIOR_OPHYS: (
            "ophys_experiment_id",
            "ophys_experiment_id",
        ),
    }
    source, index_name = id_columns[dataset]
    if source not in table.columns:
        raise ValueError(f"Metadata file {path} has no {source!r} column")
    table = table.set_index(source)
    table.index.name = index_name
    return table


def load_catalog(dataset: Dataset | str, cache_dir: str | Path) -> pd.DataFrame:
    """Return loadable sessions or experiments without fetching any NWB files."""
    selected = _dataset(dataset)
    if selected is Dataset.SYNTHETIC:
        table = pd.DataFrame(
            {
                "session_type": ["SYNTHETIC_DEMO"],
                "subject": ["generated mouse"],
                "sample_count": [24],
                "duration_seconds": [120.0],
                "synthetic": [True],
                "cached": [True],
            },
            index=pd.Index([1], name="session_id"),
        )
        return table

    directory = Path(cache_dir).expanduser()
    table = _read_local_catalog(selected, directory)
    if table is None:
        cache = _cache(selected, directory)
        if selected is Dataset.VISUAL_CODING_NEUROPIXELS:
            table = cache.get_session_table()
        elif selected is Dataset.VISUAL_BEHAVIOR_NEUROPIXELS:
            table = cache.get_ecephys_session_table(filter_abnormalities=False)
        else:
            table = cache.get_ophys_experiment_table()
    table = table.copy()
    table["cached"] = [
        _nwb_path(selected, directory, int(item_id)) is not None
        for item_id in table.index
    ]
    return table


def load_session(
    dataset: Dataset | str,
    cache_dir: str | Path,
    session_id: int,
    *,
    allow_download: bool = False,
) -> Any:
    """Load one session or experiment, optionally permitting an NWB download."""
    selected = _dataset(dataset)
    item_id = int(session_id)
    if selected is Dataset.SYNTHETIC:
        if item_id != 1:
            raise KeyError("The synthetic dataset contains only session 1")
        return _synthetic_session()

    directory = Path(cache_dir).expanduser()
    if not allow_download and _nwb_path(selected, directory, item_id) is None:
        raise FileNotFoundError(
            f"Session {item_id} is not cached. Enable downloads to fetch its NWB file."
        )
    cache = _cache(selected, directory)
    if selected is Dataset.VISUAL_CODING_NEUROPIXELS:
        return cache.get_session_data(item_id)
    if selected is Dataset.VISUAL_BEHAVIOR_NEUROPIXELS:
        return cache.get_ecephys_session(ecephys_session_id=item_id)
    return cache.get_behavior_ophys_experiment(ophys_experiment_id=item_id)


def get_samples(dataset: Dataset | str, session: Any) -> pd.DataFrame:
    """Return units with channel anatomy, or the ophys cell table."""
    selected = _dataset(dataset)
    if selected is Dataset.SYNTHETIC:
        return session.samples.copy()
    if selected is Dataset.VISUAL_CODING_NEUROPIXELS:
        return session.units.copy()
    if selected is Dataset.VISUAL_BEHAVIOR_NEUROPIXELS:
        from .brain import CCF_COLUMNS, join_peak_channel_coordinates

        units = session.get_units().copy()
        channels = session.get_channels()
        channel_key = "peak_channel_id"
        if channel_key not in units.columns:
            channel_key = "ecephys_channel_id"
        units = join_peak_channel_coordinates(units, channels)
        remaining_channels = channels.drop(columns=list(CCF_COLUMNS), errors="ignore")
        return units.join(
            remaining_channels, on=channel_key, rsuffix="_channel"
        )
    return session.cell_specimen_table.copy()


def get_spike_times(
    session: Any, sample_ids: Iterable[int] | None = None
) -> dict[int, np.ndarray]:
    """Return spike arrays for selected units from an ephys-like session."""
    spikes: Mapping[int, Any] = session.spike_times
    selected = spikes.keys() if sample_ids is None else sample_ids
    return {
        int(sample_id): np.asarray(spikes[int(sample_id)], dtype=float)
        for sample_id in selected
        if int(sample_id) in spikes
    }


def get_traces(
    dataset: Dataset | str,
    session: Any,
    sample_ids: Iterable[int] | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Return ophys timestamps and a samples-by-time dF/F table."""
    selected = _dataset(dataset)
    if selected is Dataset.SYNTHETIC:
        traces = session.traces
        timestamps = session.timestamps
    elif selected is Dataset.VISUAL_BEHAVIOR_OPHYS:
        traces = session.dff_traces
        timestamps = np.asarray(session.ophys_timestamps, dtype=float)
    else:
        raise TypeError("Traces are available for ophys and synthetic sessions only")

    ids = list(traces.index if sample_ids is None else sample_ids)
    rows = []
    kept_ids = []
    for sample_id in ids:
        if sample_id not in traces.index:
            continue
        row = traces.loc[sample_id]
        if isinstance(row, pd.Series) and "dff" in row:
            values = row["dff"]
        elif isinstance(row, pd.Series) and "trace" in row:
            values = row["trace"]
        else:
            values = row
        rows.append(np.asarray(values, dtype=float))
        kept_ids.append(sample_id)
    return timestamps, pd.DataFrame(rows, index=kept_ids)


def time_bounds(dataset: Dataset | str, session: Any) -> tuple[float, float]:
    """Return the finite time range represented by a loaded session."""
    selected = _dataset(dataset)
    if selected in (Dataset.SYNTHETIC, Dataset.VISUAL_BEHAVIOR_OPHYS):
        timestamps = (
            session.timestamps
            if selected is Dataset.SYNTHETIC
            else session.ophys_timestamps
        )
        values = np.asarray(timestamps, dtype=float)
    else:
        arrays = [values for values in get_spike_times(session).values() if len(values)]
        if not arrays:
            presentations = session.stimulus_presentations
            values = presentations[["start_time", "stop_time"]].to_numpy().ravel()
        else:
            # Spike arrays are ordered. Reading their endpoints avoids a second,
            # potentially large allocation for a whole-session concatenation.
            values = np.asarray(
                [value for array in arrays for value in (array[0], array[-1])]
            )
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise ValueError("The session has no finite timestamps")
    return float(finite.min()), float(finite.max())


@dataclass(frozen=True)
class SyntheticSession:
    """Deterministic generated data with ephys, ophys, and anatomy fields."""

    samples: pd.DataFrame
    spike_times: Mapping[int, np.ndarray]
    timestamps: np.ndarray
    traces: pd.DataFrame
    stimulus_presentations: pd.DataFrame
    synthetic: bool = True

    @property
    def units(self) -> pd.DataFrame:
        return self.samples

    @property
    def cell_specimen_table(self) -> pd.DataFrame:
        return self.samples

    @property
    def ophys_timestamps(self) -> np.ndarray:
        return self.timestamps

    @property
    def dff_traces(self) -> pd.DataFrame:
        return self.traces.rename(columns={"trace": "dff"})

    def get_units(self, **_: Any) -> pd.DataFrame:
        return self.samples

    def get_channels(self) -> pd.DataFrame:
        columns = [
            "structure_acronym",
            "anterior_posterior_ccf_coordinate",
            "dorsal_ventral_ccf_coordinate",
            "left_right_ccf_coordinate",
        ]
        channels = self.samples[columns].copy()
        channels.index = self.samples["peak_channel_id"]
        return channels


def _synthetic_session() -> SyntheticSession:
    rng = np.random.default_rng(193)
    sample_ids = np.arange(1001, 1025)
    channels = np.arange(2001, 2025)
    structures = np.resize(np.array(["VISp", "VISl", "VISam", "LGd"]), 24)
    samples = pd.DataFrame(
        {
            "peak_channel_id": channels,
            "structure_acronym": structures,
            "firing_rate": rng.uniform(2.0, 14.0, 24),
            "quality": "synthetic",
            # Generated CCF-sized positions are independent of the region labels.
            # They demonstrate the viewer and do not locate neurons in an atlas.
            "anterior_posterior_ccf_coordinate": rng.uniform(6500, 9500, 24),
            "dorsal_ventral_ccf_coordinate": rng.uniform(500, 4500, 24),
            "left_right_ccf_coordinate": rng.uniform(4500, 8500, 24),
            "coordinate_source": "synthetic; not registered anatomy",
            "synthetic": True,
        },
        index=pd.Index(sample_ids, name="sample_id"),
    )
    spike_times = {}
    for sample_id, rate in zip(sample_ids, samples["firing_rate"]):
        spike_times[int(sample_id)] = np.sort(
            rng.uniform(0.0, 120.0, rng.poisson(rate * 120.0))
        )
    timestamps = np.arange(0.0, 120.0, 0.1)
    trace_rows = []
    for offset, sample_id in enumerate(sample_ids):
        trace = 0.25 * np.sin(timestamps * (0.15 + offset / 200) + offset)
        trace += rng.normal(0, 0.04, timestamps.size)
        trace_rows.append({"trace": trace, "synthetic": True})
    traces = pd.DataFrame(trace_rows, index=pd.Index(sample_ids, name="sample_id"))
    starts = np.arange(0.0, 120.0, 5.0)
    stimuli = pd.DataFrame(
        {
            "start_time": starts,
            "stop_time": starts + 2.0,
            "stimulus_name": np.resize(["synthetic_grating", "synthetic_scene"], len(starts)),
            "synthetic": True,
        }
    )
    return SyntheticSession(samples, spike_times, timestamps, traces, stimuli)
