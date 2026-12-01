"""Per-session fast-coupling analysis for the pupil-pathways experiment.

Each session is cut into 1-s bins inside the analysis blocks (active task, 5-min spontaneous,
passive replay). Every bin gets a state: low, mid or high pupil while stationary (tertiles cut
within each block), or running. Spikes inherit the state of their bin. For every region pair,
cross-correlograms are computed between each reference unit and all target units, separately for
each state and, when the reference region is thalamic, for each reference spike type (burst
position or preceding interval). See ccg.py for the corrections.

For every session in the compact VBN cache, writes to ../droplet_work/sessions/<sid>/:
  audit.json  seconds per state and block, unit and pair counts, run time
  units.csv   per unit and state: seconds, spikes and burst spikes
  ccg.npz     per region pair, keys "<ref>-<target>__<name>":
                unit_<array>        (reference units, states, lags), summed over usable targets
                type_<array>        (states, spike types, lags), summed over reference units
              where <array> is raw, jitter25, jitter5, shift or shift_jitter25; and
                unit_ref_spikes     (reference units, states)
                type_ref_spikes     (states, spike types)
                unit_target_spikes  (reference units, states), summed over usable targets
                unit_n_targets      (reference units,), ref_ids, target_ids
                n_pairs, n_sharp_forward, n_sharp_reverse, n_broad_forward, n_broad_reverse
  bins.npz    the 1-s bins (start, pupil, speed, block, valid, state) and, per region pair and
              BIN_SERIES entry, per-bin raw and expected coincidences summed over reference
              units ("<pair>__<series>_raw", "<pair>__<series>_expected"), plus the reference
              spike count per bin ("<pair>__ref_spikes")

Usage (on the droplet):
  python pathways.py [--force] [--workers N] [session ...]
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import json
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from ccg import (
    JITTER,
    N_BURST_TYPES,
    N_LAGS,
    SHARP_JITTER,
    SPIKE_TYPES,
    TargetTrains,
    connection_test,
    cross_correlograms,
    shifted_copies,
    spike_types,
    to_ms,
    window_coincidences,
)
from pupil_helpers import (
    STATIONARY_SPEED,
    bin_means,
    binned_speed,
    block_of_bin,
    block_table,
    overlaps_invalid,
    preprocess_pupil,
)

CACHE = Path("/data/vbn/compact")
OUT = Path(__file__).resolve().parents[1] / "droplet_work" / "sessions"

# Region pairs as (reference, target). Positive lags: the target fires after the reference.
REGION_PAIRS = [
    ("LGd", "VISp"),
    ("LGd", "VIS_higher"),
    ("LGd", "LP"),
    ("LP", "VISp"),
    ("LP", "VIS_higher"),
    ("SC_MRN", "LP"),
    ("VISp", "VIS_higher"),
]
REGIONS = ["LGd", "LP", "VISp", "VIS_higher", "SC_MRN"]
THALAMUS = ["LGd", "LP"]  # reference regions whose spikes are split by type
MIN_UNITS = 5
NEAR_UM = 100  # same-probe pairs closer than this can share spikes through sorting; excluded

# Time bins and states
ANALYSIS_BLOCKS = [0, 3, 5]  # active task, 5-min spontaneous, passive replay
STATES = ["low", "mid", "high", "running"]
N_STATES = len(STATES)
RUNNING_SPEED = 5  # cm/s; 2-5 cm/s is neither stationary nor running
MIN_BLOCK_BINS = 60  # stationary bins with pupil a block needs for its own pupil tertiles
N_TYPES = len(SPIKE_TYPES)

# Shift predictor: one flash cycle (250 ms image + 500 ms gray) in blocks 0 and 5
SHIFT_MS = 750

CCG_ARRAYS = ["raw", "jitter25", "jitter5", "shift", "shift_jitter25"]
COUPLING_FORWARD = (1, 10)  # ms
COUPLING_REVERSE = (-10, -1)
SHARP_WINDOW = (1, 4)
# name: (lag window, jitter window, use the shift-predictor target train)
BIN_SERIES = {
    "forward": (COUPLING_FORWARD, JITTER, False),
    "reverse": (COUPLING_REVERSE, JITTER, False),
    "forward_shift": (COUPLING_FORWARD, JITTER, True),
    "reverse_shift": (COUPLING_REVERSE, JITTER, True),
    "sharp": (SHARP_WINDOW, SHARP_JITTER, False),
}


# --- Time bins -------------------------------------------------------------------------------


def pupil_quantiles(pupil, speed, block, valid, n):
    """Within-block pupil quantile (0 to n-1) of each stationary 1-s bin; -1 for every other bin.

    Only bins in ANALYSIS_BLOCKS count. Quantiles are cut within each block, so every level
    holds the same share of each block's stimulus and task context. A block with fewer than
    60 usable stationary bins contributes nothing.
    """
    level = np.full(len(pupil), -1)
    stationary = valid & np.isin(block, ANALYSIS_BLOCKS) & (speed < STATIONARY_SPEED) & np.isfinite(pupil)
    for b in ANALYSIS_BLOCKS:
        rows = stationary & (block == b)
        if rows.sum() >= MIN_BLOCK_BINS:
            cuts = np.quantile(pupil[rows], np.arange(1, n) / n)
            level[rows] = np.searchsorted(cuts, pupil[rows], side="right")
    return level


def bin_states(pupil, speed, block, valid):
    """State of each 1-s bin: 0-2 = pupil tertile while stationary, 3 = running, -1 = unused."""
    state = pupil_quantiles(pupil, speed, block, valid, 3)
    state[valid & np.isin(block, ANALYSIS_BLOCKS) & (speed >= RUNNING_SPEED)] = 3
    return state


def session_bins(s):
    """1-s bins spanning the stimulus blocks, with pupil, speed, block, validity and state."""
    blocks = block_table(s.stim)
    edges = np.arange(np.floor(blocks.start.min()), blocks.end.max() + 1, 1.0)
    centers = edges[:-1] + 0.5
    grid, pupil_z, _, rejected, coverage = preprocess_pupil(s.eye)
    pupil = bin_means(grid, pupil_z, centers)
    speed = binned_speed(s.running, edges)
    block = block_of_bin(centers, blocks)
    valid = ~overlaps_invalid(s.invalid_times, edges[:-1], edges[1:])
    state = bin_states(pupil, speed, block, valid)
    bins = dict(start=edges[:-1], pupil=pupil, speed=speed, block=block, valid=valid, state=state)
    return bins, blocks, dict(rejected_fraction=rejected, coverage=coverage)


class Unit:
    """Spike train of one unit with the 1-ms bin, 1-s bin, state and type of every spike."""

    def __init__(self, times, bins):
        self.ms = to_ms(times)
        index = np.floor(times - bins["start"][0]).astype(np.int32)
        index[(index < 0) | (index >= len(bins["start"]))] = -1
        self.bin = index
        self.state = np.where(index >= 0, bins["state"][index], -1).astype(np.int32)
        self.type = spike_types(times).astype(np.int32)

    def labels(self, typed):
        """Cross-correlogram label per spike: state, or state * N_TYPES + type; -1 if unused."""
        label = self.state * N_TYPES + self.type if typed else self.state.copy()
        label[self.state < 0] = -1
        return label

    def counts(self, typed=False):
        """Spike counts per state, or per (state, type)."""
        n_types = N_TYPES if typed else 1
        label = self.labels(typed)
        counts = np.bincount(label[label >= 0], minlength=N_STATES * n_types)
        return counts.reshape(N_STATES, n_types) if typed else counts


# --- One region pair -------------------------------------------------------------------------


def near_pairs(units, ref_ids, target_ids):
    """True for same-probe pairs whose peak channels are closer than NEAR_UM."""
    ref, target = units.loc[ref_ids], units.loc[target_ids]
    same_probe = ref.probe_id.to_numpy()[:, None] == target.probe_id.to_numpy()[None, :]
    distance = abs(
        ref.probe_vertical_position.to_numpy()[:, None] - target.probe_vertical_position.to_numpy()[None, :]
    )
    return same_probe & (distance < NEAR_UM)


def analyze_region_pair(units, trains, ref_region, target_region, n_bins):
    """Cross-correlograms by state and spike type, pair screens and per-bin series for one pair.

    Returns (arrays, series, counts): arrays and series are dicts of numpy arrays named as in
    ccg.npz and bins.npz; counts holds pair counts for the audit.
    """
    ref_ids = units.index[units.group == ref_region].to_numpy()
    target_ids = units.index[units.group == target_region].to_numpy()
    typed = ref_region in THALAMUS
    n_types = N_TYPES if typed else 1
    near = near_pairs(units, ref_ids, target_ids)
    real = TargetTrains([trains[v].ms for v in target_ids])
    shifted = TargetTrains([shifted_copies(trains[v].ms, SHIFT_MS) for v in target_ids])
    target_counts = np.stack([trains[v].counts() for v in target_ids])  # (targets, states)

    arrays = {f"unit_{name}": np.zeros((len(ref_ids), N_STATES, N_LAGS), np.float32) for name in CCG_ARRAYS}
    arrays.update({f"type_{name}": np.zeros((N_STATES, n_types, N_LAGS)) for name in CCG_ARRAYS})
    arrays["unit_ref_spikes"] = np.stack([trains[u].counts() for u in ref_ids])
    if typed:
        arrays["type_ref_spikes"] = sum(trains[u].counts(typed=True) for u in ref_ids)
    else:
        arrays["type_ref_spikes"] = arrays["unit_ref_spikes"].sum(0)[:, None]
    arrays["unit_target_spikes"] = (~near).astype(float) @ target_counts
    arrays["unit_n_targets"] = (~near).sum(1)
    arrays["ref_ids"], arrays["target_ids"] = ref_ids, target_ids
    screens = dict(n_sharp_forward=0, n_sharp_reverse=0, n_broad_forward=0, n_broad_reverse=0)
    series = {f"{name}_{part}": np.zeros(n_bins) for name in BIN_SERIES for part in ("raw", "expected")}
    series["ref_spikes"] = np.zeros(n_bins)

    for a, u in enumerate(ref_ids):
        ref = trains[u]
        usable = ~near[a]
        label = ref.labels(typed)
        n_labels = N_STATES * n_types
        raw, expected = cross_correlograms(ref.ms, label, n_labels, real, jitters=(JITTER, SHARP_JITTER))
        shift_raw, shift_expected = cross_correlograms(ref.ms, label, n_labels, shifted, jitters=(JITTER,))
        # Each shifted train holds two copies of the target (750 ms earlier and later).
        ccgs = dict(
            raw=raw,
            jitter25=expected[JITTER],
            jitter5=expected[SHARP_JITTER],
            shift=shift_raw / 2,
            shift_jitter25=shift_expected[JITTER] / 2,
        )
        for name, ccg in ccgs.items():
            by_type = ccg[usable].reshape(-1, N_STATES, n_types, N_LAGS).sum(0)
            arrays[f"unit_{name}"][a] = by_type.sum(1)
            arrays[f"type_{name}"] += by_type

        # Pair screens on each pair's total over states and types
        total = {name: ccg.sum(1) for name, ccg in ccgs.items()}
        for direction, sign in [("forward", 1), ("reverse", -1)]:
            sharp = connection_test(total["raw"], total["jitter5"], sign) & usable
            broad = connection_test(total["raw"], total["jitter25"], sign) & usable
            screens[f"n_sharp_{direction}"] += int(sharp.sum())
            screens[f"n_broad_{direction}"] += int(broad.sum())

        # Per-bin window sums over every spike in the session bins, whatever its state
        real_train = real.bins if usable.all() else real.bins[usable[real.units]]
        shifted_train = shifted.bins if usable.all() else shifted.bins[usable[shifted.units]]
        for name, ((first, last), jitter, use_shift) in BIN_SERIES.items():
            target = shifted_train if use_shift else real_train
            _, hits, jitter_expected = window_coincidences(
                ref.ms, ref.bin, n_bins, target, first, last, jitter
            )
            scale = 0.5 if use_shift else 1.0
            series[f"{name}_raw"] += scale * hits
            series[f"{name}_expected"] += scale * jitter_expected
        series["ref_spikes"] += np.bincount(ref.bin[ref.bin >= 0], minlength=n_bins)

    arrays.update({name: np.array(value) for name, value in screens.items()})
    arrays["n_pairs"] = np.array(int((~near).sum()))
    counts = dict(
        n_ref_units=len(ref_ids),
        n_target_units=len(target_ids),
        n_pairs=int((~near).sum()),
        n_near_excluded=int(near.sum()),
        **screens,
    )
    return arrays, series, counts


# --- One session -----------------------------------------------------------------------------


def analyze_session(sid):
    from vbn_cache import load_session

    started = time.time()
    out = OUT / str(sid)
    out.mkdir(parents=True, exist_ok=True)
    s = load_session(sid)
    bins, blocks, pupil_audit = session_bins(s)
    n_bins = len(bins["start"])
    units = s.units[s.units.group.isin(REGIONS)].sort_index()
    trains = {u: Unit(s.spikes(u), bins) for u in units.index}

    seconds = np.array([(bins["state"] == k).sum() for k in range(N_STATES)])
    unit_rows = []
    for u, unit in trains.items():
        for k, state in enumerate(STATES):
            in_state = unit.state == k
            unit_rows.append(
                dict(
                    session=sid,
                    unit=int(u),
                    region=units.group[u],
                    state=state,
                    seconds=int(seconds[k]),
                    spikes=int(in_state.sum()),
                    burst_spikes=int((in_state & (unit.type < N_BURST_TYPES)).sum()),
                )
            )
    pd.DataFrame(unit_rows).to_csv(out / "units.csv", index=False)

    n_units = units.group.value_counts()
    ccg_arrays, bin_arrays, pair_counts = {}, dict(bins), {}
    for ref_region, target_region in REGION_PAIRS:
        if n_units.get(ref_region, 0) < MIN_UNITS or n_units.get(target_region, 0) < MIN_UNITS:
            continue
        name = f"{ref_region}-{target_region}"
        arrays, series, counts = analyze_region_pair(units, trains, ref_region, target_region, n_bins)
        ccg_arrays.update({f"{name}__{key}": value for key, value in arrays.items()})
        bin_arrays.update({f"{name}__{key}": value for key, value in series.items()})
        pair_counts[name] = counts
        print(sid, name, f"{time.time() - started:.0f} s", flush=True)
    np.savez_compressed(out / "ccg.npz", **ccg_arrays)
    np.savez_compressed(out / "bins.npz", **bin_arrays)

    state_by_block = pd.crosstab(bins["block"], bins["state"]).rename(
        columns={-1: "unused", **dict(enumerate(STATES))}
    )
    audit = dict(
        session=sid,
        n_bins=n_bins,
        seconds_per_state=dict(zip(STATES, seconds.tolist())),
        seconds_by_block_and_state={str(b): row.to_dict() for b, row in state_by_block.iterrows()},
        blocks={str(b): dict(name=row["name"], start=row.start, end=row.end) for b, row in blocks.iterrows()},
        pupil=pupil_audit,
        n_units=n_units.reindex(REGIONS).fillna(0).astype(int).to_dict(),
        region_pairs=pair_counts,
        seconds_elapsed=round(time.time() - started, 1),
    )
    (out / "audit.json").write_text(json.dumps(audit, indent=2, default=int))
    return sid, audit["seconds_elapsed"]


def run(sid):
    try:
        return analyze_session(sid)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return sid, None


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("sessions", nargs="*", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    sessions = args.sessions or sorted(int(p.name) for p in CACHE.iterdir() if (p / "meta.json").exists())
    if not args.force:
        sessions = [sid for sid in sessions if not (OUT / str(sid) / "audit.json").exists()]
    with Pool(args.workers, maxtasksperchild=1) as pool:
        for sid, elapsed in pool.imap_unordered(run, sessions):
            print(sid, "failed" if elapsed is None else f"done in {elapsed:.0f} s", flush=True)


if __name__ == "__main__":
    main()
