"""Group-level statistics for the pupil-pathways experiment.

Reads the per-session outputs of pathways.py from ../droplet_work/sessions/ and writes the
tables behind every figure to ../results/, plus summary.json.

Coupling measures, per session, region pair and state (relative to the 25-ms jitter expectation
J_25 in the same lag window, so they do not grow just because firing rates do):
  fast      (R - J_25) / J_25 over lags +1..+10 ms: timing finer than 25 ms
  forward   the same after subtracting the jitter-corrected shift predictor: coordination that
            the flash cycle does not explain. The main measure.
  reverse   forward's counterpart over lags -10..-1 ms (the target leads)
  direction forward - reverse
  sharp     (R - J_5) / J_5 over lags +1..+4 ms: timing finer than 5 ms
  forward_per_spike, reverse_per_spike
            the forward and reverse excess in absolute terms: extra target spikes per 1000
            reference spikes per target neuron. A check that changes in the relative measures
            are not just changes in J_25 that come with changed firing rates.

Two pupil comparisons:
  stationary  high vs low pupil tertile while the mouse is still (the states of pathways.py)
  running     high vs low pupil tertile while the mouse runs, computed here from the per-bin
              series, because most mice ran for most of the session

A comparison uses a session only if each of its tertiles holds at least 5 minutes. Sessions are
the unit of replication. Means across sessions get 95% bootstrap intervals that resample mice
(two sessions share a mouse). Each high-vs-low contrast also gets a p-value from 999 circular
shifts of the session's pupil trace within each block, which keeps the slow structure of pupil
and spiking but breaks their alignment, and a Benjamini-Hochberg q-value across the 7 pathways
and 2 directions. The three sessions with thalamic histology flags are left out of the main
results and added back as a check.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ccg import LAGS, MAX_LAG, SPIKE_TYPES, window_sum
from pathways import (
    ANALYSIS_BLOCKS,
    COUPLING_FORWARD,
    COUPLING_REVERSE,
    REGION_PAIRS,
    RUNNING_SPEED,
    SHARP_WINDOW,
    STATES,
    bin_states,
    pupil_quantiles,
)
from pupil_helpers import MIN_SHIFT_BINS

EXPERIMENT = Path(__file__).resolve().parents[1]
DATA = EXPERIMENT / "droplet_work" / "sessions"
OUT = EXPERIMENT / "results"
SESSIONS_CSV = EXPERIMENT.parent / "_droplet_setup" / "sessions_selected.csv"

PAIR_NAMES = [f"{a}-{b}" for a, b in REGION_PAIRS]
MEASURES = ["fast", "forward", "reverse", "direction", "sharp"]
PER_SPIKE = ["forward_per_spike", "reverse_per_spike"]
TERTILES = ["low", "mid", "high"]
MIN_TERTILE_SECONDS = 300
N_BOOT = 10_000
N_SHIFTS = 999
N_QUINTILES = 5
SHAPE_LAGS = 20  # ms either side, for the cross-correlogram figures
N_BURST_CLASSES = 3  # the burst positions in SPIKE_TYPES, merged for the matched comparison

# Session sets: (name, keep sessions with histology flags, require 5 min per tertile)
SESSION_SETS = [("main", False, True), ("with_flagged", True, True), ("no_time_minimum", False, False)]


# --- Helpers ---------------------------------------------------------------------------------


def mouse_bootstrap(values, mice, seed=0):
    """Mean over sessions and a 95% interval from resampling mice with replacement."""
    values, mice = np.asarray(values, float), np.asarray(mice)
    keep = np.isfinite(values)
    values, mice = values[keep], mice[keep]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    unique, mouse_index = np.unique(mice, return_inverse=True)
    totals = np.bincount(mouse_index, weights=values)  # per mouse: sum of session values
    counts = np.bincount(mouse_index)  # and number of sessions
    draws = np.random.default_rng(seed).integers(0, len(unique), (N_BOOT, len(unique)))
    means = totals[draws].sum(1) / counts[draws].sum(1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bh_qvalues(p):
    """Benjamini-Hochberg adjusted p-values."""
    order = np.argsort(p)
    scaled = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.empty(len(p))
    q[order] = np.minimum.accumulate(scaled[::-1])[::-1]
    return np.minimum(q, 1)


def coupling(arrays):
    """Relative coupling measures from summed cross-correlograms (lags on the last axis)."""
    raw, j25, j5 = arrays["raw"], arrays["jitter25"], arrays["jitter5"]
    noise = (raw - j25) - (arrays["shift"] - arrays["shift_jitter25"])
    forward = window_sum(noise, COUPLING_FORWARD) / window_sum(j25, COUPLING_FORWARD)
    reverse = window_sum(noise, COUPLING_REVERSE) / window_sum(j25, COUPLING_REVERSE)
    return dict(
        fast=window_sum(raw - j25, COUPLING_FORWARD) / window_sum(j25, COUPLING_FORWARD),
        forward=forward,
        reverse=reverse,
        direction=forward - reverse,
        sharp=window_sum(raw - j5, SHARP_WINDOW) / window_sum(j5, SHARP_WINDOW),
    )


def series_coupling(series, in_state):
    """The same measures from per-bin series, summed over the bins where in_state is True."""
    total = {key: value[in_state].sum() for key, value in series.items()}

    def relative(name):
        return (total[f"{name}_raw"] - total[f"{name}_expected"]) / total[f"{name}_expected"]

    def noise(name):
        excess = total[f"{name}_raw"] - total[f"{name}_expected"]
        shift_excess = total[f"{name}_shift_raw"] - total[f"{name}_shift_expected"]
        return (excess - shift_excess) / total[f"{name}_expected"]

    forward, reverse = noise("forward"), noise("reverse")
    return dict(
        fast=relative("forward"),
        forward=forward,
        reverse=reverse,
        direction=forward - reverse,
        sharp=relative("sharp"),
    )


def running_tertiles(pupil, speed, block, valid):
    """Within-block pupil tertile (0-2) of each running 1-s bin; -1 for every other bin."""
    # pupil_quantiles picks the bins whose speed is below STATIONARY_SPEED, so hand it a speed
    # trace that is 0 in running bins and infinite everywhere else.
    as_if_stationary = np.where(speed >= RUNNING_SPEED, 0.0, np.inf)
    return pupil_quantiles(pupil, as_if_stationary, block, valid, 3)


def roll_within_blocks(values, block, rng):
    """Circularly shift values within each analysis block by at least MIN_SHIFT_BINS bins."""
    shifted = values.copy()
    for b in ANALYSIS_BLOCKS:
        rows = np.flatnonzero(block == b)
        if len(rows) > 2 * MIN_SHIFT_BINS:
            offset = rng.integers(MIN_SHIFT_BINS, len(rows) - MIN_SHIFT_BINS + 1)
            shifted[rows] = np.roll(values[rows], offset)
    return shifted


def pair_arrays(ccg, name, prefix):
    """The five cross-correlogram arrays of one region pair; prefix is 'unit' or 'type'."""
    keys = ["raw", "jitter25", "jitter5", "shift", "shift_jitter25"]
    return {key: ccg[f"{name}__{prefix}_{key}"].astype(float) for key in keys}


def load_sessions():
    """Session table (mouse, histology flag) for every session with pathways.py output."""
    table = pd.read_csv(SESSIONS_CSV)
    table = table[[(DATA / str(sid) / "audit.json").exists() for sid in table.ecephys_session_id]]
    table = table.rename(columns={"ecephys_session_id": "session", "mouse_id": "mouse"}).set_index("session")
    table["histology_flag"] = table.thalamus_histology_flag.astype(bool)
    return table


def select(table, session_set, time_column):
    """Rows of one session set; time_column names the per-session 'enough time' flag."""
    _, keep_flagged, need_time = next(s for s in SESSION_SETS if s[0] == session_set)
    keep = np.ones(len(table), bool)
    if not keep_flagged:
        keep &= ~table.histology_flag.to_numpy()
    if need_time:
        keep &= table[time_column].to_numpy()
    return table[keep]


# --- Per-session tables ----------------------------------------------------------------------


def session_tables(sessions):
    """Per-session coupling tables, shift nulls, unit-level checks and cross-correlogram shapes."""
    out = {name: [] for name in ["state", "running", "quintile", "null", "unit", "shape", "screen", "time"]}
    rng = np.random.default_rng(1119)
    for sid, info in sessions.iterrows():
        ccg = np.load(DATA / str(sid) / "ccg.npz")
        bins = np.load(DATA / str(sid) / "bins.npz")
        pupil, speed, block, valid = bins["pupil"], bins["speed"], bins["block"], bins["valid"]
        running = running_tertiles(pupil, speed, block, valid)
        quintile = pupil_quantiles(pupil, speed, block, valid, N_QUINTILES)
        seconds = dict(
            stationary=min((bins["state"] == k).sum() for k in range(3)),
            running=min((running == k).sum() for k in range(3)),
        )
        common = dict(
            session=sid,
            mouse=info.mouse,
            histology_flag=info.histology_flag,
            stationary_ok=seconds["stationary"] >= MIN_TERTILE_SECONDS,
            running_ok=seconds["running"] >= MIN_TERTILE_SECONDS,
        )
        out["time"].append(
            dict(
                **common,
                stationary_seconds_per_tertile=int(seconds["stationary"]),
                running_seconds=int((bins["state"] == 3).sum()),
                running_seconds_per_tertile=int(seconds["running"]),
            )
        )

        # Shifted pupil labels, shared by every region pair of this session
        null_labels = []
        for _ in range(N_SHIFTS):
            shifted = roll_within_blocks(pupil, block, rng)
            null_labels.append(
                (bin_states(shifted, speed, block, valid), running_tertiles(shifted, speed, block, valid))
            )

        for name in [n for n in PAIR_NAMES if f"{n}__n_pairs" in ccg.files]:
            units = pair_arrays(ccg, name, "unit")  # (refs, states, lags)
            summed = {key: value.sum(0) for key, value in units.items()}
            measures = coupling(summed)
            spike_pairs = (ccg[f"{name}__unit_ref_spikes"] * ccg[f"{name}__unit_n_targets"][:, None]).sum(0)
            noise = (summed["raw"] - summed["jitter25"]) - (summed["shift"] - summed["shift_jitter25"])
            measures["forward_per_spike"] = 1000 * window_sum(noise, COUPLING_FORWARD) / spike_pairs
            measures["reverse_per_spike"] = 1000 * window_sum(noise, COUPLING_REVERSE) / spike_pairs
            ref_spikes = ccg[f"{name}__unit_ref_spikes"].sum(0)
            for k, state in enumerate(STATES):
                out["state"].append(
                    dict(
                        **common,
                        region_pair=name,
                        state=state,
                        n_ref_units=len(ccg[f"{name}__ref_ids"]),
                        n_target_units=len(ccg[f"{name}__target_ids"]),
                        n_pairs=int(ccg[f"{name}__n_pairs"]),
                        ref_spikes=int(ref_spikes[k]),
                        **{m: float(measures[m][k]) for m in MEASURES + PER_SPIKE},
                    )
                )

            # Measures from the per-bin series: running tertiles, quintiles and the shift nulls
            series = {key.split("__", 1)[1]: bins[key] for key in bins.files if key.startswith(f"{name}__")}
            for k, tertile in enumerate(TERTILES):
                out["running"].append(
                    dict(**common, region_pair=name, tertile=tertile, **series_coupling(series, running == k))
                )
            for q in range(N_QUINTILES):
                out["quintile"].append(
                    dict(**common, region_pair=name, quintile=q + 1, **series_coupling(series, quintile == q))
                )
            for comparison, labels in [("stationary", bins["state"]), ("running", running)]:
                high, low = series_coupling(series, labels == 2), series_coupling(series, labels == 0)
                out["null"].append(
                    dict(
                        session=sid,
                        region_pair=name,
                        comparison=comparison,
                        shift=-1,
                        **{m: high[m] - low[m] for m in MEASURES},
                    )
                )
            for i, (stationary, moving) in enumerate(null_labels):
                for comparison, labels in [("stationary", stationary), ("running", moving)]:
                    high, low = series_coupling(series, labels == 2), series_coupling(series, labels == 0)
                    out["null"].append(
                        dict(
                            session=sid,
                            region_pair=name,
                            comparison=comparison,
                            shift=i,
                            **{m: high[m] - low[m] for m in MEASURES},
                        )
                    )

            # Unit-level checks: each reference unit's coupling, and the population without the
            # reference unit that contributes most forward excess.
            per_unit = coupling(units)  # each (refs, states)
            unit_noise = (units["raw"] - units["jitter25"]) - (units["shift"] - units["shift_jitter25"])
            unit_excess = window_sum(unit_noise, COUPLING_FORWARD).sum(1)
            top = int(np.argmax(unit_excess))
            without_top = coupling(
                {key: np.delete(value, top, axis=0).sum(0) for key, value in units.items()}
            )
            for k, state in enumerate(STATES):
                out["unit"].append(
                    dict(
                        **common,
                        region_pair=name,
                        state=state,
                        median_unit_forward=float(np.nanmedian(per_unit["forward"][:, k])),
                        forward_without_top_unit=float(without_top["forward"][k]),
                        top_unit_share=float(unit_excess[top] / unit_excess.sum()),
                    )
                )

            # Cross-correlogram shapes relative to the jitter expectation at each lag; the last
            # row pools all four states.
            middle = slice(MAX_LAG - SHAPE_LAGS, MAX_LAG + SHAPE_LAGS + 1)
            stacked = {key: np.vstack([value, value.sum(0)]) for key, value in summed.items()}
            relative = {
                "fast": (stacked["raw"] - stacked["jitter25"]) / stacked["jitter25"],
                "noise": (
                    (stacked["raw"] - stacked["jitter25"]) - (stacked["shift"] - stacked["shift_jitter25"])
                )
                / stacked["jitter25"],
                "sharp": (stacked["raw"] - stacked["jitter5"]) / stacked["jitter5"],
            }
            for kind, values in relative.items():
                for k, state in enumerate(STATES + ["all"]):
                    for lag, value in zip(LAGS[middle], values[k, middle]):
                        out["shape"].append(
                            dict(
                                **common,
                                region_pair=name,
                                kind=kind,
                                state=state,
                                lag_ms=int(lag),
                                value=float(value),
                            )
                        )

            screens = ["n_sharp_forward", "n_sharp_reverse", "n_broad_forward", "n_broad_reverse"]
            out["screen"].append(
                dict(
                    **common,
                    region_pair=name,
                    n_pairs=int(ccg[f"{name}__n_pairs"]),
                    **{key: int(ccg[f"{name}__{key}"]) for key in screens},
                )
            )
        print(sid, "summarized", flush=True)
    return {name: pd.DataFrame(rows) for name, rows in out.items()}


def type_tables(sessions, time_table):
    """Coupling by reference spike type (thalamic references), and the type-matched pupil effect."""
    rows, match_rows = [], []
    for sid, info in sessions.iterrows():
        ccg = np.load(DATA / str(sid) / "ccg.npz")
        time = time_table.set_index("session").loc[sid]
        common = dict(
            session=sid,
            mouse=info.mouse,
            histology_flag=info.histology_flag,
            stationary_ok=bool(time.stationary_ok),
        )
        for name in PAIR_NAMES:
            if f"{name}__n_pairs" not in ccg.files or ccg[f"{name}__type_raw"].shape[1] == 1:
                continue
            types = pair_arrays(ccg, name, "type")  # (states, types, lags)
            spikes = ccg[f"{name}__type_ref_spikes"]  # (states, types)
            pooled = coupling({key: value.sum(0) for key, value in types.items()})  # over states
            by_state = coupling(types)  # (states, types)
            for t, spike_type in enumerate(SPIKE_TYPES):
                rows.append(
                    dict(
                        **common,
                        region_pair=name,
                        spike_type=spike_type,
                        state="all",
                        ref_spikes=int(spikes[:, t].sum()),
                        **{m: float(pooled[m][t]) for m in MEASURES},
                    )
                )
                for k, state in enumerate(STATES):
                    rows.append(
                        dict(
                            **common,
                            region_pair=name,
                            spike_type=spike_type,
                            state=state,
                            ref_spikes=int(spikes[k, t]),
                            **{m: float(by_state[m][k, t]) for m in MEASURES},
                        )
                    )

            # Does the stationary pupil effect survive holding the mix of spike types fixed?
            merged = {
                key: np.concatenate(
                    [value[:, :N_BURST_CLASSES].sum(1, keepdims=True), value[:, N_BURST_CLASSES:]], axis=1
                )
                for key, value in types.items()
            }
            noise = (merged["raw"] - merged["jitter25"]) - (merged["shift"] - merged["shift_jitter25"])
            excess = window_sum(noise, COUPLING_FORWARD)  # (states, classes)
            expected = window_sum(merged["jitter25"], COUPLING_FORWARD)
            low, high = STATES.index("low"), STATES.index("high")
            weights = (expected[low] + expected[high]) / (expected[low] + expected[high]).sum()
            per_class = excess / expected
            shares = expected / expected.sum(1, keepdims=True)
            match_rows.append(
                dict(
                    **common,
                    region_pair=name,
                    raw_effect=float(
                        excess[high].sum() / expected[high].sum() - excess[low].sum() / expected[low].sum()
                    ),
                    matched_effect=float(np.nansum(weights * (per_class[high] - per_class[low]))),
                    burst_share_low=float(shares[low, 0]),
                    burst_share_high=float(shares[high, 0]),
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(match_rows)


def rate_table(sessions, time_table):
    """Firing rate and burst fraction per session, region and state (means over units)."""
    units = pd.concat(pd.read_csv(DATA / str(sid) / "units.csv") for sid in sessions.index)
    units["rate_hz"] = units.spikes / units.seconds.replace(0, np.nan)
    units["burst_fraction"] = units.burst_spikes / units.spikes.replace(0, np.nan)
    per_session = (
        units.groupby(["session", "region", "state"])[["rate_hz", "burst_fraction"]].mean().reset_index()
    )
    flags = time_table[["session", "mouse", "histology_flag", "stationary_ok"]]
    return per_session.merge(flags, on="session")


# --- Group summaries -------------------------------------------------------------------------


def summarize_groups(table, value_columns, group_columns, session_set="main", time_column=None):
    """Mouse-bootstrap mean and interval of each value column, per group, in one session set."""
    data = select(table, session_set, time_column) if time_column else table[~table.histology_flag]
    rows = []
    by = group_columns[0] if len(group_columns) == 1 else group_columns
    for keys, group in data.groupby(by):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for column in value_columns:
            mean, lo, hi = mouse_bootstrap(group[column], group.mouse)
            rows.append(
                dict(
                    zip(group_columns, keys),
                    measure=column,
                    mean=mean,
                    lo=lo,
                    hi=hi,
                    n_sessions=int(group[column].notna().sum()),
                    n_mice=int(group.loc[group[column].notna(), "mouse"].nunique()),
                    sessions=session_set if time_column else "unflagged",
                )
            )
    return pd.DataFrame(rows)


def contrasts(by_state, by_running_tertile, nulls, session_set):
    """Pupil and running contrasts per pathway and measure, with intervals, null p and BH q.

    stationary  high minus low pupil tertile while still
    running     high minus low pupil tertile while running
    locomotion  running minus the low-pupil stationary state (no null: running is not shifted)
    """
    stationary = select(by_state, session_set, "stationary_ok")
    moving = select(by_running_tertile, session_set, "running_ok")
    specs = [
        ("stationary", stationary, "state", "high", "low", MEASURES + PER_SPIKE),
        ("running", moving, "tertile", "high", "low", MEASURES),
        ("locomotion", stationary, "state", "running", "low", MEASURES + PER_SPIKE),
    ]
    rows = []
    for comparison, data, column, a, b, measures in specs:
        for name, group in data.groupby("region_pair"):
            wide = group.pivot_table(index=["session", "mouse"], columns=column, values=measures)
            null = nulls[
                (nulls.region_pair == name)
                & (nulls.comparison == comparison)
                & nulls.session.isin(group.session)
            ]
            for m in measures:
                diff = (wide[m][a] - wide[m][b]).rename("value").reset_index()
                mean, lo, hi = mouse_bootstrap(diff.value, diff.mouse)
                p = np.nan
                if m in null.columns and len(null):
                    observed = null[null["shift"] == -1][m].mean()
                    surrogate = null[null["shift"] >= 0].groupby("shift")[m].mean().to_numpy()
                    p = float((1 + (abs(surrogate) >= abs(observed)).sum()) / (1 + len(surrogate)))
                rows.append(
                    dict(
                        comparison=comparison,
                        region_pair=name,
                        measure=m,
                        mean=mean,
                        lo=lo,
                        hi=hi,
                        p_shift=p,
                        n_sessions=len(diff),
                        n_mice=diff.mouse.nunique(),
                        sessions=session_set,
                    )
                )
    table = pd.DataFrame(rows)
    for comparison in ["stationary", "running"]:
        family = (table.comparison == comparison) & table.measure.isin(["forward", "reverse"])
        table.loc[family, "q_shift"] = bh_qvalues(table.loc[family, "p_shift"].to_numpy())
    return table


def main():
    sessions = load_sessions()
    per_session = session_tables(sessions)
    time_table = per_session["time"]
    types, matched = type_tables(sessions, time_table)
    rates = rate_table(sessions, time_table)

    per_session["state"].to_csv(OUT / "coupling_by_state.csv", index=False)
    per_session["running"].to_csv(OUT / "coupling_by_running_tertile.csv", index=False)
    per_session["quintile"].to_csv(OUT / "coupling_by_quintile.csv", index=False)
    per_session["unit"].to_csv(OUT / "unit_level_checks.csv", index=False)
    per_session["screen"].to_csv(OUT / "pair_screens.csv", index=False)
    time_table.to_csv(OUT / "session_time.csv", index=False)
    types.to_csv(OUT / "coupling_by_spike_type.csv", index=False)
    matched.to_csv(OUT / "type_matched_effect.csv", index=False)
    rates.to_csv(OUT / "rates_by_state.csv", index=False)

    measures = MEASURES + PER_SPIKE
    pd.concat(
        [
            summarize_groups(per_session["state"], measures, ["region_pair", "state"], s, "stationary_ok")
            for s, *_ in SESSION_SETS
        ]
    ).to_csv(OUT / "coupling_summary.csv", index=False)
    pd.concat(
        [
            summarize_groups(per_session["running"], MEASURES, ["region_pair", "tertile"], s, "running_ok")
            for s, *_ in SESSION_SETS
        ]
    ).to_csv(OUT / "running_tertile_summary.csv", index=False)
    pd.concat(
        [
            contrasts(per_session["state"], per_session["running"], per_session["null"], s)
            for s, *_ in SESSION_SETS
        ]
    ).to_csv(OUT / "pupil_contrasts.csv", index=False)
    summarize_groups(
        per_session["quintile"], MEASURES, ["region_pair", "quintile"], "main", "stationary_ok"
    ).to_csv(OUT / "quintile_summary.csv", index=False)
    # Shapes pooled over states, spike types and rates use every unflagged session; shapes per
    # state also come for the main stationary set.
    shape_groups = ["region_pair", "kind", "state", "lag_ms"]
    pd.concat(
        [
            summarize_groups(per_session["shape"], ["value"], shape_groups),
            summarize_groups(per_session["shape"], ["value"], shape_groups, "main", "stationary_ok"),
        ]
    ).to_csv(OUT / "ccg_shapes.csv", index=False)
    summarize_groups(types, MEASURES, ["region_pair", "spike_type", "state"]).to_csv(
        OUT / "spike_type_summary.csv", index=False
    )
    summarize_groups(
        matched,
        ["raw_effect", "matched_effect", "burst_share_low", "burst_share_high"],
        ["region_pair"],
        "main",
        "stationary_ok",
    ).to_csv(OUT / "type_matched_summary.csv", index=False)
    summarize_groups(rates, ["rate_hz", "burst_fraction"], ["region", "state"]).to_csv(
        OUT / "rates_summary.csv", index=False
    )

    unit = per_session["unit"].pivot_table(
        index=["session", "mouse", "histology_flag", "stationary_ok", "region_pair"],
        columns="state",
        values=["median_unit_forward", "forward_without_top_unit"],
    )
    unit_diff = pd.DataFrame(
        {
            column: unit[column]["high"] - unit[column]["low"]
            for column in ["median_unit_forward", "forward_without_top_unit"]
        }
    ).reset_index()
    summarize_groups(
        unit_diff,
        ["median_unit_forward", "forward_without_top_unit"],
        ["region_pair"],
        "main",
        "stationary_ok",
    ).to_csv(OUT / "unit_level_summary.csv", index=False)

    unflagged = time_table[~time_table.histology_flag]
    screens = per_session["screen"]
    summary = dict(
        n_sessions=len(sessions),
        n_mice=int(sessions.mouse.nunique()),
        n_unflagged_sessions=len(unflagged),
        n_unflagged_mice=int(unflagged.mouse.nunique()),
        n_main_stationary_sessions=int(unflagged.stationary_ok.sum()),
        n_main_stationary_mice=int(unflagged[unflagged.stationary_ok].mouse.nunique()),
        n_main_running_sessions=int(unflagged.running_ok.sum()),
        n_main_running_mice=int(unflagged[unflagged.running_ok].mouse.nunique()),
        pair_screens=screens[~screens.histology_flag]
        .groupby("region_pair")[
            ["n_pairs", "n_sharp_forward", "n_sharp_reverse", "n_broad_forward", "n_broad_reverse"]
        ]
        .sum()
        .to_dict(orient="index"),
        n_units=pd.DataFrame(
            [json.loads((DATA / str(sid) / "audit.json").read_text())["n_units"] for sid in unflagged.session]
        )
        .sum()
        .to_dict(),
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=int))


if __name__ == "__main__":
    main()
