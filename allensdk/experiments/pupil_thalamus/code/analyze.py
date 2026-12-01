"""Per-session analysis for the pupil-thalamus experiment.

For every session in the compact VBN cache, writes to ../results/:

  coupling_<sid>.csv  per unit: Pearson r between 1-s spike counts and pupil size or pupil
                      derivative, with circular-shift p-values and BH q-values
  lags_<sid>.csv      per region: population rate vs pupil correlation at lags of -10..10 s
  bursts_<sid>.csv    per LGd/LP unit: burst-spike fraction by pupil size tertile and phase
  flashes_<sid>.csv   per region: flash-evoked rate by pre-flash pupil tertile, the pupil
                      slope of the evoked rate, and cross-validated gain-model errors
  audit_<sid>.json    pupil coverage, unit count and block table
  example.csv         binned traces from one session, for figure 2

Usage (on the droplet):
  python analyze.py               analyze every session without an audit file yet
  python analyze.py --force       re-analyze every session
  python analyze.py --flash-only  recompute only flashes_<sid>.csv
"""

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import argparse
import gc
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import find_objects, label
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, "/root/allen")
from vbn_cache import load_session  # noqa: E402

CACHE = Path("/data/vbn/compact")
OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)

GROUPS = ["LGd", "LP", "MG", "post_thal", "other_thal", "VISp", "VIS_higher", "SC_MRN", "hippocampus"]
FLASH_GROUPS = ["LGd", "LP", "VISp", "VIS_higher"]
BURST_GROUPS = ["LGd", "LP"]
EXAMPLE_SESSION = 1043752325

# Pupil preprocessing
EYE_RATE = 30  # Hz, resampling grid
OUTLIER_ROBUST_SD = 6
MAX_GAP_S = 0.5  # longer tracking gaps are left as NaN
LOWPASS_HZ = 1
MIN_RUN_SAMPLES = 90  # usable runs of 3 s or less are discarded
MIN_SAMPLES_PER_BIN = 21  # 70% of the 30 samples in a 1-s bin

# Coupling and lags, on 1-s bins
COUPLING_BLOCKS = [0, 3, 5]  # active task, 5-min spontaneous, passive replay
MIN_BINS = 60
STATIONARY_SPEED = 2  # cm/s
N_SHIFTS = 199
MIN_SHIFT_BINS = 30  # each circular shift moves the pupil trace by at least 30 s
LAGS = range(-10, 11)  # s; positive lag = firing leads pupil

# Bursts (Lu, Guido & Sherman 1992)
BURST_SILENCE_S = 0.1
BURST_ISI_S = 0.004
PHASE_THRESHOLD = 0.05  # pupil z/s separating dilation, stable and constriction

# Flash responses, in seconds from the display-corrected start_time
PUPIL_LOOKBACK_S = 0.125  # pupil and speed are read this long before each flash
RESPONSE_START, RESPONSE_END = 0.03, 0.25
WINDOW_S = 0.22  # length of the response window and of the [-0.22, 0) baseline window
MIN_FLASHES = 100
FOLD_LENGTH = 100  # consecutive flashes per cross-validation block
N_FOLDS = 5

COUPLING_COLUMNS = ["session", "unit", "group", "context", "mode", "signal", "n_bins", "r", "p", "q"]
LAG_COLUMNS = ["session", "group", "context", "lag_s", "r", "peak", "n_units"]
BURST_COLUMNS = [
    "session",
    "unit",
    "group",
    "context",
    "factor",
    "level",
    "n_bins",
    "burst_spikes",
    "total_spikes",
    "fraction",
]
FLASH_COLUMNS = [
    "session",
    "group",
    "quantile",
    "n_flashes",
    "pupil",
    "speed",
    "response_hz",
    "baseline_hz",
    "pupil_slope",
    "interaction_offset",
    "interaction_gain",
    "mse_additive",
    "mse_multiplicative",
    "mse_interaction",
]

# One generator for the whole run, so p-values reproduce only when sessions run in the same order.
rng = np.random.default_rng(813)


def pearson_columns(x, y):
    """Pearson r between matching columns of x and y (columns broadcast)."""
    x = x - x.mean(0)
    y = y - y.mean(0)
    return (x * y).sum(0) / np.sqrt((x * x).sum(0) * (y * y).sum(0) + 1e-30)


def fit(X, y):
    """Least-squares coefficients of y on X."""
    return np.linalg.lstsq(X, y, rcond=None)[0]


def residualize(x, z):
    """Residuals of x after least-squares regression on z."""
    return x - z @ fit(z, x)


def bh_qvalues(p):
    """Benjamini-Hochberg adjusted p-values."""
    order = np.argsort(p)
    scaled = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.empty(len(p))
    q[order] = np.minimum.accumulate(scaled[::-1])[::-1]
    return np.minimum(q, 1)


def preprocess_pupil(eye):
    """Clean, resample, low-pass filter and z-score the pupil area.

    Returns (grid, pupil_z, derivative, rejected_fraction, coverage):
      grid               30-Hz time grid (s)
      pupil_z            z-scored pupil area on the grid, NaN where unusable
      derivative         time derivative of pupil_z, in z/s
      rejected_fraction  fraction of raw frames rejected
      coverage           fraction of grid points that remain usable
    """
    t = eye.timestamps.to_numpy()
    area = eye.pupil_area.to_numpy().copy()

    # Reject blinks, missing or non-positive areas, and outliers beyond 6 robust SD.
    median = np.nanmedian(area)
    mad = np.nanmedian(abs(area - median))
    rejected = (
        eye.likely_blink.fillna(True).to_numpy()
        | ~np.isfinite(area)
        | (area <= 0)
        | (abs(area - median) > OUTLIER_ROBUST_SD * 1.4826 * mad)
    )
    area[rejected] = np.nan

    # Interpolate onto a uniform grid, bridging only gaps of 0.5 s or less.
    grid = np.arange(t[0], t[-1], 1 / EYE_RATE)
    good = np.isfinite(area)
    t_good = t[good]
    pupil = np.interp(grid, t_good, area[good])
    after = np.clip(np.searchsorted(t_good, grid), 1, good.sum() - 1)
    gap = t_good[after] - t_good[after - 1]
    pupil[gap > MAX_GAP_S] = np.nan

    # Zero-phase low-pass filter, applied separately to each continuous run.
    sos = butter(3, LOWPASS_HZ, fs=EYE_RATE, output="sos")
    filtered = np.full(len(pupil), np.nan)
    runs, _ = label(np.isfinite(pupil))
    for (run,) in find_objects(runs):
        if run.stop - run.start > MIN_RUN_SAMPLES:
            filtered[run] = sosfiltfilt(sos, pupil[run])

    pupil_z = (filtered - np.nanmean(filtered)) / np.nanstd(filtered)
    derivative = np.gradient(pupil_z, 1 / EYE_RATE)
    return grid, pupil_z, derivative, float(rejected.mean()), float(np.isfinite(pupil_z).mean())


def bin_means(t, x, centers):
    """Mean of x in 1-s bins centred on `centers`; NaN with fewer than 21 usable samples.

    Samples after the last bin's right edge are counted in the last bin.
    """
    index = np.searchsorted(centers - 0.5, t, side="right") - 1
    usable = (index >= 0) & (index < len(centers)) & np.isfinite(x)
    total = np.bincount(index[usable], weights=x[usable], minlength=len(centers))
    count = np.bincount(index[usable], minlength=len(centers))
    return np.where(count >= MIN_SAMPLES_PER_BIN, total / np.maximum(count, 1), np.nan)


def binned_speed(running, edges):
    """Mean running speed (cm/s) per bin; NaN for bins without samples."""
    speed = running.speed.to_numpy()
    t = running.timestamps.to_numpy()
    ok = np.isfinite(speed) & np.isfinite(t)
    count = np.histogram(t[ok], edges)[0]
    mean = np.histogram(t[ok], edges, weights=speed[ok])[0] / np.maximum(count, 1)
    mean[count == 0] = np.nan
    return mean


def overlaps_invalid(invalid_times, start, stop):
    """True where the interval [start, stop] overlaps any invalid recording interval."""
    hit = np.zeros(len(start), bool)
    if invalid_times is None:
        return hit
    for _, row in invalid_times.iterrows():
        a = row.get("start_time", np.nan)
        b = row.get("stop_time", row.get("end_time", np.nan))
        hit |= (stop >= a) & (start <= b)
    return hit


def block_table(stim):
    """Start, end and name of each stimulus block."""
    return stim.groupby("stimulus_block").agg(
        start=("start_time", "min"), end=("end_time", "max"), name=("stimulus_name", "first")
    )


def block_of_bin(centers, blocks):
    """Stimulus block of each bin centre; -1 outside every block."""
    block = np.full(len(centers), -1)
    for b, row in blocks.iterrows():
        block[(centers >= row.start) & (centers <= row.end)] = b
    return block


# --- Unit coupling with a circular-shift null -------------------------------------------------


class MaskedCorrelation:
    """Correlate K regressors with every unit, each regressor on its own subset of rows.

    Regressor k uses only the rows where mask[:, k] == 1, and `nuisance` is regressed out of
    both sides on those rows. The K least-squares fits share one batch of Gram-matrix
    algebra, so all circular-shift surrogates are scored at once.

    y: (n, units) firing; nuisance: (n, p); mask: (n, K) of 0/1 floats.
    """

    def __init__(self, y, nuisance, mask):
        self.y = y
        self.nuisance = nuisance
        # Z'Z over the rows of each mask column, and its inverse
        gram = np.einsum("nk,np,nq->kpq", mask, nuisance, nuisance, optimize=True)
        self.inv = np.linalg.pinv(gram)
        # Z'y per mask column, and the residual sum of squares of y after the nuisance fit
        self.zy = np.stack([(mask * nuisance[:, h, None]).T @ y for h in range(nuisance.shape[1])], axis=1)
        self.y_ss = mask.T @ (y * y) - np.einsum("kpu,kpq,kqu->ku", self.zy, self.inv, self.zy, optimize=True)

    def __call__(self, x):
        """x: (n, K), zero outside each column's mask. Returns r with shape (K, units)."""
        zx = x.T @ self.nuisance
        cov = x.T @ self.y - np.einsum("kp,kpq,kqu->ku", zx, self.inv, self.zy, optimize=True)
        x_ss = (x * x).sum(0) - np.einsum("kp,kpq,kq->k", zx, self.inv, zx, optimize=True)
        return cov / np.sqrt(np.maximum(x_ss[:, None] * self.y_ss, 1e-30))


def circular_shift(traces, block):
    """Roll the traces by a random offset of at least 30 bins within each coupling block."""
    shifted = traces.copy()
    for b in COUPLING_BLOCKS:
        rows = np.flatnonzero(block == b)
        if len(rows) > MIN_BINS:
            offset = rng.integers(MIN_SHIFT_BINS, len(rows) - MIN_SHIFT_BINS + 1)
            shifted[rows] = np.roll(shifted[rows], offset, axis=0)
    return shifted


def unit_coupling(rates, pupil, derivative, speed, block, bins, partial):
    """Correlate every unit with pupil size and pupil derivative on the 1-s bins in `bins`.

    With partial=True, intercept, speed, speed^2 and block indicators are regressed out of
    both firing and pupil first. Returns r and p, each (2, units): row 0 is pupil size,
    row 1 the derivative. p is two-sided against N_SHIFTS circular shifts of the pupil traces.
    """
    y = rates[bins]
    x = np.column_stack([pupil[bins], derivative[bins]])
    nuisance = np.column_stack(
        [
            np.ones(len(bins)),
            speed[bins],
            speed[bins] ** 2,
            *[(block[bins] == b).astype(float) for b in COUPLING_BLOCKS],
        ]
    )
    if partial:
        y = residualize(y, nuisance)
        x = residualize(x, nuisance)
    r = np.array([pearson_columns(y, x[:, j, None]) for j in range(2)])

    # Each surrogate is scored on the rows where its shifted trace is finite, and the observed
    # correlation is recomputed on those same rows, so the two are always comparable.
    traces = np.column_stack([pupil, derivative])
    shifted = np.stack([circular_shift(traces, block)[bins] for _ in range(N_SHIFTS)], axis=1)
    mask = np.isfinite(shifted).all(2).astype(float)
    correlate = MaskedCorrelation(y, nuisance if partial else np.ones((len(bins), 1)), mask)
    exceed = np.zeros((2, rates.shape[1]), int)
    for j in range(2):
        observed = correlate(mask * x[:, j, None])
        surrogate = correlate(np.nan_to_num(shifted[:, :, j]) * mask)
        exceed[j] = (abs(surrogate) >= abs(observed)).sum(0)
    return r, (exceed + 1) / (N_SHIFTS + 1)


def lag_curve(population, pupil, valid, block):
    """Correlation of population rate at t with pupil at t + lag, for each lag in LAGS.

    Both bins of a pair must be valid and in the same block. Lags with 60 or fewer pairs are NaN.
    """
    curve = []
    for lag in LAGS:
        now = np.arange(len(population))
        later = now + lag
        inside = (later >= 0) & (later < len(population))
        now, later = now[inside], later[inside]
        keep = valid[now] & valid[later] & (block[now] == block[later])
        now, later = now[keep], later[keep]
        if len(now) > MIN_BINS:
            curve.append(pearson_columns(population[now, None], pupil[later, None])[0])
        else:
            curve.append(np.nan)
    return curve


# --- Bursts -----------------------------------------------------------------------------------


def burst_spikes(spike_times):
    """Mask of spikes that belong to a burst.

    A burst starts at a spike preceded by at least 100 ms of silence and followed by another
    spike within 4 ms. It continues while successive ISIs stay at or below 4 ms.
    """
    isi = np.diff(spike_times)
    silence_before = np.r_[np.inf, isi[:-1]]
    starts = np.flatnonzero((silence_before >= BURST_SILENCE_S) & (isi <= BURST_ISI_S))
    in_burst = np.zeros(len(spike_times), bool)
    for first in starts:
        last = first + 1
        while last < len(spike_times) - 1 and isi[last] <= BURST_ISI_S:
            last += 1
        in_burst[first : last + 1] = True
    return in_burst


def burst_rows(s, units, edges, pupil, derivative, eligible, contexts):
    """Burst-spike fraction of every LGd and LP unit, by pupil size tertile and pupil phase."""
    if eligible.sum() < MIN_BINS:
        return []
    tertiles = np.nanquantile(pupil[eligible], [1 / 3, 2 / 3])
    size = np.where(pupil < tertiles[0], "small", np.where(pupil > tertiles[1], "large", "middle"))
    phase = np.where(
        derivative > PHASE_THRESHOLD,
        "dilation",
        np.where(derivative < -PHASE_THRESHOLD, "constriction", "stable"),
    )
    rows = []
    for u in units.index[units.group.isin(BURST_GROUPS)]:
        spikes = s.spikes(u)
        total = np.histogram(spikes, edges)[0]
        bursty = np.histogram(spikes[burst_spikes(spikes)], edges)[0]
        for context, in_context in contexts.items():
            for factor, labels in [("size", size), ("phase", phase)]:
                for level in np.unique(labels):
                    m = eligible & in_context & (labels == level)
                    if total[m].sum() > 0:
                        rows.append(
                            dict(
                                session=s.session_id,
                                unit=int(u),
                                group=units.loc[u, "group"],
                                context=context,
                                factor=factor,
                                level=level,
                                n_bins=int(m.sum()),
                                burst_spikes=int(bursty[m].sum()),
                                total_spikes=int(total[m].sum()),
                                fraction=bursty[m].sum() / total[m].sum(),
                            )
                        )
    return rows


# --- Flash responses --------------------------------------------------------------------------


def flash_rates(s, unit_ids, onset):
    """Mean rate per unit (spikes/s) in the response and baseline windows of every flash."""
    evoked = np.zeros(len(onset))
    baseline = np.zeros(len(onset))
    for u in unit_ids:
        spikes = s.spikes(u)
        evoked += np.searchsorted(spikes, onset + RESPONSE_END) - np.searchsorted(
            spikes, onset + RESPONSE_START
        )
        baseline += np.searchsorted(spikes, onset) - np.searchsorted(spikes, onset - WINDOW_S)
    evoked /= len(unit_ids) * WINDOW_S
    baseline /= len(unit_ids) * WINDOW_S
    return evoked, baseline


def flash_rows(s, units, t, pupil_z):
    """Flash-evoked firing against pre-flash pupil, for active-block natural-image flashes.

    One row per region and pre-flash pupil tertile, with the mean evoked and baseline rates.
    The remaining columns are per region and repeat across its three rows. The response is
    the evoked rate minus the baseline rate.
      pupil_slope         pupil coefficient when the response is regressed on image
                          identity, pupil, speed and speed^2
      interaction_offset, interaction_gain
                          fit of slope_i = offset + gain * tuning_i, where slope_i is the
                          pupil slope for image i and tuning_i its mean response
      mse_*               5-fold cross-validated error of three models: additive (one pupil
                          slope), multiplicative (pupil scales the image tuning) and
                          interaction (one pupil slope per image)
    """
    stim = s.stim[(s.stim.stimulus_block == 0) & ~s.stim.omitted.fillna(True)].copy()
    onset = stim.start_time.to_numpy()
    pupil = np.interp(onset - PUPIL_LOOKBACK_S, t, pupil_z)
    speed = np.interp(onset - PUPIL_LOOKBACK_S, s.running.timestamps, s.running.speed)
    keep = np.isfinite(pupil) & np.isfinite(speed)
    keep &= ~overlaps_invalid(s.invalid_times, onset - WINDOW_S, onset + RESPONSE_END)
    stim = stim.iloc[np.flatnonzero(keep)]
    onset, pupil, speed = onset[keep], pupil[keep], speed[keep]
    if len(onset) <= MIN_FLASHES:
        return []

    cut = np.quantile(pupil, [1 / 3, 2 / 3])
    tertile = np.where(pupil < cut[0], 0, np.where(pupil > cut[1], 2, 1))
    images = stim.image_name.astype(str).to_numpy()
    image_names = np.unique(images)
    image = np.column_stack([(images == name).astype(float) for name in image_names])
    additive = np.column_stack([image, pupil, speed, speed**2])
    interaction = np.column_stack([image, speed, speed**2, image * pupil[:, None]])
    fold = np.arange(len(onset)) // FOLD_LENGTH % N_FOLDS

    rows = []
    for group in FLASH_GROUPS:
        group_ids = units.index[units.group == group]
        if not len(group_ids):
            continue
        evoked, baseline = flash_rates(s, group_ids, onset)
        response = evoked - baseline

        pupil_slope = fit(additive, response)[-3]
        image_slopes = fit(interaction, response)[-len(image_names) :]
        tuning = fit(image, response)
        offset, gain = fit(np.column_stack([np.ones(len(image_names)), tuning]), image_slopes)

        errors = {"additive": [], "multiplicative": [], "interaction": []}
        for f in range(N_FOLDS):
            train = fold != f
            test = ~train
            predicted_tuning = image @ fit(image[train], response[train])
            multiplicative = np.column_stack([image, speed, speed**2, pupil * predicted_tuning])
            models = [
                ("additive", additive),
                ("multiplicative", multiplicative),
                ("interaction", interaction),
            ]
            for name, X in models:
                beta = fit(X[train], response[train])
                errors[name].extend((response[test] - X[test] @ beta) ** 2)

        for q in range(3):
            m = tertile == q
            rows.append(
                dict(
                    session=s.session_id,
                    group=group,
                    quantile=q,
                    n_flashes=int(m.sum()),
                    pupil=float(pupil[m].mean()),
                    speed=float(speed[m].mean()),
                    response_hz=float(evoked[m].mean()),
                    baseline_hz=float(baseline[m].mean()),
                    pupil_slope=pupil_slope,
                    interaction_offset=offset,
                    interaction_gain=gain,
                    **{f"mse_{name}": np.mean(squared) for name, squared in errors.items()},
                )
            )
    return rows


# --- Per-session driver -----------------------------------------------------------------------


def write_table(rows, columns, name):
    """Write a list of row dicts; `columns` fixes the order and the header of an empty table."""
    pd.DataFrame(rows, columns=columns).to_csv(OUT / name, index=False)


def analyze_session(sid):
    s = load_session(sid)
    t, pupil_z, derivative_z, rejected, coverage = preprocess_pupil(s.eye)
    blocks = block_table(s.stim)

    # 1-s bins over the time covered by both eye tracking and the stimulus blocks
    end = min(t[-1], blocks.end.max())
    edges = np.arange(np.ceil(t[0]), np.floor(end) + 1, 1.0)
    centers = edges[:-1] + 0.5
    pupil = bin_means(t, pupil_z, centers)
    derivative = bin_means(t, derivative_z, centers)
    speed = binned_speed(s.running, edges)
    block = block_of_bin(centers, blocks)
    invalid = overlaps_invalid(s.invalid_times, centers - 0.5, centers + 0.5)

    units = s.units[s.units.group.isin(GROUPS)]
    ids = units.index.to_numpy()
    group = units.group.to_numpy()
    rates = np.array([np.histogram(s.spikes(u), edges)[0] for u in ids], dtype=float).T  # (bins, units)

    contexts = {
        "all": np.isin(block, COUPLING_BLOCKS),
        "active": block == 0,
        "spontaneous": block == 3,
        "passive": block == 5,
    }
    coupling, lags = [], []
    for context, in_context in contexts.items():
        valid = in_context & np.isfinite(pupil) & np.isfinite(derivative) & np.isfinite(speed) & ~invalid
        for mode in ["raw", "stationary", "partial"]:
            usable = (valid & (speed < STATIONARY_SPEED)) if mode == "stationary" else valid
            bins = np.flatnonzero(usable)
            if len(bins) < MIN_BINS:
                continue
            r, p = unit_coupling(rates, pupil, derivative, speed, block, bins, mode == "partial")
            for j, signal in enumerate(["pupil", "derivative"]):
                q = bh_qvalues(p[j])
                for k, u in enumerate(ids):
                    coupling.append(
                        dict(
                            session=sid,
                            unit=int(u),
                            group=group[k],
                            context=context,
                            mode=mode,
                            signal=signal,
                            n_bins=len(bins),
                            r=r[j, k],
                            p=p[j, k],
                            q=q[k],
                        )
                    )

        for name in GROUPS:
            members = np.flatnonzero(group == name)
            if not len(members):
                continue
            curve = lag_curve(rates[:, members].mean(1), pupil, valid, block)
            if np.isfinite(curve).any():
                peak = LAGS[np.nanargmax(abs(np.array(curve)))]
                for lag, r in zip(LAGS, curve):
                    lags.append(
                        dict(
                            session=sid,
                            group=name,
                            context=context,
                            lag_s=lag,
                            r=r,
                            peak=lag == peak,
                            n_units=len(members),
                        )
                    )

    eligible = np.isfinite(pupil) & np.isfinite(derivative) & np.isin(block, COUPLING_BLOCKS) & ~invalid
    bursts = burst_rows(s, units, edges, pupil, derivative, eligible, contexts)
    flashes = flash_rows(s, units, t, pupil_z)

    if sid == EXAMPLE_SESSION or not (OUT / "example.csv").exists():
        populations = {g: rates[:, group == g].mean(1) for g in ["LGd", "LP", "VISp"] if (group == g).any()}
        example = dict(
            time=centers, pupil=pupil, derivative=derivative, speed=speed, block=block, **populations
        )
        pd.DataFrame(example).to_csv(OUT / "example.csv", index=False)

    write_table(coupling, COUPLING_COLUMNS, f"coupling_{sid}.csv")
    write_table(lags, LAG_COLUMNS, f"lags_{sid}.csv")
    write_table(bursts, BURST_COLUMNS, f"bursts_{sid}.csv")
    write_table(flashes, FLASH_COLUMNS, f"flashes_{sid}.csv")
    audit = dict(
        session=sid,
        mouse=s.meta["metadata"]["mouse_id"],
        n_units=len(ids),
        raw_rejected=rejected,
        coverage=coverage,
        n_valid_bins=int((np.isfinite(pupil) & ~invalid).sum()),
        blocks=[
            dict(session=sid, block=int(b), start=row.start, end=row.end, name=row["name"])
            for b, row in blocks.iterrows()
        ],
    )
    (OUT / f"audit_{sid}.json").write_text(json.dumps(audit))
    print(sid, "DONE", coverage, len(ids), flush=True)


def write_flash_table(sid):
    s = load_session(sid)
    t, pupil_z, *_ = preprocess_pupil(s.eye)
    units = s.units[s.units.group.isin(GROUPS)]
    write_table(flash_rows(s, units, t, pupil_z), FLASH_COLUMNS, f"flashes_{sid}.csv")
    print(sid, "FLASH DONE", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--force", action="store_true", help="re-analyze sessions that have an audit file")
    parser.add_argument("--flash-only", action="store_true", help="recompute only the flash tables")
    args = parser.parse_args()
    for path in sorted(CACHE.iterdir()):
        if not (path / "meta.json").exists():
            continue
        if not (args.force or args.flash_only) and (OUT / f"audit_{path.name}.json").exists():
            continue
        try:
            if args.flash_only:
                write_flash_table(int(path.name))
            else:
                analyze_session(int(path.name))
        except Exception:
            traceback.print_exc()
        gc.collect()


if __name__ == "__main__":
    main()
