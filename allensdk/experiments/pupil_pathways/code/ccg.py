"""Cross-correlograms between spike trains, with interval-jitter and shift-predictor corrections.

Spike times are put on a 1-ms grid. For a reference spike in bin b and a target spike in bin c,
the lag is c - b ms, so a positive lag means the target fired after the reference. The raw
cross-correlogram R(k) counts reference-target pairs at each lag k in [-MAX_LAG, MAX_LAG].

Jitter correction (Smith & Kohn 2008; Amarasingham et al. 2012): split time into W-ms windows
and suppose every target spike were moved to a uniformly random 1-ms bin inside its own window.
The expected cross-correlogram under that null, J_W(k), keeps all firing-rate structure slower
than W ms and removes finer timing. It has a closed form. A target spike whose window starts at
bin s lands at lag k with probability 1/W for each k in [s - b, s - b + W). So J_W is the
histogram of (s - b) convolved with a W-bin box and divided by W.

  R - J_25  timing structure finer than 25 ms ("fast coupling")
  R - J_5   timing structure finer than 5 ms (the sharp peak a monosynaptic connection makes)

Shift predictor: the same quantities computed with the target train moved one flash period
(750 ms) earlier and later. Structure locked to the flash cycle survives the shift; spike-by-spike
coordination does not. Subtracting the jitter-corrected shift predictor leaves coordination that
the stimulus does not explain.
"""

import numpy as np
from scipy.stats import poisson

MAX_LAG = 50  # ms
JITTER = 25  # ms, the default window
SHARP_JITTER = 5  # ms
LAGS = np.arange(-MAX_LAG, MAX_LAG + 1)
N_LAGS = len(LAGS)
PAIRS_PER_CHUNK = 4_000_000  # bounds memory when a reference train meets many target spikes


def to_ms(times):
    """Spike times (s) to integer 1-ms bins."""
    return np.floor(np.asarray(times) * 1000).astype(np.int64)


class TargetTrains:
    """Spike trains (1-ms bins) of several target units, merged into one time-sorted array."""

    def __init__(self, trains):
        self.n_units = len(trains)
        bins = np.concatenate(trains) if trains else np.zeros(0, np.int64)
        units = np.repeat(np.arange(len(trains)), [len(t) for t in trains])
        order = np.argsort(bins, kind="stable")
        self.bins = bins[order]
        self.units = units[order]
        self.duration_ms = max(int(self.bins[-1] - self.bins[0]), 1) if len(self.bins) else 1


def shifted_copies(train, shift_ms):
    """One train holding the input moved shift_ms earlier and shift_ms later (sorted)."""
    return np.sort(np.concatenate([train - shift_ms, train + shift_ms]))


def pairs_within(reference, target_bins, first_lag, last_lag):
    """Index arrays (i, j) of every pair with first_lag <= target_bins[j] - reference[i] <= last_lag."""
    lo = np.searchsorted(target_bins, reference + first_lag, "left")
    hi = np.searchsorted(target_bins, reference + last_lag, "right")
    n = hi - lo
    i = np.repeat(np.arange(len(reference)), n)
    j = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo, n)
    return i, j


def cross_correlograms(reference, labels, n_labels, targets, jitters=(JITTER,)):
    """Raw and jitter-expected cross-correlograms of one reference train against every target.

    reference: 1-ms bins of the reference spikes (sorted).
    labels: integer label per reference spike, in [0, n_labels); spikes labelled -1 are skipped.
            Each label gets its own cross-correlograms, so one pass covers every combination of
            pupil state and spike type.
    targets: TargetTrains.
    jitters: jitter windows (ms) for which to return the expected cross-correlogram.

    Returns raw, a float32 array of shape (targets.n_units, n_labels, N_LAGS), and a dict
    {window: expected} of arrays with the same shape.
    """
    keep = labels >= 0
    reference, labels = reference[keep], labels[keep]
    size = targets.n_units * n_labels
    widest = max(jitters)
    first_start = {w: -MAX_LAG - w + 1 for w in jitters}  # earliest window start that reaches -MAX_LAG
    n_starts = {w: MAX_LAG - first_start[w] + 1 for w in jitters}
    raw = np.zeros(size * N_LAGS)
    starts = {w: np.zeros(size * n_starts[w]) for w in jitters}

    # A window start is at most widest - 1 bins before its spike, so lags up to
    # MAX_LAG + widest - 1 are needed as well as raw lags in [-MAX_LAG, MAX_LAG].
    rate = len(targets.bins) / targets.duration_ms
    chunk = max(1000, int(PAIRS_PER_CHUNK / max(rate * 2 * (MAX_LAG + widest), 1e-9)))
    for a in range(0, len(reference), chunk):
        ref, lab = reference[a : a + chunk], labels[a : a + chunk]
        i, j = pairs_within(ref, targets.bins, -MAX_LAG - widest + 1, MAX_LAG + widest - 1)
        row = targets.units[j] * n_labels + lab[i]

        lag = targets.bins[j] - ref[i]
        inside = abs(lag) <= MAX_LAG
        raw += np.bincount(row[inside] * N_LAGS + lag[inside] + MAX_LAG, minlength=size * N_LAGS)

        for w in jitters:
            start = (targets.bins[j] // w) * w - ref[i]
            inside = (start >= first_start[w]) & (start <= MAX_LAG)
            index = row[inside] * n_starts[w] + start[inside] - first_start[w]
            starts[w] += np.bincount(index, minlength=size * n_starts[w])

    expected = {}
    for w in jitters:
        counts = starts[w].reshape(targets.n_units, n_labels, n_starts[w])
        # J_w(k) = (1 / w) * sum of start counts over starts in [k - w + 1, k]
        cumulative = np.concatenate([np.zeros(counts.shape[:2] + (1,)), np.cumsum(counts, axis=-1)], axis=-1)
        last = LAGS - first_start[w]  # index of start == k
        expected[w] = ((cumulative[..., last + 1] - cumulative[..., last - w + 1]) / w).astype(np.float32)
    return raw.reshape(targets.n_units, n_labels, N_LAGS).astype(np.float32), expected


def window_coincidences(reference, bin_index, n_bins, target, first_lag, last_lag, jitter=JITTER):
    """Per time bin, raw and jitter-expected coincidences inside a lag window.

    reference: 1-ms bins of the reference spikes; bin_index: the time bin of each reference spike
    (spikes outside every bin have bin_index -1); target: sorted 1-ms bins of the target spikes,
    which may merge several units. Counts lags first_lag..last_lag inclusive. Summed over all
    bins, the result equals the sum of R and J_jitter from cross_correlograms over the same lags.

    Returns (n_reference, raw, expected), each of length n_bins.
    """
    keep = bin_index >= 0
    reference, bin_index = reference[keep], bin_index[keep]
    hits = np.searchsorted(target, reference + last_lag, "right") - np.searchsorted(
        target, reference + first_lag, "left"
    )
    expected = np.zeros(len(reference))
    for k in range(first_lag, last_lag + 1):
        start = ((reference + k) // jitter) * jitter
        expected += np.searchsorted(target, start + jitter, "left") - np.searchsorted(target, start, "left")
    expected /= jitter
    return (
        np.bincount(bin_index, minlength=n_bins),
        np.bincount(bin_index, weights=hits, minlength=n_bins),
        np.bincount(bin_index, weights=expected, minlength=n_bins),
    )


def window_sum(ccg, window):
    """Sum of a cross-correlogram (lags on the last axis) over lags window[0]..window[1]."""
    first, last = window
    return ccg[..., first + MAX_LAG : last + MAX_LAG + 1].sum(-1)


# --- Significant pairs -----------------------------------------------------------------------

SHARP_FORWARD = (1, 4)  # ms; target spikes 1-5 ms after the reference (bins [1, 2) to [4, 5))
SHARP_REVERSE = (-4, -1)
P_THRESHOLD = 1e-6
MIN_COINCIDENCES = 20
PEAK_SEARCH = 10  # ms


def connection_test(raw, expected, direction=1):
    """Flag pairs whose corrected cross-correlogram (lags on the last axis) peaks 1-4 ms off zero.

    With J_5 as `expected`, this is the usual screen for putative monosynaptic connections; with
    J_25 it also accepts the broader peaks of fast functional coupling. direction=1 tests the
    reference leading (lags +1..+4 ms); direction=-1 tests the target leading (lags -4..-1).
    A pair is selected when:
      1. raw coincidences in the window number at least 20 and exceed the expectation with
         Poisson p < 1e-6;
      2. the excess in the window is more than twice the excess in the mirror window;
      3. the largest corrected bin within +-10 ms lies inside the window.

    Returns a boolean array.
    """
    window, mirror = (SHARP_FORWARD, SHARP_REVERSE) if direction == 1 else (SHARP_REVERSE, SHARP_FORWARD)
    observed = window_sum(raw, window)
    baseline = window_sum(expected, window)
    p = poisson.sf(observed - 1, np.maximum(baseline, 1e-12))
    excess = observed - baseline
    mirror_excess = window_sum(raw, mirror) - window_sum(expected, mirror)

    corrected = (raw - expected)[..., MAX_LAG - PEAK_SEARCH : MAX_LAG + PEAK_SEARCH + 1]
    peak_lag = np.argmax(corrected, axis=-1) - PEAK_SEARCH
    return (
        (observed >= MIN_COINCIDENCES)
        & (p < P_THRESHOLD)
        & (excess > np.maximum(2 * mirror_excess, 0))
        & (peak_lag >= window[0])
        & (peak_lag <= window[1])
    )


# --- Spike types -----------------------------------------------------------------------------

# Low-threshold bursts (Lu, Guido & Sherman 1992), the same criterion as pupil_thalamus:
# at least 100 ms of silence, then an inter-spike interval of 4 ms or less; the burst continues
# while intervals stay at or below 4 ms.
BURST_SILENCE_S = 0.1
BURST_ISI_S = 0.004
SPIKE_TYPES = [
    "burst, 1st spike",
    "burst, 2nd spike",
    "burst, 3rd+ spike",
    "tonic, ISI < 10 ms",
    "tonic, ISI 10-30 ms",
    "tonic, ISI 30-100 ms",
    "tonic, ISI >= 100 ms",
]
N_BURST_TYPES = 3  # the first three entries of SPIKE_TYPES
TONIC_ISI_EDGES = [0.01, 0.03, 0.1]  # s; preceding-interval bins for tonic spikes


def spike_types(times):
    """Index into SPIKE_TYPES for every spike of one train (times in s, sorted)."""
    n = len(times)
    before = np.r_[np.inf, np.diff(times)]  # interval since the previous spike
    after = np.r_[np.diff(times), np.inf]

    position = np.zeros(n, int)  # 0 = tonic, 1 = first burst spike, 2 = second, ...
    for first in np.flatnonzero((before >= BURST_SILENCE_S) & (after <= BURST_ISI_S)):
        k = first
        position[k] = 1
        while k + 1 < n and before[k + 1] <= BURST_ISI_S:
            k += 1
            position[k] = k - first + 1

    tonic_type = N_BURST_TYPES + np.searchsorted(TONIC_ISI_EDGES, before, side="right")
    return np.where(position > 0, np.minimum(position, N_BURST_TYPES) - 1, tonic_type)
