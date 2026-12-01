"""Checks of the cross-correlogram code on synthetic spike trains.

1. cross_correlograms matches a brute-force count of raw lags and a brute-force evaluation of
   the jitter expectation for 25-ms and 5-ms windows, label by label.
2. The closed-form jitter expectation matches the average of 1000 actual jitter surrogates,
   for both windows.
3. window_coincidences, summed over time bins, equals the window sums of the cross-correlograms.
4. An injected 2-3 ms connection is found by both pair screens (5-ms and 25-ms jitter), and
   R - J_5 recovers the expected 36% of it in the 1-4 ms window. An unconnected pair sharing
   slow and 30-ms common input passes neither screen.
5. Shift predictor: two trains driven by the same periodic flash (every 750 ms, latencies 30
   and 33 ms) show fast coupling after 25-ms jitter correction, and none once the shift
   predictor is subtracted.
6. spike_types labels a hand-built train correctly, and its burst spikes are exactly those found
   by pupil_thalamus's burst_spikes on random bursty trains.

Writes results/validation.json. Runs in about a minute on a laptop.
"""

import json
from pathlib import Path

import numpy as np

from ccg import (
    LAGS,
    MAX_LAG,
    SHARP_FORWARD,
    TargetTrains,
    connection_test,
    cross_correlograms,
    shifted_copies,
    spike_types,
    window_coincidences,
    window_sum,
)
from pupil_helpers import burst_spikes

OUT = Path(__file__).resolve().parents[1] / "results"
JITTERS = (25, 5)
rng = np.random.default_rng(20261119)


def bernoulli_train(rate_hz):
    """Spike bins (ms) from a per-ms rate array, at most one spike per bin."""
    return np.flatnonzero(rng.uniform(size=len(rate_hz)) < rate_hz / 1000).astype(np.int64)


def brute_force(reference, labels, n_labels, trains, jitter):
    """Raw and jitter-expected cross-correlograms by explicit enumeration of every pair."""
    raw = np.zeros((len(trains), n_labels, len(LAGS)))
    expected = np.zeros_like(raw)
    for u, target in enumerate(trains):
        for b, label in zip(reference, labels):
            if label < 0:
                continue
            lag = target - b
            inside = abs(lag) <= MAX_LAG
            np.add.at(raw[u, label], lag[inside] + MAX_LAG, 1)
            start = (target // jitter) * jitter - b
            spread = (start[:, None] + np.arange(jitter)).ravel()
            inside = abs(spread) <= MAX_LAG
            np.add.at(expected[u, label], spread[inside] + MAX_LAG, 1 / jitter)
    return raw, expected


def check_brute_force():
    duration = 20_000  # ms
    reference = bernoulli_train(np.full(duration, 15.0))
    trains = [bernoulli_train(np.full(duration, rate)) for rate in (8.0, 12.0, 20.0)]
    labels = rng.integers(-1, 3, len(reference))
    raw, expected = cross_correlograms(reference, labels, 3, TargetTrains(trains), jitters=JITTERS)
    errors = {}
    for w in JITTERS:
        raw_b, expected_b = brute_force(reference, labels, 3, trains, w)
        errors[w] = (float(abs(raw - raw_b).max()), float(abs(expected[w] - expected_b).max()))
    return errors


def check_monte_carlo(n_surrogates=1000):
    duration = 200_000
    t = np.arange(duration) / 1000
    slow = 1 + 0.8 * np.sin(2 * np.pi * 0.5 * t)
    reference = bernoulli_train(20 * slow)
    target = bernoulli_train(20 * slow)
    labels = np.zeros(len(reference), int)
    _, expected = cross_correlograms(reference, labels, 1, TargetTrains([target]), jitters=JITTERS)
    max_z = {}
    for w in JITTERS:
        surrogates = []
        for _ in range(n_surrogates):
            jittered = np.sort((target // w) * w + rng.integers(0, w, len(target)))
            surrogates.append(cross_correlograms(reference, labels, 1, TargetTrains([jittered]))[0][0, 0])
        surrogates = np.array(surrogates)
        z = (surrogates.mean(0) - expected[w][0, 0]) / (surrogates.std(0) / np.sqrt(n_surrogates))
        max_z[w] = float(abs(z).max())
    return max_z


def check_window_sums():
    duration = 100_000
    reference = bernoulli_train(np.full(duration, 15.0))
    target = bernoulli_train(np.full(duration, 10.0))
    labels = np.zeros(len(reference), int)
    raw, expected = cross_correlograms(reference, labels, 1, TargetTrains([target]), jitters=JITTERS)
    error = 0.0
    for window, w in [((1, 10), 25), ((-10, -1), 25), ((1, 4), 5)]:
        n_ref, hits, expected_bins = window_coincidences(
            reference, reference // 1000, duration // 1000, target, *window, w
        )
        error = max(
            error,
            abs(hits.sum() - window_sum(raw, window)[0, 0]),
            abs(expected_bins.sum() - window_sum(expected[w], window)[0, 0]),
            abs(n_ref.sum() - len(reference)),
        )
    return float(error)


def check_recovery(efficacy=0.05):
    duration = 3_000_000  # 50 min
    t = np.arange(duration) / 1000
    slow = 1 + 0.8 * np.sin(2 * np.pi * 0.2 * t)
    # Common input: 2 events/s, each tripling both rates for 30 ms
    events = np.flatnonzero(rng.uniform(size=duration) < 2 / 1000)
    fast = np.ones(duration)
    for offset in range(30):
        fast[np.minimum(events + offset, duration - 1)] = 3
    reference = bernoulli_train(10 * slow * fast)
    unconnected = bernoulli_train(5 * slow * fast)
    driving = reference[rng.uniform(size=len(reference)) < efficacy]
    evoked = driving + rng.integers(2, 4, len(driving))  # 2 or 3 ms delay
    connected = np.unique(np.concatenate([bernoulli_train(5 * slow * fast), evoked]))

    labels = np.zeros(len(reference), int)
    raw, expected = cross_correlograms(reference, labels, 1, TargetTrains([connected, unconnected]), JITTERS)
    raw, sharp, broad = raw[:, 0], expected[5][:, 0], expected[25][:, 0]
    # A 5-ms window absorbs 3.2 of every 5 excess coincidences at lag 2 or 3 into J_5 (see ccg.py)
    estimate = window_sum(raw - sharp, SHARP_FORWARD) / len(reference)
    return dict(
        injected_efficacy=efficacy,
        expected_sharp_recovery=efficacy * (1 - 3.2 / 5),
        connected_sharp_estimate=float(estimate[0]),
        connected_sharp_se=float(np.sqrt(window_sum(raw, SHARP_FORWARD)[0]) / len(reference)),
        connected_passes_sharp_screen=bool(connection_test(raw, sharp)[0]),
        connected_passes_broad_screen=bool(connection_test(raw, broad)[0]),
        unconnected_sharp_estimate=float(estimate[1]),
        unconnected_passes_sharp_screen=bool(connection_test(raw, sharp)[1]),
        unconnected_passes_broad_screen=bool(connection_test(raw, broad)[1]),
    )


def check_shift_predictor():
    duration = 3_000_000
    rate_a, rate_b = np.full(duration, 5.0), np.full(duration, 5.0)
    for onset in range(0, duration - 1000, 750):
        rate_a[onset + 30 : onset + 45] = 80  # sharp onset transient at 30 ms
        rate_b[onset + 33 : onset + 48] = 80  # and 3 ms later in the second train
    a, b = bernoulli_train(rate_a), bernoulli_train(rate_b)
    labels = np.zeros(len(a), int)
    raw, expected = cross_correlograms(a, labels, 1, TargetTrains([b]))
    shift_raw, shift_expected = cross_correlograms(a, labels, 1, TargetTrains([shifted_copies(b, 750)]))
    fast = (raw - expected[25])[0, 0]
    noise = fast - (shift_raw - shift_expected[25])[0, 0] / 2
    window = (1, 10)
    return dict(
        relative_fast_coupling=float(window_sum(fast, window) / window_sum(expected[25][0, 0], window)),
        relative_after_shift_predictor=float(
            window_sum(noise, window) / window_sum(expected[25][0, 0], window)
        ),
        se_relative=float(np.sqrt(window_sum(raw[0, 0], window)) / window_sum(expected[25][0, 0], window)),
    )


def check_spike_types():
    times = np.array([0.0, 0.2, 0.202, 0.205, 0.2085, 0.22, 0.225, 0.26, 0.5, 0.503, 0.6])
    expected = [6, 0, 1, 2, 2, 4, 3, 5, 0, 1, 5]
    hand_built = spike_types(times).tolist() == expected

    agree = True
    for _ in range(20):
        # Bursty train: tonic spikes plus bursts of 2-6 spikes at 2-5 ms intervals
        tonic = np.cumsum(rng.exponential(0.08, 3000))
        starts = np.sort(rng.uniform(0, tonic[-1], 300))
        bursts = [s + np.cumsum(rng.uniform(0.002, 0.005, rng.integers(2, 7))) for s in starts]
        train = np.unique(np.concatenate([tonic, *bursts]))
        agree &= bool(np.array_equal(spike_types(train) <= 2, burst_spikes(train)))
    return hand_built, agree


if __name__ == "__main__":
    brute = check_brute_force()
    for w, (raw_error, expected_error) in brute.items():
        assert raw_error == 0 and expected_error < 1e-4, (w, raw_error, expected_error)
    max_z = check_monte_carlo()
    assert max(max_z.values()) < 5, max_z
    window_error = check_window_sums()
    assert window_error < 1e-3, window_error
    recovery = check_recovery()
    assert recovery["connected_passes_sharp_screen"] and recovery["connected_passes_broad_screen"], recovery
    assert not recovery["unconnected_passes_sharp_screen"], recovery
    assert not recovery["unconnected_passes_broad_screen"], recovery
    gap = recovery["connected_sharp_estimate"] - recovery["expected_sharp_recovery"]
    assert abs(gap) < 4 * recovery["connected_sharp_se"], recovery
    shift = check_shift_predictor()
    assert shift["relative_fast_coupling"] > 10 * shift["se_relative"], shift
    assert abs(shift["relative_after_shift_predictor"]) < 4 * shift["se_relative"], shift
    hand_built, agree = check_spike_types()
    assert hand_built and agree, (hand_built, agree)

    validation = dict(
        brute_force_max_error={f"jitter_{w}ms": dict(raw=r, expected=e) for w, (r, e) in brute.items()},
        monte_carlo_jitter_max_abs_z={f"jitter_{w}ms": z for w, z in max_z.items()},
        window_sum_max_error=window_error,
        recovery=recovery,
        shift_predictor=shift,
        spike_types_hand_built=hand_built,
        bursts_match_pupil_thalamus=agree,
    )
    OUT.mkdir(exist_ok=True)
    (OUT / "validation.json").write_text(json.dumps(validation, indent=2))
    print(json.dumps(validation, indent=2))
