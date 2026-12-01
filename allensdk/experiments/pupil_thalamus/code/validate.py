"""Two checks behind the pupil analysis.

1. The batched partial correlation in analyze.MaskedCorrelation equals an explicit
   least-squares calculation on random data.
2. Stimulus clock: in one session, the first LGd PSTH bin above baseline + 3 SD should fall
   about 30-40 ms after the display-corrected start_time. Around 80 ms would mean the
   uncorrected clock.

Writes results/validation.json and results/clock_sanity_psth.csv.
"""

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import OUT, MaskedCorrelation  # noqa: E402
from vbn_cache import load_session  # noqa: E402

CLOCK_SESSION = 1043752325
PSTH_BIN_S = 0.005


def batched_correlation_error():
    """Largest absolute difference between MaskedCorrelation and explicit lstsq residuals."""
    rng = np.random.default_rng(3)
    n, n_units, k = 200, 5, 8
    nuisance = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = rng.normal(size=(n, n_units))
    x = rng.normal(size=(n, k))
    mask = (rng.uniform(size=(n, k)) > 0.1).astype(float)
    batched = MaskedCorrelation(y, nuisance, mask)(x * mask)

    reference = []
    for i in range(k):
        rows = mask[:, i].astype(bool)
        z = nuisance[rows]
        y_res = y[rows] - z @ np.linalg.lstsq(z, y[rows], rcond=None)[0]
        x_res = x[rows, i] - z @ np.linalg.lstsq(z, x[rows, i], rcond=None)[0]
        reference.append(
            (y_res * x_res[:, None]).sum(0) / np.sqrt((y_res * y_res).sum(0) * (x_res * x_res).sum())
        )
    return float(np.max(abs(batched - np.array(reference))))


def clock_check():
    """PSTH around active-block flashes for LGd, LP and VISp; prints the first threshold crossing.

    Returns the PSTH rows and the number of flashes.
    """
    s = load_session(CLOCK_SESSION)
    stim = s.stim[(s.stim.stimulus_block == 0) & ~s.stim.omitted.fillna(True)]
    onset = stim.start_time.to_numpy()
    edges = np.arange(-0.05, 0.151, PSTH_BIN_S)
    centers = (edges[:-1] + edges[1:]) / 2
    rows = []
    for g in ["LGd", "LP", "VISp"]:
        ids = s.units.index[s.units.group == g]
        counts = np.zeros(len(edges) - 1)
        for unit in ids:
            spikes = s.spikes(unit)
            upper = np.searchsorted(spikes, onset[:, None] + edges[None, 1:])
            lower = np.searchsorted(spikes, onset[:, None] + edges[None, :-1])
            counts += (upper - lower).sum(0)
        rate = counts / (len(ids) * len(onset) * PSTH_BIN_S)
        before = edges[:-1] < 0
        baseline, sd = rate[before].mean(), rate[before].std()
        above = np.flatnonzero(~before & (rate > baseline + 3 * sd))
        onset_s = float(edges[above[0]] + PSTH_BIN_S / 2) if len(above) else None
        for time, r in zip(centers, rate):
            rows.append(
                dict(
                    session=CLOCK_SESSION,
                    group=g,
                    time_s=time,
                    rate_hz=r,
                    n_units=len(ids),
                    n_flashes=len(onset),
                )
            )
        print(g, "first above baseline+3SD", onset_s, flush=True)
    return rows, len(onset)


if __name__ == "__main__":
    error = batched_correlation_error()
    assert error < 1e-10, error
    psth, n_flashes = clock_check()
    pd.DataFrame(psth).to_csv(OUT / "clock_sanity_psth.csv", index=False)
    validation = dict(
        batched_partial_corr_max_abs_error=error,
        clock_session=CLOCK_SESSION,
        n_flashes=n_flashes,
        note="Threshold latency is a descriptive sanity check, not a robust inferential onset estimate.",
    )
    (OUT / "validation.json").write_text(json.dumps(validation, indent=2))
