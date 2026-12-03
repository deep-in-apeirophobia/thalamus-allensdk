"""Intrinsic burst features shared by clustering, propagation and the synthetic check.

Clustering uses spike-train features only. Behaviour and stimulus columns stay out, so that the
later association of burst types with behaviour is not circular.

Feature set (9 columns, all z-scored with the fit-sample mean and SD):

  log_n        log10 spikes in the event
  log_isi1     log10 first intraburst ISI (ms)
  isi_prog     log10(last ISI / first ISI); 0 for doublets. > 0 = decelerating
  log_pre      log10 silence before the first spike (ms)
  log_post     log10 silence after the last spike (ms)
  amp_dec      log10(last-spike amplitude / first-spike amplitude); < 0 = decrement
  log_ibi      log10 interval since the unit's previous event (ms), capped at 100 s
  log_rate     log10(1 + spikes in the 1 s before the event)
  sync_rel     log((other thalamic event onsets within +-10 ms + 0.5) / (session mean + 0.5))

Dropped from the brief's list, with reasons: log mean ISI (r = 0.96 with log ISI_1, because 77% of
events are doublets where the two are equal) and the ISI log slope (undefined for doublets and
nearly a rescaling of isi_prog for 3-spike events). Raw synchrony counts grow with the number of
simultaneously recorded thalamic units (tens to hundreds), so synchrony is taken relative to each
session's mean coincidence count.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["log_n", "log_isi1", "isi_prog", "log_pre", "log_post", "amp_dec", "log_ibi",
            "log_rate", "sync_rel"]
# The clustering set. Amplitude ratio and synchrony are kept as descriptors: each has |r| <= 0.08
# with every timing feature and is zero-inflated or noise-dominated, and adding them lowered
# k-means reproducibility over mouse subsets (results/feature_set_stability.csv).
CLUSTER_FEATURES = ["log_n", "log_isi1", "isi_prog", "log_pre", "log_post", "log_ibi", "log_rate"]
DESCRIPTORS = ["amp_dec", "sync_rel"]


def dequantise_n(n: np.ndarray, seed: int) -> np.ndarray:
    """log10(n + U(-0.5, 0.5)): makes the spike count continuous for density-based methods."""
    rng = np.random.default_rng(seed)
    return np.log10(np.asarray(n, float) + rng.uniform(-0.5, 0.5, len(n)))
FEATURE_LABELS = {
    "log_n": "spikes (log)", "log_isi1": "first ISI (log ms)", "isi_prog": "last/first ISI (log)",
    "log_pre": "pre-silence (log ms)", "log_post": "post-silence (log ms)",
    "amp_dec": "last/first amplitude (log)", "log_ibi": "inter-event interval (log ms)",
    "log_rate": "prior rate (log 1+spk/s)", "sync_rel": "relative synchrony (log)",
}
RAW_COLS = ["n_spikes", "isi_1", "isi_last", "isi_mean", "isi_log_slope", "pre_silence_ms",
            "post_silence_ms", "amp_1", "amp_last", "prev_event_ms", "next_event_ms",
            "rate_before_hz", "rate_after_hz", "sync_thal", "sync_group", "sync_group_frac"]
ISI_COLS = [f"isi_{k}" for k in range(1, 9)]
AMP_COLS = [f"amp_{k}" for k in range(1, 10)]
KEY_COLS = ["session", "mouse", "unit_id", "t_start", "group", "nucleus", "qc", "lts_classic",
            "invalid", "block", "pre_censored", "post_censored"]


def valid_mask(ev: pd.DataFrame) -> np.ndarray:
    """QC units, valid times, inside a stimulus block, not censored at the window edges."""
    return (ev.qc & ~ev.invalid & (ev.block != "between") & ~ev.pre_censored
            & ~ev.post_censored).to_numpy()


def compute(ev: pd.DataFrame, sync_base: float | pd.Series) -> pd.DataFrame:
    """Raw (unscaled) feature matrix. `sync_base` is the session mean of sync_thal (scalar or per row)."""
    n = ev.n_spikes.to_numpy(float)
    isi1 = np.clip(ev.isi_1.to_numpy(float), 0.2, None)
    isil = np.clip(ev.isi_last.to_numpy(float), 0.2, None)
    a1 = ev.amp_1.to_numpy(float)
    al = ev.amp_last.to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        amp = np.log10(al / a1)
    amp = np.where(np.isfinite(amp), np.clip(amp, -1, 1), 0.0)
    base = np.asarray(sync_base, float)
    sync = np.clip(ev.sync_thal.to_numpy(float), 0, None)
    return pd.DataFrame({
        "log_n": np.log10(n),
        "log_isi1": np.log10(isi1),
        "isi_prog": np.log10(isil / isi1),
        "log_pre": np.log10(np.clip(ev.pre_silence_ms.to_numpy(float), 0.2, 1e5)),
        "log_post": np.log10(np.clip(ev.post_silence_ms.to_numpy(float), 0.2, 1e5)),
        "amp_dec": amp,
        "log_ibi": np.log10(np.clip(ev.prev_event_ms.to_numpy(float), 0.2, 1e5)),
        "log_rate": np.log10(1 + ev.rate_before_hz.to_numpy(float)),
        "sync_rel": np.log((sync + 0.5) / (base + 0.5)),
    }, index=ev.index)


def sequence_input(ev: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Autoencoder input: masked log ISI and log amplitude sequences plus silences and length.

    Returns (x, mask) with x = [8 log ISIs, 9 log amplitudes, log pre, log post, log n] and a mask
    of the same width (1 where the entry exists). Missing entries are 0 in x.
    """
    isi = np.log10(np.clip(ev[ISI_COLS].to_numpy(float), 0.2, None)) - 0.5
    amp = np.log10(np.clip(ev[AMP_COLS].to_numpy(float), 0.05, None))
    m_isi, m_amp = np.isfinite(isi), np.isfinite(amp)
    rest = np.c_[(np.log10(np.clip(ev.pre_silence_ms.to_numpy(float), 0.2, 1e5)) - 1.5) / 0.6,
                 (np.log10(np.clip(ev.post_silence_ms.to_numpy(float), 0.2, 1e5)) - 1.4) / 0.6,
                 (np.log10(ev.n_spikes.to_numpy(float)) - 0.35) / 0.12]
    x = np.c_[np.where(m_isi, isi, 0) / 0.2, np.where(m_amp, amp, 0) / 0.05, rest]
    mask = np.c_[m_isi, m_amp, np.ones_like(rest, bool)].astype(np.float32)
    return x.astype(np.float32), mask
