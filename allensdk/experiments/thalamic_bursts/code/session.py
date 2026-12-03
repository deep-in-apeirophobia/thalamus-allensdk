"""Load one compact session written by extract.py and build its behavioural time series.

    s = load(1064639378)
    s.units                 every in-brain unit; `group`, `qc` columns added
    s.spikes(uid), s.amplitudes(uid)
    s.blocks                one row per stimulus block: start, end, name, active
    s.behavior              Behavior object; .at(times) returns a DataFrame of covariates
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("VBN_COMPACT", "/data/vbn/compact"))
QC = dict(amplitude_cutoff=0.1, presence_ratio=0.9, isi_violations=0.5)


def qc_mask(units: pd.DataFrame) -> pd.Series:
    return (
        (units.quality == "good")
        & (units.amplitude_cutoff < QC["amplitude_cutoff"])
        & (units.presence_ratio > QC["presence_ratio"])
        & (units.isi_violations < QC["isi_violations"])
    )


def block_name(name: str) -> str:
    """Short labels for VBN stimulus blocks."""
    n = str(name).lower()
    if "gabor" in n:
        return "gabor"
    if "flash" in n:
        return "full_field_flash"
    if "spontaneous" in n:
        return "spontaneous"
    if "natural_movie" in n:
        return "movie"
    return "images"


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
    invalid: pd.DataFrame | None
    opto: pd.DataFrame | None
    meta: dict
    _times: np.ndarray = field(repr=False)
    _amps: np.ndarray = field(repr=False)
    _off: dict = field(repr=False)

    def spikes(self, uid) -> np.ndarray:
        a, b = self._off[int(uid)]
        return self._times[a:b]

    def amplitudes(self, uid) -> np.ndarray:
        a, b = self._off[int(uid)]
        return self._amps[a:b]

    def has_spikes(self, uid) -> bool:
        return int(uid) in self._off

    @property
    def blocks(self) -> pd.DataFrame:
        g = self.stim.groupby("stimulus_block")
        b = pd.DataFrame({
            "start": g.start_time.min(),
            "end": g.end_time.max(),
            "stimulus_name": g.stimulus_name.first(),
            "active": g.active.first() if "active" in self.stim else False,
        })
        b["label"] = [
            ("active" if a else "passive") if block_name(n) == "images" else block_name(n)
            for n, a in zip(b.stimulus_name, b.active)
        ]
        return b.sort_values("start")

    def analysis_window(self) -> tuple[float, float]:
        """From the first stimulus onset to the last stimulus offset (optotagging excluded)."""
        return float(self.stim.start_time.min()), float(self.stim.end_time.max())

    def invalid_intervals(self) -> np.ndarray:
        if self.invalid is None or not len(self.invalid):
            return np.zeros((0, 2))
        cols = [c for c in ("start_time", "stop_time") if c in self.invalid]
        if len(cols) < 2:
            return np.zeros((0, 2))
        return self.invalid[cols].to_numpy(float)


def load(session_id: int, root: Path = ROOT) -> Session:
    d = Path(root) / str(session_id)
    units = pd.read_parquet(d / "units.parquet")
    units["qc"] = qc_mask(units)
    npz = np.load(d / "spikes.npz")
    ids, offsets = npz["unit_ids"], npz["offsets"]
    off = {int(u): (int(offsets[k]), int(offsets[k + 1])) for k, u in enumerate(ids)}
    amps = npz["amplitudes"] if "amplitudes" in npz.files else np.full(len(npz["times"]), np.nan)

    def opt(name):
        p = d / f"{name}.parquet"
        return pd.read_parquet(p) if p.exists() else None

    stim = pd.read_parquet(d / "stimulus_presentations.parquet")
    stim = stim[np.isfinite(stim.start_time)].sort_values("start_time").reset_index(drop=True)
    return Session(
        session_id=int(session_id), units=units, stim=stim,
        trials=pd.read_parquet(d / "trials.parquet"), licks=pd.read_parquet(d / "licks.parquet"),
        rewards=pd.read_parquet(d / "rewards.parquet"),
        running=pd.read_parquet(d / "running_speed.parquet"),
        eye=pd.read_parquet(d / "eye_tracking.parquet"),
        invalid=opt("invalid_times"), opto=opt("optotagging"),
        meta=json.loads((d / "meta.json").read_text()),
        _times=npz["times"], _amps=amps, _off=off,
    )


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    """Centred moving average that ignores NaNs."""
    if n <= 1:
        return x
    ok = np.isfinite(x)
    k = np.ones(n)
    num = np.convolve(np.where(ok, x, 0.0), k, "same")
    den = np.convolve(ok.astype(float), k, "same")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


class Behavior:
    """Behavioural covariates on a common clock, sampled at arbitrary times with .at()."""

    def __init__(self, s: Session):
        # running: 60 Hz, smoothed over 250 ms
        r = s.running.sort_values("timestamps")
        self.run_t = r.timestamps.to_numpy(float)
        self.run_v = _smooth(r.speed.to_numpy(float), 15)

        # pupil: blinks removed, diameter from area, z-scored within the analysis window
        e = s.eye.sort_values("timestamps")
        self.eye_t = e.timestamps.to_numpy(float)
        area = e.pupil_area.to_numpy(float).copy()
        if "likely_blink" in e:
            area[e.likely_blink.fillna(False).to_numpy(bool)] = np.nan
        diam = np.sqrt(np.clip(area, 0, None) / np.pi)
        diam = _smooth(diam, 15)
        lo, hi = s.analysis_window()
        w = (self.eye_t >= lo) & (self.eye_t <= hi) & np.isfinite(diam)
        mu, sd = (np.nanmean(diam[w]), np.nanstd(diam[w])) if w.any() else (np.nan, np.nan)
        self.pupil_z = (diam - mu) / sd
        dt = np.gradient(self.eye_t) if len(self.eye_t) > 1 else np.ones_like(self.eye_t)
        self.pupil_dz = _smooth(np.gradient(self.pupil_z) / dt, 30)  # z per second, 0.5 s smooth

        # saccades: pupil centre relative to corneal reflection, velocity > median + 6 MAD
        self.saccades = np.array([])
        if {"pupil_center_x", "cr_center_x"} <= set(e.columns):
            x = (e.pupil_center_x - e.cr_center_x).to_numpy(float)
            y = (e.pupil_center_y - e.cr_center_y).to_numpy(float)
            v = np.hypot(np.gradient(x), np.gradient(y)) / dt
            if "likely_blink" in e:
                v[e.likely_blink.fillna(False).to_numpy(bool)] = np.nan
            med = np.nanmedian(v)
            mad = np.nanmedian(np.abs(v - med))
            above = np.nan_to_num(v > med + 6 * 1.4826 * mad, nan=False).astype(bool)
            onsets = np.flatnonzero(above & ~np.r_[False, above[:-1]])
            t = self.eye_t[onsets]
            self.saccades = t[np.r_[True, np.diff(t) > 0.1]] if len(t) else t  # refractory 100 ms

        self.licks = np.sort(s.licks.timestamps.to_numpy(float))
        rt = s.rewards.timestamps.to_numpy(float) if "timestamps" in s.rewards else np.array([])
        self.rewards = np.sort(rt)

        b = s.blocks
        self.block_start, self.block_end = b.start.to_numpy(), b.end.to_numpy()
        self.block_label = b.label.to_numpy()
        self.block_id = b.index.to_numpy()

        st = s.stim
        omitted = st.omitted.fillna(False).to_numpy(bool) if "omitted" in st else np.zeros(len(st), bool)
        self.on_t = st.start_time.to_numpy(float)[~omitted]
        self.off_t = st.end_time.to_numpy(float)[~omitted]
        self.on_change = (st.is_change.fillna(False).to_numpy(bool)[~omitted]
                          if "is_change" in st else np.zeros((~omitted).sum(), bool))
        self.om_t = st.start_time.to_numpy(float)[omitted]

        tr = s.trials
        self.trial_start = tr.start_time.to_numpy(float)
        self.trial_stop = tr.stop_time.to_numpy(float)
        outcome = np.full(len(tr), "other", dtype=object)
        for name in ("aborted", "correct_reject", "false_alarm", "miss", "hit"):
            if name in tr:
                outcome[tr[name].fillna(False).to_numpy(bool)] = name
        self.trial_outcome = outcome
        self.invalid = s.invalid_intervals()

    @staticmethod
    def _since(events: np.ndarray, t: np.ndarray) -> np.ndarray:
        i = np.searchsorted(events, t, side="right") - 1
        out = np.full(len(t), np.inf)
        ok = i >= 0
        out[ok] = t[ok] - events[i[ok]]
        return out

    @staticmethod
    def _until(events: np.ndarray, t: np.ndarray) -> np.ndarray:
        i = np.searchsorted(events, t, side="left")
        out = np.full(len(t), np.inf)
        ok = i < len(events)
        out[ok] = events[i[ok]] - t[ok]
        return out

    @staticmethod
    def _count(events: np.ndarray, t: np.ndarray, lo: float, hi: float) -> np.ndarray:
        return np.searchsorted(events, t + hi) - np.searchsorted(events, t + lo)

    def at(self, t: np.ndarray) -> pd.DataFrame:
        t = np.asarray(t, float)
        interp = lambda xt, xv, q: np.interp(q, xt, xv, left=np.nan, right=np.nan)  # noqa: E731
        run_now = interp(self.run_t, self.run_v, t)
        run_before = interp(self.run_t, self.run_v, t - 1.0)
        pupil = interp(self.eye_t, self.pupil_z, t)
        dpupil = interp(self.eye_t, self.pupil_dz, t)

        bi = np.searchsorted(self.block_start, t, side="right") - 1
        inside = (bi >= 0) & (t <= self.block_end[np.clip(bi, 0, None)])
        block = np.where(inside, self.block_label[np.clip(bi, 0, None)], "between")
        block_id = np.where(inside, self.block_id[np.clip(bi, 0, None)], -1)

        since_on = self._since(self.on_t, t)
        oi = np.searchsorted(self.on_t, t, side="right") - 1
        since_off = np.full(len(t), np.inf)
        ok = oi >= 0
        since_off[ok] = t[ok] - self.off_t[oi[ok]]
        last_is_change = np.where(ok, self.on_change[np.clip(oi, 0, None)], False)
        since_om = self._since(self.om_t, t)

        trigger = np.full(len(t), "spontaneous", dtype=object)
        trigger[(since_om >= 0.015) & (since_om < 0.75)] = "omission"
        trigger[(since_off >= 0.015) & (since_off < 0.12)] = "offset"
        trigger[(since_on >= 0.015) & (since_on < 0.12)] = "onset"
        trigger[(trigger == "onset") & last_is_change] = "change_onset"
        trigger[~np.isin(block, ["active", "passive", "gabor", "full_field_flash"])] = "no_stimulus"

        ti = np.searchsorted(self.trial_start, t, side="right") - 1
        in_trial = (ti >= 0) & (t < self.trial_stop[np.clip(ti, 0, None)]) & (block == "active")
        outcome = np.where(in_trial, self.trial_outcome[np.clip(ti, 0, None)], "none")

        invalid = np.zeros(len(t), bool)
        for a, b in self.invalid:
            invalid |= (t >= a) & (t <= b)

        return pd.DataFrame({
            "block": block, "block_id": block_id,
            "run_speed": run_now, "run_speed_1s_before": run_before,
            "running": run_now > 5.0,
            "pupil_z": pupil, "pupil_dz": dpupil,
            "since_onset": since_on, "since_offset": since_off, "since_omission": since_om,
            "trigger": trigger,
            "since_saccade": self._since(self.saccades, t), "until_saccade": self._until(self.saccades, t),
            "since_lick": self._since(self.licks, t), "until_lick": self._until(self.licks, t),
            "since_reward": self._since(self.rewards, t),
            "rewards_last_2min": self._count(self.rewards, t, -120.0, 0.0),
            "trial_outcome": outcome,
            "invalid": invalid,
        })
