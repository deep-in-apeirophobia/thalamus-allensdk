"""Synthetic-train validation of the detector and of every clustering method.

Synthetic units (Poisson or gamma-2 background with 1.5 ms dead time) switch between a shared
'active' state (tonic firing) and a 'quiet' state (rate x 0.3). Planted event types:

  lts_burst     quiet state, >= 100 ms silence before, 3-9 spikes, first ISI 1.6-2.8 ms,
                decelerating (each ISI x 1.05-1.25), amplitude x 0.93 per spike, post-silence
                >= 40 ms; one third are population-synchronous (+-3 ms jitter)
  lts_doublet   as above with 2 spikes
  tonic_burst   active state, 3-4 spikes at a constant 2-3 ms ISI inside ongoing tonic firing,
                no silence, no amplitude decrement
  tonic_chance  short ISIs that occur by chance in the background (not planted)

The real detector (detect.unit_events, detect.synchrony) runs on the trains. The real features
(features.py) feed (a) each method refitted on the synthetic events, scored by ARI against the
truth over its parameter grid, with the parameter its selection rule picks marked, and (b) the
real-data consensus kNN classifier, to show what each real type captures.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cluster as C  # noqa: E402
import features as F  # noqa: E402
from detect import synchrony, unit_events  # noqa: E402
from timing import log_timing  # noqa: E402

ROOT = HERE.parent
WORK, RESULTS = ROOT / "work", ROOT / "results"
N_UNITS, T_TOTAL, THR = 80, 1200.0, 0.004
TYPES = ["lts_burst", "lts_doublet", "tonic_burst", "tonic_chance"]


def states(rng):
    """Shared alternating states: active (mean 20 s) and quiet (mean 10 s)."""
    t, out, active = 0.0, [], True
    while t < T_TOTAL:
        d = rng.exponential(20.0 if active else 10.0)
        out.append((t, min(t + d, T_TOTAL), active))
        t += d
        active = not active
    return out


def background(rng, rate, kappa, epochs):
    spikes = []
    for a, b, active in epochs:
        r = rate if active else rate * 0.3
        n = int((b - a) * r * 1.5) + 20
        isi = rng.gamma(kappa, 1.0 / (kappa * r), n) + 0.0015
        t = a + np.cumsum(isi)
        spikes.append(t[t < b])
    return np.concatenate(spikes)


def plant(rng, kind, t0):
    if kind == "lts_burst" or kind == "lts_doublet":
        n = 2 if kind == "lts_doublet" else int(min(9, 3 + rng.poisson(1.2)))
        isi1, g = rng.uniform(1.6e-3, 2.8e-3), rng.uniform(1.05, 1.25)
        isi = isi1 * g ** np.arange(n - 1)
        amp = 0.93 ** np.arange(n) + rng.normal(0, 0.03, n)
        pre, post = 0.1 + rng.exponential(0.1), 0.04 + rng.exponential(0.06)
    else:
        n = int(rng.integers(3, 5))
        isi = rng.uniform(2.0e-3, 3.0e-3) + rng.normal(0, 1e-4, n - 1)
        amp = 1 + rng.normal(0, 0.03, n)
        pre, post = 0.004, 0.004
    t = t0 + np.r_[0, np.cumsum(isi)]
    return t, amp, pre, post


def make_trains(seed=0):
    rng = np.random.default_rng(seed)
    epochs = states(rng)
    quiet = [(a, b) for a, b, act in epochs if not act]
    active = [(a, b) for a, b, act in epochs if act]
    qlen = sum(b - a for a, b in quiet)

    def times_in(ivs, rate):
        out = []
        for a, b in ivs:
            k = rng.poisson(rate * (b - a))
            out.append(rng.uniform(a + 0.3, max(a + 0.3, b - 0.3), k))
        return np.sort(np.concatenate(out)) if out else np.array([])

    sync_times = times_in(quiet, 0.15)
    units = []
    for u in range(N_UNITS):
        rate = float(np.clip(rng.lognormal(np.log(12), 0.6), 2, 60))
        kappa = 1.0 if u % 2 == 0 else 2.0
        bg = background(rng, rate, kappa, epochs)
        planted = []
        for kind, ivs, r in (("lts_burst", quiet, 0.35), ("lts_doublet", quiet, 0.25), ("tonic_burst", active, 0.25)):
            for t0 in times_in(ivs, r):
                planted.append((kind, t0))
        for t0 in sync_times[rng.random(len(sync_times)) < 0.3]:
            planted.append(("lts_burst", t0 + rng.uniform(-0.003, 0.003)))
        planted.sort(key=lambda x: x[1])
        # drop planted events that would overlap each other's silence windows
        spikes, amps, labels, first_flags = [bg], [1 + rng.normal(0, 0.05, len(bg))], [np.full(len(bg), -1)], [np.zeros(len(bg), bool)]
        last_end, kept = -np.inf, []
        for kind, t0 in planted:
            t, amp, pre, post = plant(rng, kind, t0)
            if t0 - pre <= last_end:
                continue
            kept.append((kind, t, amp, pre, post))
            last_end = t[-1] + post
        # clear background spikes inside every planted event's silence window
        keep = np.ones(len(bg), bool)
        for kind, t, amp, pre, post in kept:
            keep &= ~((bg >= t[0] - pre) & (bg <= t[-1] + post))
        spikes, amps, labels, first_flags = [bg[keep]], [amps[0][keep]], [labels[0][keep]], [first_flags[0][keep]]
        for j, (kind, t, amp, pre, post) in enumerate(kept):
            spikes.append(t)
            amps.append(amp)
            labels.append(np.full(len(t), TYPES.index(kind)))
            first_flags.append(np.r_[True, np.zeros(len(t) - 1, bool)])
        t = np.concatenate(spikes)
        o = np.argsort(t)
        units.append(dict(unit=u, rate=rate, kappa=kappa, t=t[o], amp=np.concatenate(amps)[o],
                          lab=np.concatenate(labels)[o], first=np.concatenate(first_flags)[o],
                          planted=pd.DataFrame([dict(kind=k, t0=t_[0], n=len(t_)) for k, t_, *_ in kept])))
    return units, epochs, qlen


def detect_all(units):
    evs, planted = [], []
    for u in units:
        t, amp = u["t"], u["amp"]
        df, _ = unit_events(t, amp, THR, 0.0, T_TOTAL)
        first = np.searchsorted(t, df.t_start.to_numpy())
        lab = u["lab"][first]
        is_first = u["first"][first]
        df["truth"] = np.where((lab >= 0) & is_first, lab, TYPES.index("tonic_chance"))
        df["truth_partial"] = (lab >= 0) & ~is_first
        df["unit_id"] = u["unit"]
        evs.append(df)
        p = u["planted"].copy()
        p["unit"] = u["unit"]
        idx = np.searchsorted(df.t_start.to_numpy(), p.t0.to_numpy())
        idx = np.clip(idx, 0, len(df) - 1)
        hit = np.isclose(df.t_start.to_numpy()[idx], p.t0.to_numpy(), atol=1e-9)
        p["detected"] = hit
        p["n_detected"] = np.where(hit, df.n_spikes.to_numpy()[idx], 0)
        p["lts_label"] = np.where(hit, df.lts_classic.to_numpy()[idx], False)
        planted.append(p)
    ev = pd.concat(evs, ignore_index=True)
    ev["group"] = pd.Categorical(["SYN"] * len(ev))
    ev["qc"] = True
    ev = ev.join(synchrony(ev, {"SYN": N_UNITS}))
    return ev, pd.concat(planted, ignore_index=True)


def main():
    from sklearn.metrics import adjusted_rand_score as ari
    from sklearn.mixture import GaussianMixture
    with log_timing("synthetic"):
        units, epochs, qlen = make_trains()
        ev, planted = detect_all(units)
        ev = ev[~ev.pre_censored & ~ev.post_censored].reset_index(drop=True)
        # detector recall per planted type
        det = planted.groupby("kind").agg(n=("t0", "size"), detected=("detected", "mean"),
                                          exact_n=("n_detected", lambda x: np.nan),
                                          lts_label=("lts_label", "mean")).reset_index()
        det["exact_n"] = [np.mean(planted[planted.kind == k].n_detected == planted[planted.kind == k].n)
                          for k in det.kind]
        det["truncated"] = [np.mean((planted[planted.kind == k].n_detected > 0)
                                    & (planted[planted.kind == k].n_detected < planted[planted.kind == k].n))
                            for k in det.kind]
        chance = ev[ev.truth == TYPES.index("tonic_chance")]
        det = pd.concat([det, pd.DataFrame([dict(kind="tonic_chance", n=len(chance), detected=np.nan,
                                                 exact_n=np.nan, lts_label=chance.lts_classic.mean(),
                                                 truncated=np.nan)])])
        det.to_csv(RESULTS / "synthetic_detection.csv", index=False)
        print(det.to_string(), flush=True)
        comp = ev.truth.map(dict(enumerate(TYPES))).value_counts(normalize=True)
        print(comp, flush=True)

        X = F.compute(ev, ev.sync_thal.mean())
        X["log_n"] = F.dequantise_n(ev.n_spikes.to_numpy(), 0)
        rng = np.random.default_rng(0)
        pick = np.sort(rng.choice(len(ev), min(30000, len(ev)), replace=False))
        ev, X = ev.iloc[pick].reset_index(drop=True), X.iloc[pick].reset_index(drop=True)
        y = ev.truth.to_numpy()
        Z = ((X[C.CLU] - X[C.CLU].mean()) / X[C.CLU].std()).to_numpy(np.float32)
        x, m = F.sequence_input(ev)
        rows = []
        # subsets of units, the synthetic analogue of mouse subsets
        uids = ev.unit_id.unique()
        subs = [np.flatnonzero(ev.unit_id.isin(rng.choice(uids, int(0.8 * len(uids)), replace=False)))
                for _ in range(4)]
        for k in range(2, 9):
            yk, _ = C.run_kmeans(Z, k)
            st = np.mean([ari(yk, C.run_kmeans(Z[s_], k, seed=i + 1, n_init=2)[1].predict(Z)) for i, s_ in enumerate(subs)])
            rows.append(dict(method="kmeans", param=k, ari_truth=ari(y, yk), stability=st))
        bic = []
        for k in range(1, 9):
            yk, g = C.run_gmm(Z, k, n_init=1)
            bic.append(g.bic(Z))
            rows.append(dict(method="gmm", param=k, ari_truth=ari(y, yk), bic=bic[-1]))
        g = C.knn_graph(Z, 15)
        for r in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
            yk, _ = C.run_leiden(g, r)
            st = []
            for i, s_ in enumerate(subs[:3]):
                yb, _ = C.run_leiden(C.knn_graph(Z[s_], 15), r, seed=i + 1)
                st.append(ari(yk, C.knn_transfer(Z[s_], yb, Z)))
            sizes = np.bincount(yk) / len(yk)
            rows.append(dict(method="leiden", param=r, ari_truth=ari(y, yk), stability=np.mean(st),
                             n_clusters=int(yk.max() + 1), n_clusters_1pct=int((sizes >= 0.01).sum())))
        for mcs in (100, 300, 1000):
            for ms in (5, 15):
                yk, _, _ = C.run_hdbscan(Z, mcs, ms, n_fit=len(Z))
                ok = yk >= 0
                rows.append(dict(method="hdbscan", param=f"{mcs}|{ms}", ari_truth=ari(y, yk),
                                 n_clusters=int(yk.max() + 1), noise_frac=float(1 - ok.mean()),
                                 ari_truth_nonnoise=ari(y[ok], yk[ok]) if ok.sum() > 1 else np.nan))
        ae = C.AE(x.shape[1], latent=3).fit(x, m)
        Lt = ae.encode(x, m)
        Lt = (Lt - Lt.mean(0)) / Lt.std(0)
        for k in range(1, 9):
            gk = GaussianMixture(k, covariance_type="full", random_state=0, reg_covar=1e-3).fit(Lt)
            rows.append(dict(method="ae", param=k, ari_truth=ari(y, gk.predict(Lt)), bic=gk.bic(Lt)))
        res = pd.DataFrame(rows)
        # mark what each selection rule would choose
        res["chosen"] = False
        for meth in ("kmeans", "leiden"):
            t = res[res.method == meth]
            if meth == "leiden":
                t = t[t.n_clusters_1pct >= 2]
            best = t.stability.max()
            ch = t[t.stability >= best - 0.01].param.min()
            res.loc[(res.method == meth) & (res.param == ch), "chosen"] = True
        for meth in ("gmm", "ae"):
            t = res[res.method == meth]
            ch = C.bic_elbow(t.param.tolist(), t.bic.tolist())
            res.loc[(res.method == meth) & (res.param == ch), "chosen"] = True
        h = res[(res.method == "hdbscan") & (res.n_clusters >= 2)]
        ch = h.sort_values("noise_frac").param.iloc[0] if len(h) else "100|5"
        res.loc[(res.method == "hdbscan") & (res.param == ch), "chosen"] = True
        res.to_csv(RESULTS / "synthetic_methods.csv", index=False)
        print(res.to_string(), flush=True)

        ev[["truth", "n_spikes", "isi_1", "pre_silence_ms", "post_silence_ms", "lts_classic", "sync_thal"]].assign(
            **{c: X[c] for c in F.FEATURES}).to_parquet(WORK / "synthetic_events.parquet")


def real_types():
    """The real-data consensus kNN classifier (real scaling) applied to the synthetic events."""
    with log_timing("synthetic_real_types"):
        ev = pd.read_parquet(WORK / "synthetic_events.parquet")
        with open(WORK / "cluster" / "consensus.pkl", "rb") as f:
            M = pickle.load(f)
        Zr = ((ev[M["features"]] - M["mu"][M["features"]]) / M["sd"][M["features"]]).to_numpy(np.float32)
        ev["real_type"] = M["knn"].predict(Zr)
        ct = pd.crosstab(ev.truth.map(dict(enumerate(TYPES))), ev.real_type, normalize="index")
        ct.to_csv(RESULTS / "synthetic_real_types.csv")
        print(ct.round(3).to_string(), flush=True)


if __name__ == "__main__":
    real_types() if sys.argv[1:] == ["real"] else main()
