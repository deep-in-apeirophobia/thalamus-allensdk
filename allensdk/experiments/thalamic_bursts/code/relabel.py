"""Re-label every valid QC event with the 7 consensus types on the follow-up droplet.

The first droplet's fitted 15-NN labeller was deleted with that droplet. This script rebuilds it
from `input/label_sample.parquet` (make_label_sample.py: 440k events from the per-burst table,
stratified by session x region, with their consensus type), using the same 7 clustering features
and the same z-scoring as label_events.py. 80% of the sample trains the classifier; the other 20%
measures agreement with the original labels (results/relabel_check.json).

Writes work/labels/<sid>.parquet: one row per valid QC event with its type and context columns.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402
from timing import log_timing  # noqa: E402

ROOT = HERE.parent
WORK = Path(os.environ.get("BURST_WORK", ROOT / "work"))
RESULTS = Path(os.environ.get("BURST_RESULTS", ROOT / "results"))
N_PROC = int(os.environ.get("N_PROC", "3"))
CLU = F.CLUSTER_FEATURES
KEEP = ["unit_id", "group", "nucleus", "t_start", "t_end", "n_spikes", "isi_1", "pre_silence_ms",
        "post_silence_ms", "sync_thal", "lts_classic", "block", "block_id", "trigger", "running",
        "run_speed", "pupil_z", "since_onset", "since_saccade", "since_lick", "trial_outcome",
        "rewards_last_2min"]
_M: dict = {}


def feats(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """The 7 clustering features, as in features.compute, with log_n dequantised as in label_events."""
    isi1 = np.clip(df.isi_1.to_numpy(float), 0.2, None)
    isil = np.clip(df.isi_last.to_numpy(float), 0.2, None)
    return pd.DataFrame({
        "log_n": F.dequantise_n(df.n_spikes.to_numpy(), seed),
        "log_isi1": np.log10(isi1),
        "isi_prog": np.log10(isil / isi1),
        "log_pre": np.log10(np.clip(df.pre_silence_ms.to_numpy(float), 0.2, 1e5)),
        "log_post": np.log10(np.clip(df.post_silence_ms.to_numpy(float), 0.2, 1e5)),
        "log_ibi": np.log10(np.clip(df.prev_event_ms.to_numpy(float), 0.2, 1e5)),
        "log_rate": np.log10(1 + df.rate_before_hz.to_numpy(float)),
    }, index=df.index)[CLU]


def build() -> dict:
    s = pd.read_parquet(ROOT / "input" / "label_sample.parquet")
    rng = np.random.default_rng(1)
    test = rng.random(len(s)) < 0.2
    X = feats(s, 0)
    tr = X[~test]
    mu, sd = tr.mean(), tr.std()
    Z = ((X - mu) / sd).to_numpy(np.float32)
    y = s.type[test].to_numpy()
    # The original propagation used a 15-NN; it is too slow for 52 M events on this droplet (one session
    # took > 17 min). A gradient-boosted tree is fitted on the same sample and used instead when its
    # held-out agreement with the original labels is within 1 point of the 15-NN's.
    knn = KNeighborsClassifier(n_neighbors=15, algorithm="kd_tree", n_jobs=8).fit(Z[~test], s.type[~test])
    sub = np.flatnonzero(test)[:20000]
    acc_knn = float((knn.predict(Z[sub]) == s.type.to_numpy()[sub]).mean())
    hgb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1, max_leaf_nodes=63,
                                         early_stopping=True, random_state=0).fit(Z[~test], s.type[~test])
    pred = hgb.predict(Z[test])
    acc_hgb = float((pred == y).mean())
    use = "hgb" if acc_hgb >= acc_knn - 0.01 else "knn"
    model = hgb if use == "hgb" else knn
    if use == "knn":
        pred = knn.predict(Z[test])
    conf = pd.crosstab(pd.Series(y, name="original"), pd.Series(pred, name="relabelled"), normalize="index")
    check = dict(n_train=int((~test).sum()), n_test=int(test.sum()), accuracy=float((pred == y).mean()),
                 accuracy_knn15_on_20k=acc_knn, accuracy_hgb=acc_hgb, model_used=use,
                 per_type_recall={int(k): float(conf.loc[k, k]) if k in conf.columns else 0.0 for k in conf.index})
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "relabel_check.json").write_text(json.dumps(check, indent=1))
    conf.to_csv(RESULTS / "relabel_confusion.csv")
    print(json.dumps(check), flush=True)
    return dict(knn=model, mu=mu, sd=sd)


def label(sid: int) -> int:
    M = _M
    cols = list(dict.fromkeys(F.KEY_COLS + KEEP + ["isi_last", "prev_event_ms", "rate_before_hz"]))
    ev = pd.read_parquet(WORK / "events" / f"{sid}.parquet", columns=cols)
    ev = ev[F.valid_mask(ev)].reset_index(drop=True)
    Z = ((feats(ev, sid) - M["mu"]) / M["sd"]).to_numpy(np.float32)
    ev["type"] = M["knn"].predict(Z).astype(np.int8)
    out = ev[["session", "mouse"] + KEEP + ["type"]].copy()
    out["group"] = out.group.astype(str)
    for c in out.columns:
        if out[c].dtype == np.float64 and c not in ("t_start", "t_end"):
            out[c] = out[c].astype(np.float32)
    (WORK / "labels").mkdir(parents=True, exist_ok=True)
    out.to_parquet(WORK / "labels" / f"{sid}.parquet", compression="zstd")
    return len(out)


def _run(sid):
    with log_timing("relabel_session", session=sid, run="probe"):
        return sid, label(sid)


def main() -> None:
    # Sequential on purpose: forking pool workers after the tree model has started OpenMP threads
    # killed the first pilot silently. Prediction is fast, so one process is enough.
    with log_timing("relabel_build", run="probe"):
        _M.update(build())
    sids = sorted(int(p.stem) for p in (WORK / "events").glob("*.parquet"))
    if os.environ.get("SKIP_EXISTING"):
        sids = [s for s in sids if not (WORK / "labels" / f"{s}.parquet").exists()]
    for sid in sids:
        _, n = _run(sid)
        print("labelled", sid, n, flush=True)


if __name__ == "__main__":
    main()
