"""Wall-clock time per stage from timings.jsonl -> results/run_times.csv.

Per-session records of a parallel stage overlap, so a stage's wall-clock time is the length of the
union of its record intervals; `cpu_like_s` sums the records (worker-seconds).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CREATED = datetime(2026, 12, 1, 17, 38, 24, tzinfo=timezone.utc)
PRICE = 0.14286

# report rows: (label, stage names in timings.jsonl)
ROWS = [
    ("Setup (environments)", ["setup"]),
    ("Download and extract (pipeline stage)", ["download_extract"]),
    ("  extraction incl. re-runs of 2 OOM-killed sessions", ["extract"]),
    ("  hash checks", ["hash"]),
    ("Detection: return maps", ["returnmap"]),
    ("Detection: thresholds", ["thresholds"]),
    ("Detection: events (two runs; the first was killed)", ["events"]),
    ("Detection checks (counts, QC, amplitude)", ["detect_checks"]),
    ("Clustering: fit sample", ["cluster_sample"]),
    ("Clustering: k-means (k = 2-10, stability)", ["cluster_kmeans"]),
    ("Clustering: GMM (BIC, stability)", ["cluster_gmm"]),
    ("Clustering: kNN graph + Leiden", ["cluster_leiden"]),
    ("Clustering: HDBSCAN", ["cluster_hdbscan"]),
    ("Clustering: autoencoder + latent GMM", ["cluster_autoencoder"]),
    ("Clustering: stability, cross-mouse kNN, agreement", ["cluster_stability"]),
    ("  cross-mouse refits per method: k-means", ["cluster_crossmouse|kmeans"]),
    ("  cross-mouse refits per method: GMM", ["cluster_crossmouse|gmm"]),
    ("  cross-mouse refits per method: Leiden", ["cluster_crossmouse|leiden"]),
    ("  cross-mouse refits per method: HDBSCAN", ["cluster_crossmouse|hdbscan"]),
    ("  cross-mouse refits per method: autoencoder", ["cluster_crossmouse|ae"]),
    ("Clustering: consensus taxonomy", ["cluster_consensus"]),
    ("Clustering: feature-set comparison", ["cluster_featureset"]),
    ("Synthetic validation", ["synthetic", "synthetic_real_types"]),
    ("Labelling all events (kNN) + behaviour tables", ["label_events"]),
    ("Per-burst table", ["burst_table"]),
    ("Behaviour statistics", ["behaviour"]),
    ("Summaries (all-event agreement, flagged sessions, block check)", ["summaries"]),
    ("Figures", ["figures"]),
    ("Report", ["report"]),
    ("Pull results to the laptop (slow home link)", ["pull_results"]),
    ("Teardown: droplet deleted", ["teardown"]),
]


def union_seconds(iv):
    iv = sorted(iv)
    tot, cur_s, cur_e = 0.0, None, None
    for s, e in iv:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += (cur_e - cur_s).total_seconds()
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += (cur_e - cur_s).total_seconds()
    return tot


def parse(t):
    return datetime.fromisoformat(t.replace("Z", "+00:00"))


def table():
    recs = [json.loads(line) for line in (ROOT / "timings.jsonl").read_text().splitlines() if line.strip()]
    df = pd.DataFrame(recs)
    df["s"], df["e"] = df.start.map(parse), df.end.map(parse)
    if "method" in df:  # per-method records of a stage get their own key
        m = df.method.notna()
        df.loc[m, "stage"] = df.loc[m, "stage"] + "|" + df.loc[m, "method"].astype(str)
    rows = []
    for label, stages in ROWS:
        sub = df[df.stage.isin(stages)]
        if not len(sub):
            continue
        rows.append(dict(stage=label, wall_s=union_seconds(list(zip(sub.s, sub.e))),
                         worker_s=float(sub.seconds.sum()), records=len(sub),
                         errors=int((sub.status != "ok").sum()), first_start=sub.s.min().strftime("%H:%M"),
                         last_end=sub.e.max().strftime("%H:%M")))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "run_times.csv", index=False)
    # final lifetime once the laptop has deleted the droplet (droplet/droplet_log.json), else up to now
    log = ROOT / "droplet" / "droplet_log.json"
    deleted = json.loads(log.read_text()).get("deleted_at") if log.exists() else None
    end = parse(deleted) if deleted else datetime.now(timezone.utc)
    hours = (end - CREATED).total_seconds() / 3600
    meta = dict(created=CREATED.isoformat(), now=end.isoformat(timespec="seconds"), elapsed_h=hours,
                cost_usd=hours * PRICE, price_per_h=PRICE, deleted=bool(deleted))
    (ROOT / "results" / "droplet_time.json").write_text(json.dumps(meta, indent=1))
    return out, meta


if __name__ == "__main__":
    t, m = table()
    print(t.to_string())
    print(m)
