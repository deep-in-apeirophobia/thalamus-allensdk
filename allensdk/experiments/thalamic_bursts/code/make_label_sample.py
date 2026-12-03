"""Training sample for re-labelling events on a new droplet (runs locally).

The first droplet's fitted labeller (15-NN on the consensus fit sample) was deleted with it. The
per-burst table keeps every event's type, so a new 15-NN trained on a sample of that table
reproduces the labelling. The sample is stratified by session x region and drawn with probability
proportional to `weight` (plain tonic doublets were thinned to 10% with weight 10), so that it
matches the composition of the original fit sample.

Usage: python make_label_sample.py <bursts_table.parquet> <out.parquet> [per_stratum]
"""

import sys

import numpy as np
import pandas as pd

COLS = ["session", "unit_id", "group", "t_start", "type", "weight", "n_spikes", "isi_1", "isi_last",
        "pre_silence_ms", "post_silence_ms", "prev_event_ms", "rate_before_hz"]


def main() -> None:
    src, out = sys.argv[1], sys.argv[2]
    per = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
    rng = np.random.default_rng(0)
    df = pd.read_parquet(src, columns=COLS)
    parts = []
    for _, g in df.groupby(["session", "group"], sort=False):
        p = g.weight.to_numpy(float)
        k = min(per, len(g))
        idx = rng.choice(len(g), size=k, replace=False, p=p / p.sum())
        parts.append(g.iloc[idx])
    s = pd.concat(parts, ignore_index=True)
    s["group"] = s.group.astype("category")
    s.to_parquet(out, compression="zstd")
    print(len(s), "rows;", s.type.value_counts(normalize=True).sort_index().round(3).to_dict())


if __name__ == "__main__":
    main()
