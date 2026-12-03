"""Atlas figures drawn from the per-burst table (runs locally).

    python fig_atlas_table.py <bursts_table.parquet>

atlas_isi_ladder   intraburst ISI by position for each multi-spike type
atlas_type_maps    where each type lives: pre-silence vs prior firing, pre-silence vs first ISI
atlas_embedding    t-SNE of the 7 clustering features, coloured by type, running speed and pupil
Tables behind each figure go to results/atlas/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from atlas_style import (DIVERGING, MUTED, REF, RESULTS, SEQUENTIAL, TYPE_COLOR, TYPE_ORDER, label, plt,  # noqa: E402
                         save, type_ramp)

OUT = RESULTS / "atlas"
COLS = ["session", "group", "type", "weight", "n_spikes", "isi_1", "isi_2", "isi_last", "pre_silence_ms",
        "post_silence_ms", "prev_event_ms", "rate_before_hz", "run_speed", "pupil_z"]


def load_sample(path: str, frac: float = 0.03, seed: int = 0) -> pd.DataFrame:
    """Row-group-wise random sample, so the 1.3 GB table never sits in memory at once."""
    rng = np.random.default_rng(seed)
    f = pq.ParquetFile(path)
    parts = []
    for i in range(f.num_row_groups):
        d = f.read_row_group(i, columns=COLS).to_pandas()
        parts.append(d[rng.random(len(d)) < frac])
    s = pd.concat(parts, ignore_index=True)
    flagged = set(pd.read_csv(RESULTS / "sessions_selected.csv").query("thalamus_histology_flag").ecephys_session_id)
    return s[~s.session.isin(flagged)].reset_index(drop=True)


def wquant(x: np.ndarray, w: np.ndarray, q) -> np.ndarray:
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return np.interp(q, c, x[o])


def isi_ladder(s: pd.DataFrame) -> None:
    rows = []
    for ty in TYPE_ORDER:
        d = s[(s.type == ty) & (s.n_spikes >= 4)]
        if len(d) < 50:
            continue
        for pos, col in ((1, "isi_1"), (2, "isi_2"), (3, "isi_last")):
            q = wquant(d[col].to_numpy(float), d.weight.to_numpy(float), [0.25, 0.5, 0.75])
            rows.append(dict(type=ty, position=pos, q25=q[0], median=q[1], q75=q[2], n=len(d)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "isi_ladder.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ends = []
    for ty, g in t.groupby("type"):
        ax.fill_between(g.position, g.q25, g.q75, color=TYPE_COLOR[ty], alpha=0.10, lw=0)
        ax.plot(g.position, g["median"], "-o", color=TYPE_COLOR[ty], ms=5, lw=2)
        ends.append([g["median"].iloc[-1], ty])
    ends.sort()
    for k in range(1, len(ends)):  # spread end labels so they never overlap
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.16)
    for y, ty in ends:
        ax.text(3.1, y, label(ty), color=TYPE_COLOR[ty], va="center", fontsize=8)
    ax.set_xticks([1, 2, 3], ["first ISI", "second ISI", "last ISI"])
    ax.set_xlim(0.85, 4.3)
    ax.set_ylabel("intraburst ISI (ms)")
    ax.set_title("Bursts with ≥4 spikes: T3 lengthens its ISIs, LTS bursts (T5) stay near 3 ms,\n"
                 "tonic runs (T4, T6) shorten them (median, interquartile range)", loc="left")
    save(fig, "atlas_isi_ladder")


def hist2(x, y, w, xe, ye):
    h, _, _ = np.histogram2d(x, y, [xe, ye], weights=w)
    return h / max(h.sum(), 1)


def type_maps(s: pd.DataFrame) -> None:
    lpre = np.log10(np.clip(s.pre_silence_ms, 0.5, 3e4))
    lrate = np.log10(1 + s.rate_before_hz)
    lisi = np.log10(np.clip(s.isi_1, 0.3, 10))
    xe = np.linspace(0.3, 4.3, 61)
    ye1, ye2 = np.linspace(0, 2.3, 47), np.linspace(np.log10(0.8), 1.0, 41)
    fig, axs = plt.subplots(2, 7, figsize=(15, 4.6), sharex=True, sharey="row")
    rows = []
    for j, ty in enumerate(TYPE_ORDER):
        m = (s.type == ty).to_numpy()
        w = s.weight.to_numpy(float)[m]
        for i, (y, ye) in enumerate(((lrate, ye1), (lisi, ye2))):
            h = hist2(lpre[m], y[m], w, xe, ye)
            ax = axs[i, j]
            ax.imshow(h.T, origin="lower", aspect="auto", extent=[xe[0], xe[-1], ye[0], ye[-1]],
                      cmap=type_ramp(ty), vmin=0, vmax=np.percentile(h[h > 0], 99) if (h > 0).any() else 1,
                      interpolation="nearest")
            ax.axvline(2, color=REF, lw=0.9, ls="--")
            ax.grid(False)
        axs[0, j].set_title(label(ty).replace(" ", "\n", 1), fontsize=8.5, color=TYPE_COLOR[ty])
        rows.append(dict(type=ty, n=int(m.sum()), weighted_n=float(w.sum()),
                         median_pre_ms=float(10 ** wquant(lpre[m].to_numpy(), w, 0.5)),
                         median_prior_spikes=float(10 ** wquant(lrate[m].to_numpy(), w, 0.5) - 1),
                         median_isi1_ms=float(10 ** wquant(lisi[m].to_numpy(), w, 0.5))))
    for ax in axs[1]:
        ax.set_xticks([1, 2, 3, 4], ["10", "100", "1k", "10k"])
        ax.set_xlabel("silence before (ms)")
    axs[0, 0].set_yticks(np.log10([1, 2, 6, 21, 101]), ["0", "1", "5", "20", "100"])
    axs[0, 0].set_ylabel("spikes in the prior 1 s")
    axs[1, 0].set_yticks(np.log10([1, 2, 4, 8]), ["1", "2", "4", "8"])
    axs[1, 0].set_ylabel("first ISI (ms)")
    fig.suptitle("Where each type lives. Post-silence types (T5, T2) start after ≥100 ms of silence (dashed) with "
                 "almost no prior firing; tonic types start out of ongoing firing", x=0.01, ha="left", y=1.03)
    pd.DataFrame(rows).to_csv(OUT / "type_maps.csv", index=False)
    save(fig, "atlas_type_maps")


def embedding(s: pd.DataFrame) -> None:
    from sklearn.manifold import TSNE
    rng = np.random.default_rng(1)
    parts = [g.iloc[rng.choice(len(g), min(2500, len(g)), replace=False)] for _, g in s.groupby("type")]
    d = pd.concat(parts, ignore_index=True)
    n = d.n_spikes.to_numpy(float) + rng.uniform(-0.5, 0.5, len(d))
    isi1 = np.clip(d.isi_1.to_numpy(float), 0.2, None)
    X = np.c_[np.log10(n), np.log10(isi1), np.log10(np.clip(d.isi_last.to_numpy(float), 0.2, None) / isi1),
              np.log10(np.clip(d.pre_silence_ms, 0.2, 1e5)), np.log10(np.clip(d.post_silence_ms, 0.2, 1e5)),
              np.log10(np.clip(d.prev_event_ms, 0.2, 1e5)), np.log10(1 + d.rate_before_hz)]
    X = (X - X.mean(0)) / X.std(0)
    Y = TSNE(n_components=2, perplexity=50, init="pca", random_state=0).fit_transform(X)
    d["x"], d["y"] = Y[:, 0], Y[:, 1]
    # neighbourhood summaries: share of bursts at rest and mean pupil among each point's 100 neighbours
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=100).fit(Y)
    idx = nn.kneighbors(Y, return_distance=False)
    rest = (d.run_speed.to_numpy(float) < 5).astype(float)
    pup = d.pupil_z.to_numpy(float)
    d["rest_share"] = rest[idx].mean(1)
    d["pupil_nbr"] = np.nanmean(pup[idx], 1)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.6))
    o = rng.permutation(len(d))
    axs[0].scatter(d.x.iloc[o], d.y.iloc[o], s=2.5, c=[TYPE_COLOR[t] for t in d.type.iloc[o]], lw=0, alpha=0.7)
    for ty in TYPE_ORDER:
        g = d[d.type == ty]
        axs[0].text(g.x.median(), g.y.median(), f"T{ty}", fontsize=10, weight="bold", color="#0b0b0b",
                    ha="center", va="center", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    axs[0].set_title("Burst type (2,500 events per type)", loc="left")
    sc = axs[1].scatter(d.x, d.y, s=2.5, c=100 * d.rest_share, cmap=SEQUENTIAL, lw=0,
                        vmin=0, vmax=np.percentile(100 * d.rest_share, 99))
    fig.colorbar(sc, ax=axs[1], shrink=0.7, label="bursts at rest among 100 neighbours (%)")
    axs[1].set_title("Share of bursts that occurred at rest (<5 cm/s)", loc="left")
    sc = axs[2].scatter(d.x, d.y, s=2.5, c=d.pupil_nbr, cmap=DIVERGING, vmin=-0.6, vmax=0.6, lw=0)
    fig.colorbar(sc, ax=axs[2], shrink=0.7, label="mean pupil size of 100 neighbours (z)")
    axs[2].set_title("Pupil size at the burst", loc="left")
    d.groupby("type").agg(rest_share=("run_speed", lambda v: float((v < 5).mean())),
                          pupil_z=("pupil_z", "mean")).to_csv(OUT / "embedding_by_type.csv")
    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_xlabel("t-SNE 1")
    axs[0].set_ylabel("t-SNE 2")
    d[["type", "group", "n_spikes", "pre_silence_ms", "run_speed", "pupil_z", "x", "y", "rest_share",
       "pupil_nbr"]].to_csv(OUT / "embedding.csv", index=False)
    from atlas_style import type_legend
    type_legend(fig, y=0.0)
    fig.suptitle("One continuum, seven regions. LTS bursts (T5) sit at one edge, where more bursts occurred at rest "
                 "(22% vs 16-20% for other types) and pupils were smaller", x=0.01, ha="left", y=1.02)
    save(fig, "atlas_embedding")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s = load_sample(sys.argv[1])
    print(len(s), "sampled events", flush=True)
    isi_ladder(s)
    type_maps(s)
    embedding(s)


if __name__ == "__main__":
    main()
