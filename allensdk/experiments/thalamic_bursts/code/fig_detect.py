"""Detection figures, drawn from the tables that detect_checks.py writes.

    python fig_detect.py     figs/fig01..fig05 (return maps, ISI density, counts, QC, amplitude)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from detect import CLASSIC_SILENCE, LOG_EDGES  # noqa: E402
import matplotlib  # noqa: E402
from style import GRAY, LS, RESULTS, THAL, WORK, color, plt, save  # noqa: E402

RNG = np.random.default_rng(0)
SEL = pd.read_csv(RESULTS / "sessions_selected.csv").set_index("ecephys_session_id")
FLAGGED = set(SEL.index[SEL.thalamus_histology_flag.astype(bool)])
TICKS = [-3, -2, -1, 0, 1]
TICKLAB = ["1", "10", "100", "1 s", "10 s"]


def boot_ci(x, n=2000):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    b = RNG.choice(x, (n, len(x))).mean(1)
    return np.percentile(b, [2.5, 97.5])


def fig_return_maps(thr):
    with np.load(WORK / "returnmaps_pooled.npz") as z:
        pooled = {g: z[f"qc|group:{g}"].astype(float) for g in THAL}
    fig, axs = plt.subplots(1, 5, figsize=(13.5, 3.1), sharey=True, constrained_layout=True)
    for ax, g in zip(axs, THAL):
        h = pooled[g]
        # P(following ISI | preceding ISI): each column sums to 1 so the rare long-silence column shows
        col = h.sum(axis=1, keepdims=True)
        p = np.where(col > 50, h / np.maximum(col, 1), np.nan)
        im = ax.pcolormesh(LOG_EDGES, LOG_EDGES, p.T, cmap="Blues", rasterized=True,
                           norm=matplotlib.colors.LogNorm(vmin=1e-3, vmax=0.08))
        t = np.log10(thr[g]["threshold_s"])
        ax.axhline(t, color=color(g), lw=1.6)
        ax.axvline(np.log10(CLASSIC_SILENCE), color=GRAY, lw=1, ls=":")
        ax.set_xticks(TICKS, TICKLAB)
        ax.set_yticks(TICKS, TICKLAB)
        ax.set_xlim(-3.3, 1.3), ax.set_ylim(-3.3, 1.3)
        ax.set_title(f"{g}  ({thr[g]['threshold_s'] * 1e3:.1f} ms)")
        ax.grid(False)
    axs[0].set_ylabel("following ISI (ms)")
    fig.supxlabel("preceding ISI (ms)", fontsize=9)
    cb = fig.colorbar(im, ax=axs, shrink=0.85, pad=0.01)
    cb.set_label("P(following | preceding)\nper log bin")
    fig.suptitle("Return maps: after ≥100 ms of silence (right of dotted line) a band of 2–5 ms ISIs marks LTS bursts; "
                 "bursts continue along the 1.5–5 ms diagonal. Solid line: intraburst threshold.", fontsize=9.5)
    save(fig, "fig01_return_maps")


def fig_isi_density(thr, tab):
    with np.load(WORK / "returnmaps_pooled.npz") as z:
        pooled = {g: z[f"qc|group:{g}"] for g in THAL}
    c = (LOG_EDGES[:-1] + LOG_EDGES[1:]) / 2
    width_ms = np.diff(10 ** LOG_EDGES) * 1e3
    ms = 10 ** c * 1e3
    fig, axs = plt.subplots(1, 5, figsize=(13.5, 2.9), constrained_layout=True)
    for ax, g in zip(axs, THAL):
        cnt = pooled[g][c >= np.log10(CLASSIC_SILENCE)].sum(axis=0).astype(float)
        dens = cnt / width_ms
        dens = dens / dens.sum()
        sel = (ms >= 0.5) & (ms <= 100)
        ax.plot(ms[sel], dens[sel], color=color(g), ls=LS[g])
        bg = np.median(dens[(ms >= 15) & (ms <= 40)])
        ax.axhline(bg, color=GRAY, lw=1, ls=":")
        r = tab.set_index("group").loc[g]
        thr_ms = thr[g]["threshold_s"] * 1e3
        ax.axvline(thr_ms, color="k", lw=1)
        if thr[g]["method"] == "half_height":
            pk = thr[g]["peak"] / cnt.sum() * 0 + dens[sel].max()
            ax.axhline(bg + 0.5 * (pk - bg), color="k", lw=0.8, ls="--", xmax=0.6)
            ax.set_title(f"{g}: {thr_ms:.1f} ms (95% CI {r.boot_lo:.1f}–{r.boot_hi:.1f})")
        else:
            ax.set_title(f"{g}: {thr_ms:.1f} ms default (peak < 1.5× floor)")
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
        ax.set_ylim(0, None)
    axs[0].set_ylabel("density per ms (normalised)")
    fig.supxlabel("first ISI after ≥100 ms of silence (ms)", fontsize=9)
    fig.suptitle("Post-silence ISIs peak at 2.5–3.5 ms over a flat tonic floor (dotted); the threshold (vertical) "
                 "is the half-height crossing (dashed). CI: bootstrap over sessions.", fontsize=9.5)
    save(fig, "fig02_isi_density")


def fig_counts():
    per = pd.read_csv(RESULTS / "counts_per_session_region.csv")
    tab = pd.read_csv(RESULTS / "counts_per_region.csv")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.0), constrained_layout=True)
    for ax, m, lab in zip(axs, ("rate_hz", "event_rate_hz", "lts_rate_hz"),
                          ("firing rate (spikes/s)", "candidate events per s", "LTS (classic) events per s")):
        for i, g in enumerate(THAL):
            sub = per[per.group == g]
            jit = RNG.uniform(-0.18, 0.18, len(sub))
            ax.scatter(i + jit, sub[m], s=7, color=color(g), alpha=0.45, lw=0)
            r = tab[tab.group == g].iloc[0]
            ax.errorbar(i + 0.32, r[m], yerr=[[r[m] - r[m + "_lo"]], [r[m + "_hi"] - r[m]]], fmt="o",
                        color="k", ms=4, capsize=2, lw=1.2)
        ax.set_xticks(range(5), THAL, rotation=20)
        ax.set_yscale("log")
        ax.set_ylabel(lab + "\nper QC unit, session mean")
    axs[0].set_title("Firing rates are similar across nuclei")
    axs[1].set_title("Candidate events: 0.3–0.65 per unit-second")
    axs[2].set_title("LTS events: 0.04–0.08 per unit-second")
    save(fig, "fig03_counts")


def fig_qc():
    pr = pd.read_csv(RESULTS / "qc_vs_fail_paired.csv")
    st = pd.read_csv(RESULTS / "qc_vs_fail_stats.csv")
    crit = pd.read_csv(RESULTS / "qc_criterion_correlation.csv")
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.3), constrained_layout=True)
    for ax, m, lab in zip(axs[:2], ("rate_hz", "lts_spike_fraction"), ("firing rate", "LTS spike fraction")):
        for i, g in enumerate(THAL):
            r = st[(st.group == g) & (st.measure == m)]
            if not len(r):
                continue
            r = r.iloc[0]
            ax.errorbar(i, r.ratio_fail_over_qc, yerr=[[r.ratio_fail_over_qc - r.lo], [r.hi - r.ratio_fail_over_qc]],
                        fmt="o", color=color(g), capsize=3, ms=6, lw=1.5)
            ax.text(i + 0.12, r.ratio_fail_over_qc, f"n={int(r.n_pairs)}", fontsize=7, va="center", color=GRAY)
        ax.axhline(1, color=GRAY, lw=1)
        ax.set_yscale("log")
        tk = [0.3, 0.4, 0.5, 0.7, 1.0] if m == "rate_hz" else [0.8, 1, 1.5, 2, 3, 4]
        ax.set_yticks(tk, [f"{t:g}" for t in tk])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks(range(5), THAL, rotation=20)
        ax.set_ylabel(f"{lab}: failing / passing units\n(geometric mean over sessions, 95% CI)")
    axs[0].set_title("Units failing QC fire at about half the rate")
    axs[1].set_title("…but put 1.1–3.3× more spikes into LTS bursts")
    ax = axs[2]
    y = np.arange(len(crit))
    ax.barh(y, crit.mean_rho, xerr=[crit.mean_rho - crit.lo, crit.hi - crit.mean_rho], color=GRAY, capsize=3)
    ax.set_yticks(y, crit.metric)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Spearman ρ with LTS spike fraction\n(mean over session × region, 95% CI)")
    ax.set_title("ISI violations track burstiness most")
    save(fig, "fig04_qc_vs_fail")


def fig_amplitude():
    amp = pd.read_csv(RESULTS / "amp_by_position_session.csv")
    amp = amp[~amp.session.isin(FLAGGED)]
    rows = []
    for (g, nc, lts, pos), sub in amp[amp.pos < 99].groupby(["group", "nclass", "lts", "pos"]):
        lo, hi = boot_ci(sub.amp_median)
        flo, fhi = boot_ci(sub.near_floor * 100)
        rows.append(dict(group=g, nclass=nc, lts=lts, pos=pos, n_sessions=len(sub), amp=sub.amp_median.mean(),
                         amp_lo=lo, amp_hi=hi, near_pct=sub.near_floor.mean() * 100, near_lo=flo, near_hi=fhi))
    summ = pd.DataFrame(rows)
    summ.to_csv(RESULTS / "amp_by_position.csv", index=False)
    floor = pd.read_parquet(RESULTS / "unit_amp_floor.parquet").floor_p1.median()
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.3), constrained_layout=True)
    for g in THAL:
        sub = summ[(summ.group == g) & (summ.nclass == 5) & summ.lts]
        if not len(sub):
            continue
        x = sub.pos + (THAL.index(g) - 2) * 0.05
        axs[0].errorbar(x, sub.amp, yerr=[sub.amp - sub.amp_lo, sub.amp_hi - sub.amp], color=color(g), ls=LS[g],
                        marker="o", ms=3, capsize=2, label=g)
        axs[1].errorbar(x, sub.near_pct, yerr=[sub.near_pct - sub.near_lo, sub.near_hi - sub.near_pct],
                        color=color(g), ls=LS[g], marker="o", ms=3, capsize=2)
        d = summ[(summ.group == g) & (summ.nclass == 2) & ~summ.lts]
        axs[0].plot(d.pos, d.amp, color=color(g), lw=0.8, alpha=0.5, ls=":")
    axs[0].axhline(1, color=GRAY, lw=0.8)
    axs[0].axhline(floor, color=GRAY, lw=1, ls="--")
    axs[0].text(4.6, floor + 0.01, f"median unit floor\n(1st percentile) {floor:.2f}", fontsize=7.5, color=GRAY,
                ha="right", va="bottom")
    axs[0].set_ylim(floor - 0.03, 1.06)
    axs[0].set_xlabel("spike position in 5-spike LTS burst")
    axs[0].set_ylabel("amplitude / unit median outside events")
    axs[0].set_title("Amplitude drops 4–10% after the first spike\n(dotted: tonic doublets, no pre-silence)")
    axs[0].legend(ncol=2, fontsize=7, loc="lower left")
    axs[1].set_xlabel("spike position in 5-spike LTS burst")
    axs[1].set_ylabel("% spikes within 10% of the unit floor")
    axs[1].set_title("Later spikes sit closer to the detection floor")
    for ax in axs:
        ax.set_xticks(range(1, 6))
    save(fig, "fig05_amplitude_decrement")
    return summ


def main():
    thr = json.loads((RESULTS / "thresholds.json").read_text())
    tab = pd.read_csv(RESULTS / "thresholds_check.csv")
    fig_return_maps(thr)
    fig_isi_density(thr, tab)
    fig_counts()
    fig_qc()
    fig_amplitude()


if __name__ == "__main__":
    main()
