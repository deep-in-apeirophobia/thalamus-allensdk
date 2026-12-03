"""Behaviour figures from the tables behaviour.py writes.

    python fig_behaviour.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fig_cluster import type_names  # noqa: E402
from style import GRAY, LS, RESULTS, THAL, TYPE_COLORS, color, plt, save  # noqa: E402

ALL = "all_thal"


def types():
    t = pd.read_csv(RESULTS / "rates_running.csv")
    return sorted(int(x) for x in t.type.astype(str).unique() if x != "all")


def tl(k, names):
    return f"T{k} {names.get(k, '')}".strip()


def forest(ax, tests, family, names, ylabel, filt=None, regions=True):
    t = tests[tests.family == family]
    if filt is not None:
        t = t[filt(t)]
    K = types()
    groups = ([ALL] + THAL) if regions else [ALL]
    off = np.linspace(-0.3, 0.3, len(groups))
    for gi, g in enumerate(groups):
        for k in K:
            r = t[(t.group == g) & (t.type.astype(str) == str(k))]
            if not len(r):
                continue
            r = r.iloc[0]
            c = "k" if g == ALL else color(g)
            sig = r.q < 0.05
            ax.errorbar(k + off[gi], r.ratio_b_over_a, yerr=[[r.ratio_b_over_a - r.ratio_lo], [r.ratio_hi - r.ratio_b_over_a]],
                        fmt="o", ms=5 if g == ALL else 3.5, color=c, mfc=c if sig else "white", capsize=0,
                        lw=1.6 if g == ALL else 1, label=(("all thalamus" if g == ALL else g) if k == K[0] else None))
    ax.axhline(1, color=GRAY, lw=1)
    ax.set_yscale("log")
    yt = [0.25, 0.5, 1, 2, 4]
    lo, hi = ax.get_ylim()
    yt = [y for y in yt if lo * 0.9 <= y <= hi * 1.1] or [1]
    ax.set_yticks(yt, [f"{y:g}" for y in yt])
    ax.minorticks_off()
    ax.set_xticks(K, [f"T{k}" for k in K])
    ax.set_ylabel(ylabel)


def type_legend(fig, names, K):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=TYPE_COLORS[k], marker="o", lw=1.7, ms=4) for k in K]
    fig.legend(h, [tl(k, names) for k in K], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4,
               fontsize=8, frameon=False)


def fig_running(names):
    tests = pd.read_csv(RESULTS / "behaviour_tests.csv")
    pup = pd.read_csv(RESULTS / "rates_pupil.csv")
    K = types()
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.6), constrained_layout=True)
    forest(axs[0], tests, "running", names, "rate ratio, stationary / running\n(geometric mean over sessions, 95% CI)")
    axs[0].legend(fontsize=7, ncol=2, loc="upper left")
    axs[0].set_title("Post-silence types (T2, T5) are more frequent at rest\nin LGd and LP (filled: FDR q < 0.05)")
    for ax, run, ttl in ((axs[1], False, "stationary"), (axs[2], True, "running")):
        p = pup[(pup.group == ALL) & (pup.running == run)]
        for k in K:
            sub = p[p.type.astype(str) == str(k)].sort_values("pupil_tertile")
            if len(sub) < 3:
                continue
            ref = sub.rate.iloc[0]
            ax.plot(sub.pupil_tertile + 1, sub.rate / ref, "o-", color=TYPE_COLORS[k], label=tl(k, names))
            ax.fill_between(sub.pupil_tertile + 1, sub.lo / ref, sub.hi / ref, color=TYPE_COLORS[k], alpha=0.12, lw=0)
        ax.axhline(1, color=GRAY, lw=1)
        ax.set_xticks([1, 2, 3], ["small", "middle", "large"])
        ax.set_xlabel("pupil tertile (within session and state)")
        ax.set_ylabel("rate relative to small-pupil tertile")
        ax.set_title(f"Pupil, {ttl} (all thalamus)")
    type_legend(fig, names, K)
    save(fig, "fig11_running_pupil")


def fig_task(names):
    tests = pd.read_csv(RESULTS / "behaviour_tests.csv")
    blk = pd.read_csv(RESULTS / "rates_block.csv")
    trg = pd.read_csv(RESULTS / "rates_trigger.csv")
    K = types()
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.6), constrained_layout=True)
    order = ["active", "passive", "spontaneous", "gabor", "full_field_flash"]
    ax = axs[0]
    for k in K:
        sub = blk[(blk.group == ALL) & (blk.type.astype(str) == str(k))].set_index("block").reindex(order)
        ref = sub.rate.loc["active"]
        ax.errorbar(np.arange(len(order)) + (k - len(K) / 2) * 0.06, sub.rate / ref,
                    yerr=[(sub.rate - sub.lo) / ref, (sub.hi - sub.rate) / ref], fmt="o-", color=TYPE_COLORS[k],
                    ms=4, capsize=0, label=tl(k, names))
    ax.axhline(1, color=GRAY, lw=1)
    ax.set_xticks(range(len(order)), ["active", "passive", "spont.", "gabor", "flashes"])
    ax.set_ylabel("rate relative to active block\n(mean over sessions, 95% CI)")
    ax.set_title("Stimulus blocks (all thalamus): T5 is most\nfrequent in the active block")
    ax = axs[1]
    trigs = ["onset", "offset", "change_onset", "omission"]
    for k in K:
        sub = trg[(trg.group == ALL) & (trg.type.astype(str) == str(k)) & (trg.block == "active")].set_index("trigger")
        if "spontaneous" not in sub.index:
            continue
        ref = sub.rate.loc["spontaneous"]
        sub = sub.reindex(trigs)
        ax.errorbar(np.arange(len(trigs)) + (k - len(K) / 2) * 0.06, sub.rate / ref,
                    yerr=[(sub.rate - sub.lo) / ref, (sub.hi - sub.rate) / ref], fmt="o", color=TYPE_COLORS[k], ms=4)
    ax.axhline(1, color=GRAY, lw=1)
    ax.set_xticks(range(len(trigs)), ["image\nonset", "image\noffset", "change", "omission"])
    ax.set_ylabel("rate relative to inter-stimulus gray")
    ax.set_title("Image changes raise every type 1.4–2.2×, active block\n(15–120 ms after onset/offset; 15–750 ms after omission)")
    ax = axs[2]
    eng = tests[(tests.family == "engagement") & (tests.group == ALL)]
    hm = tests[(tests.family == "outcome") & (tests.group == ALL) & (tests.b == "hit")]
    fc = tests[(tests.family == "outcome") & (tests.group == ALL) & (tests.b == "false_alarm")]
    for j, (t, lab) in enumerate(((eng, "engaged / disengaged"), (hm, "hit / miss trials"), (fc, "false alarm / correct reject"))):
        for k in K:
            r = t[t.type.astype(str) == str(k)]
            if not len(r):
                continue
            r = r.iloc[0]
            x = j + (k - len(K) / 2) * 0.08
            ax.errorbar(x, r.ratio_b_over_a, yerr=[[r.ratio_b_over_a - r.ratio_lo], [r.ratio_hi - r.ratio_b_over_a]],
                        fmt="o", color=TYPE_COLORS[k], mfc=TYPE_COLORS[k] if r.q < 0.05 else "white", ms=4)
    ax.axhline(1, color=GRAY, lw=1)
    ax.set_yscale("log")
    ax.minorticks_off()
    yt = [0.8, 0.9, 1, 1.1, 1.2, 1.3]
    ax.set_ylim(0.75, 1.35)
    ax.set_yticks(yt, [f"{y:g}" for y in yt])
    ax.set_xticks(range(3), ["engaged /\ndisengaged", "hit / miss", "false alarm /\ncorrect reject"])
    ax.set_ylabel("rate ratio (geometric mean, 95% CI)")
    ax.set_title("Engagement and trial outcome, active block\n(filled: q < 0.05)")
    type_legend(fig, names, K)
    save(fig, "fig12_task")


def fig_peri(names):
    pc = pd.read_csv(RESULTS / "peri_event_curves.csv")
    K = types()
    panels = [("saccade", False, "Saccades, stationary"), ("saccade", True, "Saccades, running"),
              ("lick_bout", False, "Lick-bout onsets, stationary"), ("lick_bout", True, "Lick-bout onsets, running")]
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.3), constrained_layout=True, sharey=True)
    for ax, (trig, run, ttl) in zip(axs, panels):
        p = pc[(pc.trigger == trig) & (pc.running == run) & (pc.group == ALL)]
        n = 0
        for k in K:
            sub = p[p.type.astype(str) == str(k)].sort_values("t")
            if not len(sub):
                continue
            n = sub.n_sessions.iloc[0]
            ax.plot(sub.t, sub["mod"], color=TYPE_COLORS[k], label=tl(k, names))
            ax.fill_between(sub.t, sub.lo, sub.hi, color=TYPE_COLORS[k], alpha=0.12, lw=0)
        ax.axvline(0, color="k", lw=0.8)
        ax.axhline(1, color=GRAY, lw=1)
        ax.set_xlabel("time from event (s)")
        ax.set_title(f"{ttl} (n = {n} sessions)")
    axs[0].set_ylabel("rate / baseline (−1 to −0.5 s)")
    type_legend(fig, names, K)
    save(fig, "fig13_peri_saccade_lick")


def main():
    names = type_names()
    fig_running(names)
    fig_task(names)
    fig_peri(names)


if __name__ == "__main__":
    main()
