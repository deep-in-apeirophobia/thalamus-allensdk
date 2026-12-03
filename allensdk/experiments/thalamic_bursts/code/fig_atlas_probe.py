"""Atlas figures from the follow-up droplet's probe results (runs locally on results/probe/).

atlas_gallery          real examples of each type: the unit's spikes +-150 ms, tick height = amplitude
atlas_aligned          all examples per type aligned on the first burst spike (-400..+150 ms)
atlas_amp_ladder       spike amplitude by position in the burst
atlas_behaviour        running, pupil, licking and saccades around bursts (burst - control)
atlas_glance           one session at a glance: behaviour, burst types, cortex and hippocampus
probe_peth             firing elsewhere around bursts (burst / control), +-1 s
probe_fine             cortex and midbrain in the first 100 ms after a burst
probe_window_map       every source x type x target effect in three windows
probe_lfp              burst-triggered LFP and band-power changes
probe_ripples          thalamic burst rate around CA1 ripples
probe_snapshot         what every recorded unit did around one synchronous LTS burst
probe_decoding         how much brain state burst counts carry (cross-validated R2)
probe_corr_map         which burst types track which brain signals
probe_decode_trace     observed vs predicted from burst counts, example session
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from atlas_style import (DIVERGING, INK2, MUTED, REF, RESULTS, TYPE_COLOR, TYPE_ORDER, label, plt,  # noqa: E402
                         save, type_legend)

P = RESULTS / "probe"
OUT = RESULTS / "atlas"
# per-session snapshots and 1-s series (75 files, 37 MB) stay out of git, in droplet_work/
PER_SESSION = RESULTS.parent / "droplet_work" / "probe_fix" / "work" / "probe"
SRC = ["LGd", "LP", "MG", "post_thal"]
TARGET_NAME = {"VISp": "V1 (VISp)", "VIS_higher": "higher visual cortex", "SC_MRN": "SC / MRN",
               "other_midbrain": "other midbrain", "hippocampus": "hippocampus", "LGd": "LGd", "LP": "LP",
               "MG": "MG", "post_thal": "posterior thalamus", "other_thal": "other thalamus"}
SRC_NAME = {"LGd": "LGd", "LP": "LP", "MG": "MG", "post_thal": "posterior thalamus", "other_thal": "other thalamus"}


def curves() -> pd.DataFrame:
    return pd.read_parquet(P / "curves.parquet")


def lines(ax, cv, types=TYPE_ORDER, scale=1.0, emphasize=(5, 2)):
    for ty in types:
        g = cv[cv.type == ty].sort_values("t")
        if not len(g):
            continue
        lw = 2.0 if ty in emphasize else 1.2
        ax.fill_between(g.t * scale, g.lo, g.hi, color=TYPE_COLOR[ty], alpha=0.10 if ty in emphasize else 0.0, lw=0)
        ax.plot(g.t * scale, g["mean"], color=TYPE_COLOR[ty], lw=lw, alpha=1.0 if ty in emphasize else 0.85)


# ------------------------------------------------------------------ pattern figures
def gallery(ex: pd.DataFrame) -> None:
    rng = np.random.default_rng(3)
    ncol = 6
    fig, axs = plt.subplots(len(TYPE_ORDER), ncol, figsize=(13, 9.5), sharex=True, sharey=True)
    for i, ty in enumerate(TYPE_ORDER):
        g = ex[(ex.type == ty) & ex.group.isin(SRC)]
        g = g.iloc[rng.choice(len(g), min(ncol, len(g)), replace=False)] if len(g) else g
        for j in range(ncol):
            ax = axs[i, j]
            ax.grid(False)
            ax.set_yticks([])
            if j >= len(g):
                ax.axis("off")
                continue
            e = g.iloc[j]
            rel = np.asarray(e.rel) * 1e3
            amp = np.nan_to_num(np.asarray(e.amp, float), nan=1.0)
            first = int(np.argmin(np.abs(rel)))
            inb = np.zeros(len(rel), bool)
            inb[first:first + int(e.n_spikes)] = True
            for x, a, b in zip(rel, amp, inb):
                ax.plot([x, x], [0, a], color=TYPE_COLOR[ty] if b else "#b9b8b2", lw=1.6 if b else 1.0)
            ax.axhline(0, color="#c3c2b7", lw=0.6)
            ax.text(0.02, 0.97, f"{SRC_NAME.get(e.group, e.group)} · {'rest' if not e.running else 'running'}",
                    transform=ax.transAxes, fontsize=7, color=MUTED, va="top")
        axs[i, 0].set_ylabel(label(ty).replace(" ", "\n", 1), rotation=0, ha="right", va="center", fontsize=8.5,
                             color=TYPE_COLOR[ty])
    fig.supxlabel("time from burst onset (ms)", y=0.04, fontsize=9, color=INK2)
    axs[0, 0].set_xlim(-150, 150)
    axs[0, 0].set_ylim(0, 1.5)
    fig.suptitle("Real examples of each type. Ticks are the unit's spikes; height = spike amplitude relative to the "
                 "unit's median; coloured ticks belong to the burst", x=0.01, ha="left", y=1.0)
    fig.subplots_adjust(wspace=0.05, hspace=0.25)
    save(fig, "atlas_gallery")


def aligned(ex: pd.DataFrame) -> None:
    fig, axs = plt.subplots(2, len(TYPE_ORDER), figsize=(15, 7.2), gridspec_kw=dict(height_ratios=[1, 1]))
    rows = []
    for j, ty in enumerate(TYPE_ORDER):
        g = ex[ex.type == ty].copy()
        pre = []
        for rel in g.rel:
            r = np.asarray(rel)
            before = r[r < -1e-6]
            pre.append(-before.max() if len(before) else 0.4)
        g["pre"] = pre
        g = g.sort_values("pre")
        for k, (rel, n) in enumerate(zip(g.rel, g.n_spikes)):
            r = np.asarray(rel) * 1e3
            first = int(np.argmin(np.abs(r)))
            inb = np.zeros(len(r), bool)
            inb[first:first + int(n)] = True
            for ax, lim in ((axs[0, j], (-400, 150)), (axs[1, j], (-2, 30))):
                m = (r >= lim[0]) & (r <= lim[1])
                ax.scatter(r[m & ~inb], np.full((m & ~inb).sum(), k), s=1.2, color="#b9b8b2", lw=0)
                ax.scatter(r[m & inb], np.full((m & inb).sum(), k), s=2.5, color=TYPE_COLOR[ty], lw=0)
        rows.append(dict(type=ty, n_examples=len(g), median_pre_ms=float(np.median(g.pre) * 1e3)))
        for i, lim in enumerate(((-400, 150), (-2, 30))):
            axs[i, j].set_xlim(*lim)
            axs[i, j].set_ylim(-1, len(g))
            axs[i, j].set_yticks([])
            axs[i, j].grid(False)
            axs[i, j].axvline(0, color=REF, lw=0.6)
        axs[0, j].set_title(label(ty).replace(" ", "\n", 1), fontsize=8.5, color=TYPE_COLOR[ty])
        axs[1, j].set_xlabel("ms from burst onset")
    axs[0, 0].set_ylabel("examples, sorted by silence\nbefore the burst (top = shortest)")
    axs[1, 0].set_ylabel("zoom: the burst itself")
    for ax in axs[0]:
        ax.invert_yaxis()
    for ax in axs[1]:
        ax.invert_yaxis()
    fig.suptitle("Every example aligned on its first burst spike. Post-silence types are preceded by an empty band; "
                 "tonic types by ongoing firing (one row per burst, about 180 per type)", x=0.01, ha="left", y=1.01)
    pd.DataFrame(rows).to_csv(OUT / "aligned_examples.csv", index=False)
    save(fig, "atlas_aligned")


def amp_ladder(ex: pd.DataFrame) -> None:
    rows = []
    for ty in TYPE_ORDER:
        for _, e in ex[(ex.type == ty) & (ex.n_spikes >= 3)].iterrows():
            r = np.asarray(e.rel)
            a = np.asarray(e.amp, float)
            first = int(np.argmin(np.abs(r)))
            seq = a[first:first + int(e.n_spikes)]
            if len(seq) >= 3 and np.isfinite(seq[0]) and seq[0] > 0:
                for k, v in enumerate(seq[:6]):
                    rows.append(dict(type=ty, position=k + 1, rel_amp=v / seq[0]))
    t = pd.DataFrame(rows)
    s = t.groupby(["type", "position"]).rel_amp.agg(["median", "count",
                                                     lambda v: np.percentile(v, 25), lambda v: np.percentile(v, 75)])
    s.columns = ["median", "n", "q25", "q75"]
    s = s.reset_index()
    s = s[s.n >= 25]
    s.to_csv(OUT / "amp_ladder.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ends = []
    for ty, g in s.groupby("type"):
        ax.plot(g.position, g["median"], "-o", color=TYPE_COLOR[ty], ms=4, lw=1.8)
        ends.append([g["median"].iloc[-1], ty, g.position.iloc[-1]])
    ends.sort()
    for k in range(1, len(ends)):
        ends[k][0] = min(ends[k][0], ends[k - 1][0] - 0.012) if False else max(ends[k][0], ends[k - 1][0] + 0.012)
    for y, ty, x in ends:
        ax.text(x + 0.12, y, label(ty), color=TYPE_COLOR[ty], fontsize=8, va="center")
    ax.axhline(1, color=REF, lw=0.8, ls="--")
    ax.set_xlabel("spike position in the burst")
    ax.set_ylabel("amplitude / first-spike amplitude")
    ax.set_xlim(0.8, s.position.max() + 2.2)
    ax.set_title("Spike amplitude along the burst (median over example bursts with ≥3 spikes;\n"
                 "positions with ≥25 examples)", loc="left")
    save(fig, "atlas_amp_ladder")


def behaviour(cv: pd.DataFrame) -> None:
    b = cv[(cv.kind == "beh") & (cv.ctx == "all")]
    meas = [("run", "running speed\n(cm/s vs session mean)"), ("pupil", "pupil\n(z vs session mean)"),
            ("lick", "lick rate\n(Hz vs session mean)"), ("saccade", "saccade rate\n(Hz vs session mean)")]
    fig, axs = plt.subplots(len(meas), 3, figsize=(12, 9), sharex=True)
    for j, src in enumerate(["LGd", "LP", "MG"]):
        for i, (m, ylab) in enumerate(meas):
            ax = axs[i, j]
            lines(ax, b[(b.src == src) & (b.target == m)])
            ax.axhline(0, color=REF, lw=0.8)
            ax.axvline(0, color=REF, lw=0.6, ls=":")
            if j == 0:
                ax.set_ylabel(ylab)
        axs[0, j].set_title(f"bursts in {SRC_NAME[src]}", loc="left")
        axs[-1, j].set_xlabel("time from burst (s)")
    b.to_parquet(OUT / "behaviour_curves.parquet", compression="zstd")
    type_legend(fig, y=0.01)
    fig.suptitle("Behaviour around bursts. LGd LTS bursts (T5) come as the mouse slows (13 cm/s below its session mean) "
                 "and starts licking, with the pupil 0.4 SD smaller throughout", x=0.01, ha="left", y=1.0)
    save(fig, "atlas_behaviour")


def _long_rest(rest: np.ndarray, min_len: int = 20) -> np.ndarray:
    """1 where the second belongs to a rest bout of at least min_len seconds."""
    out = np.zeros(len(rest), bool)
    d = np.diff(np.r_[0, rest.astype(np.int8), 0])
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if b - a >= min_len:
            out[a:b] = True
    return out


def pick_glance() -> tuple[pd.DataFrame, int, float]:
    """The example session and 20-min window: unflagged, with LFP and >= 20 LGd + LP units, chosen for
    the most time in rest bouts of >= 20 s while keeping >= 5 min of running in the window."""
    sel = pd.read_csv(RESULTS / "sessions_selected.csv").set_index("ecephys_session_id")
    best = None
    for f in sorted(PER_SESSION.glob("*_glance.parquet")):
        sid = int(f.stem.split("_")[0])
        if sid not in sel.index or sel.loc[sid, "thalamus_histology_flag"]:
            continue
        if sel.loc[sid, "n_LGd"] + sel.loc[sid, "n_LP"] < 20:
            continue
        g = pd.read_parquet(f).sort_values("t").reset_index(drop=True)
        if "CA1_theta" not in g:
            continue
        rest = (~g.running.astype(bool) & g.ok).to_numpy()
        run = (g.running.astype(bool) & g.ok).to_numpy()
        lr = _long_rest(rest)
        w = 1200
        if len(g) < w:
            continue
        lr_w = np.convolve(lr, np.ones(w), "valid")
        run_w = np.convolve(run, np.ones(w), "valid")
        score_w = np.where(run_w >= 300, lr_w, 0)
        k = int(np.argmax(score_w))
        if best is None or score_w[k] > best[0]:
            best = (score_w[k], sid, g, float(g.t.iloc[k]))
    if best is None:
        g = pd.read_parquet(P / "glance.parquet")
        return g, int(g.session.iloc[0]), float(g.t.iloc[0])
    return best[2].assign(session=best[1]), best[1], best[3]


def glance() -> None:
    g, sid, t0 = pick_glance()
    sel = pd.read_csv(RESULTS / "sessions_selected.csv").set_index("ecephys_session_id")
    n_thal = float(sel.loc[sid, "n_thal_qc"])
    g = g[(g.t >= t0) & (g.t < t0 + 1200)].copy()
    g.loc[~g.ok, [c for c in g.columns if c not in ("t", "ok", "block", "running", "session")]] = np.nan
    t = (g.t - t0).to_numpy() / 60
    sm = lambda x, k=10: pd.Series(np.asarray(x, float)).rolling(k, center=True, min_periods=1).mean().to_numpy()  # noqa: E731
    rows = [("run_speed", "running\n(cm/s)", INK2, 1.0), ("pupil", "pupil (z)", INK2, 1.0),
            ("n_type5", "LTS bursts\n(T5, /unit/min)", TYPE_COLOR[5], 60 / n_thal),
            ("n_type2", "post-silence\ndoublets (T2, /unit/min)", TYPE_COLOR[2], 60 / n_thal),
            ("tonic", "tonic events\n(/unit/min)", TYPE_COLOR[1], 60 / n_thal)]
    g["tonic"] = g[[f"n_type{x}" for x in (0, 1, 4, 6)]].sum(1, min_count=1)
    names = {"rate_VISp": "V1 rate\n(Hz/unit)", "cortex_synchrony": "cortical\nsynchrony",
             "VIS_delta": "cortical delta\npower (z)", "rate_hippocampus": "hippocampus\n(Hz/unit)",
             "CA1_theta": "CA1 theta\npower (z)"}
    rows += [(c, names[c], INK2, 1.0) for c in names if c in g]
    fig, axs = plt.subplots(len(rows), 1, figsize=(13, 1.05 * len(rows) + 1.2), sharex=True)
    rest = (~g.running.astype(bool)).to_numpy() & g.ok.to_numpy()
    for ax, (col, name, colr, scale) in zip(axs, rows):
        start = None
        for k in range(len(rest) + 1):  # shade rest bouts
            if k < len(rest) and rest[k] and start is None:
                start = k
            elif (k == len(rest) or not rest[k]) and start is not None:
                ax.axvspan(t[start], t[k - 1] + 1 / 60, color="#e8eef8", lw=0)
                start = None
        ax.plot(t, sm(g[col]) * scale, color=colr, lw=1.2)
        ax.set_ylabel(name, rotation=0, ha="right", va="center")
        ax.grid(False)
    axs[-1].set_xlabel("minutes (10-s moving averages); blue bands: the mouse at rest (<5 cm/s)")
    fig.suptitle(f"Twenty minutes of one session ({sid}). Running bouts (white) bring larger pupils, higher V1 and "
                 "hippocampal firing and fewer LTS bursts; long rest brings cortical synchrony and delta power",
                 x=0.01, ha="left", y=1.0)
    g.to_csv(OUT / "glance_window.csv", index=False)
    save(fig, "atlas_glance")


# ------------------------------------------------------------------ probe figures
def peth(cv: pd.DataFrame) -> None:
    targets = ["VISp", "VIS_higher", "SC_MRN", "other_midbrain", "hippocampus"]
    c = cv[(cv.kind == "peth") & (cv.ctx == "all")]
    fig, axs = plt.subplots(len(targets), len(SRC), figsize=(13, 11), sharex=True)
    for j, src in enumerate(SRC):
        for i, tg in enumerate(targets):
            ax = axs[i, j]
            lines(ax, c[(c.src == src) & (c.target == tg)])
            ax.axhline(1, color=REF, lw=0.8)
            ax.axvline(0, color=REF, lw=0.6, ls=":")
            ax.set_xlim(-0.6, 0.6)
            if j == 0:
                ax.set_ylabel(f"{TARGET_NAME[tg]}\nrate / control")
        axs[0, j].set_title(f"bursts in {SRC_NAME[src]}", loc="left")
        axs[-1, j].set_xlabel("time from burst (s)")
    c.to_parquet(OUT / "peth_curves.parquet", compression="zstd")
    type_legend(fig, y=0.01)
    fig.suptitle("Firing elsewhere around thalamic bursts, relative to stimulus-phase-matched control times "
                 "(1 = no change; mean and 95% CI over sessions)", x=0.01, ha="left", y=1.0)
    save(fig, "probe_peth")


def fine(cv: pd.DataFrame) -> None:
    targets = ["VISp", "VIS_higher", "SC_MRN"]
    c = cv[(cv.kind == "fine") & (cv.ctx == "all")]
    fig, axs = plt.subplots(len(targets), 2, figsize=(10, 7.5), sharex=True)
    for j, src in enumerate(["LGd", "LP"]):
        for i, tg in enumerate(targets):
            ax = axs[i, j]
            sub = c[(c.src == src) & (c.target == tg)].copy()
            for ty in TYPE_ORDER:  # 5-ms smoothing of the 1-ms curves for display
                m = sub.type == ty
                for col in ("mean", "lo", "hi"):
                    sub.loc[m, col] = sub.loc[m, col].rolling(5, center=True, min_periods=1).mean()
            lines(ax, sub, scale=1e3)
            ax.axhline(1, color=REF, lw=0.8)
            ax.axvline(0, color=REF, lw=0.6, ls=":")
            if j == 0:
                ax.set_ylabel(f"{TARGET_NAME[tg]}\nrate / control")
        axs[0, j].set_title(f"bursts in {SRC_NAME[src]}", loc="left")
        axs[-1, j].set_xlabel("time from burst (ms)")
    c.to_parquet(OUT / "fine_curves.parquet", compression="zstd")
    type_legend(fig, ncol=4, y=0.01)
    fig.suptitle("The first 100 ms: which bursts drive cortex and colliculus (1-ms bins, 5-ms smoothing)",
                 x=0.01, ha="left", y=1.0)
    save(fig, "probe_fine")


def window_map() -> None:
    w = pd.read_csv(P / "windows.csv")
    w = w[(w.kind == "peth") & (w.ctx == "all") & w.src.isin(SRC)]
    targets = ["VISp", "VIS_higher", "SC_MRN", "other_midbrain", "hippocampus", "LGd", "LP", "MG", "post_thal"]
    wins = [("pre_300_50", "before\n−300…−50 ms"), ("early_0_50", "during\n0…50 ms"), ("late_50_300", "after\n50…300 ms")]
    rows = [(s, t) for s in SRC for t in TYPE_ORDER]
    M = np.full((len(rows), len(targets) * 3), np.nan)
    Q = np.zeros_like(M, bool)
    for r, (s, ty) in enumerate(rows):
        for ci, tg in enumerate(targets):
            for wi, (wn, _) in enumerate(wins):
                x = w[(w.src == s) & (w.type == ty) & (w.target == tg) & (w.window == wn)]
                if len(x):
                    M[r, ci * 3 + wi] = 100 * x.effect.iloc[0]
                    Q[r, ci * 3 + wi] = x.q.iloc[0] < 0.05
    fig, ax = plt.subplots(figsize=(14, 9))
    lim = np.nanpercentile(np.abs(M), 97)
    im = ax.imshow(M, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest")
    yy, xx = np.nonzero(Q)
    ax.scatter(xx, yy, s=5, color="#0b0b0b", lw=0)
    ax.set_yticks(range(len(rows)), [f"{SRC_NAME[s]} · T{t}" for s, t in rows], fontsize=7.5)
    for r, (s, t) in enumerate(rows):
        ax.get_yticklabels()[r].set_color(TYPE_COLOR[t])
    ax.set_xticks([ci * 3 + 1 for ci in range(len(targets))], [TARGET_NAME[t] for t in targets], fontsize=8)
    ax.xaxis.tick_top()
    for k in range(1, len(targets)):
        ax.axvline(k * 3 - 0.5, color="white", lw=2)
    for k in range(1, len(SRC)):
        ax.axhline(k * 7 - 0.5, color="white", lw=2)
    ax.grid(False)
    ax.set_xlabel("each target: before | during | after the burst", labelpad=8)
    fig.colorbar(im, ax=ax, shrink=0.5, label="firing change vs control (%)")
    pd.DataFrame(M, index=[f"{s}|T{t}" for s, t in rows],
                 columns=[f"{tg}|{wn}" for tg in targets for wn, _ in wins]).to_csv(OUT / "window_map.csv")
    fig.suptitle("What each burst says about each region. Dots: FDR q < 0.05 (Wilcoxon over sessions). "
                 "Blue = quieter than control, red = more active", x=0.01, ha="left", y=0.99)
    save(fig, "probe_window_map")


def lfp(cv: pd.DataFrame) -> None:
    raw = cv[cv.kind == "lfp"]
    env = pd.read_csv(P / "windows.csv")
    env = env[(env.kind == "env") & (env.ctx == "all")]
    chans = [("VIS", "higher visual cortex"), ("CA1", "CA1"), ("TH", "thalamus")]
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15], hspace=0.55, wspace=0.3)
    for j, (ch, nm) in enumerate(chans):
        ax = fig.add_subplot(gs[0, j])
        lines(ax, raw[(raw.src == "LGd") & (raw.target == ch)], scale=1e3)
        ax.axhline(0, color=REF, lw=0.8)
        ax.axvline(0, color=REF, lw=0.6, ls=":")
        ax.set_title(f"{nm} LFP around LGd bursts", loc="left")
        ax.set_xlabel("time from burst (ms)")
        if j == 0:
            ax.set_ylabel("LFP, burst − control (µV)")
    bands = ["delta", "theta", "beta", "gamma", "ripple"]
    cols = [f"{ch}_{b}" for ch, _ in chans for b in bands]
    for j, (wn, title) in enumerate((("pre_300_50", "before the burst (−300…−50 ms)"),
                                     ("late_50_300", "after the burst (50…300 ms)"))):
        ax = fig.add_subplot(gs[1, j])
        M = np.full((len(TYPE_ORDER), len(cols)), np.nan)
        for i, ty in enumerate(TYPE_ORDER):
            for k, c in enumerate(cols):
                x = env[(env.src == "LGd") & (env.type == ty) & (env.target == c) & (env.window == wn)]
                if len(x):
                    M[i, k] = x.effect.iloc[0]
        im = ax.imshow(M, cmap=DIVERGING, vmin=-0.4, vmax=0.4, aspect="auto", interpolation="nearest")
        ax.set_yticks(range(len(TYPE_ORDER)), [label(t) for t in TYPE_ORDER] if j == 0 else [], fontsize=7.5)
        ax.set_xticks(range(len(cols)), [b for _ in chans for b in bands], rotation=90, fontsize=7.5)
        for k in (5, 10):
            ax.axvline(k - 0.5, color="white", lw=2)
        sec = ax.secondary_xaxis("top")
        sec.set_xticks([2, 7, 12], [nm for _, nm in chans], fontsize=8)
        sec.tick_params(length=0)
        ax.grid(False)
        ax.set_title(f"band power {title}", loc="left", pad=22)
        pd.DataFrame(M, index=[f"T{t}" for t in TYPE_ORDER], columns=cols).to_csv(OUT / f"lfp_bands_{wn}.csv")
    cax = fig.add_subplot(gs[1, 2])
    cax.axis("off")
    fig.colorbar(im, ax=cax, location="left", shrink=0.8, label="band power change vs control (z), LGd bursts")
    raw.to_parquet(OUT / "lfp_curves.parquet", compression="zstd")
    type_legend(fig, ncol=4, y=0.03)
    fig.suptitle("Field potentials around LGd bursts (28 sessions with LGd units and an LFP probe through higher visual "
                 "cortex, CA1 and thalamus; mean and 95% CI)", x=0.01, ha="left", y=0.98)
    save(fig, "probe_lfp")


def ripples(cv: pd.DataFrame) -> None:
    # rest-only ripples (ripples_rest.py); the all-session detection included running-related events
    r = pd.read_csv(P / "ripples_rest_curves.csv")
    r = r[r.t.notna()]
    n_rip = int(pd.read_csv(P / "ripples_rest.csv").n_rest_ripples.sum())
    fig, axs = plt.subplots(1, len(SRC), figsize=(14, 3.4), sharey=True)
    r = r.sort_values(["src", "type", "t"]).copy()
    for col in ("mean", "lo", "hi"):  # 100-ms smoothing of the 20-ms bins for display
        r[col] = r.groupby(["src", "type"])[col].transform(lambda v: v.rolling(5, center=True, min_periods=1).mean())
    for j, src in enumerate(SRC):
        lines(axs[j], r[r.src == src])
        axs[j].set_ylim(0.4, 2.2)
        axs[j].axhline(1, color=REF, lw=0.8)
        axs[j].axvline(0, color=REF, lw=0.6, ls=":")
        axs[j].set_title(f"{SRC_NAME[src]} bursts around CA1 ripples", loc="left")
        axs[j].set_xlabel("time from ripple peak (s)")
        axs[j].set_xlim(-0.6, 0.6)
    axs[0].set_ylabel("burst rate / rate at rest")
    r.to_parquet(OUT / "ripple_curves.parquet", compression="zstd")
    type_legend(fig, ncol=4, y=-0.08)
    fig.suptitle(f"Thalamic bursts around CA1 ripples at rest ({n_rip:,} ripples with running < 2 cm/s, 62 sessions; "
                 "100-ms smoothing, mean and 95% CI)", x=0.01, ha="left", y=1.04)
    save(fig, "probe_ripples")


def snapshot() -> None:
    cands = []
    for p in sorted(PER_SESSION.glob("*_snapshot.json")) or [P / "snapshot.json"]:
        d = json.loads(p.read_text())
        groups = {u["group"] for u in d["units"]}
        score = (d["group"] in ("LGd", "LP")) * 100 + (not d["running"]) * 50 + d["sync_thal"] \
            + 10 * len(groups & {"VISp", "VIS_higher", "hippocampus"})
        cands.append((score, d))
    d = max(cands, key=lambda x: x[0])[1]
    order = ["VISp", "VIS_higher", "hippocampus", "LGd", "LP", "MG", "post_thal", "other_thal", "SC_MRN",
             "other_midbrain"]
    units = sorted(d["units"], key=lambda u: (order.index(u["group"]) if u["group"] in order else 99,
                                              -(u["depth"] if u["depth"] == u["depth"] else 0)))
    fig, ax = plt.subplots(figsize=(10, 8))
    y, ticks, prev = 0, [], None
    for u in units:
        if u["group"] != prev:
            if prev is not None:
                ax.axhline(y - 0.5, color="#c3c2b7", lw=0.6)
                y += 1
            ticks.append((y, u["group"]))
            prev = u["group"]
        rel = np.asarray(u["rel"]) * 1e3
        own = u["unit_id"] == d["unit_id"]
        ax.scatter(rel, np.full(len(rel), y), s=3 if not own else 14,
                   color=TYPE_COLOR[5] if own else ("#52514e" if u["group"] in ("LGd", "LP", "MG", "post_thal", "other_thal") else "#9a9993"),
                   lw=0.9 if not own else 0, marker="|" if not own else "o")
        y += 1
    ax.axvline(0, color=TYPE_COLOR[5], lw=0.8, ls=":")
    ax.set_yticks([t for t, _ in ticks], [TARGET_NAME.get(g, g) for _, g in ticks], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(-500, 500)
    ax.grid(False)
    ax.set_xlabel("time from the LTS burst (ms)")
    ax.set_title(f"Every recorded unit around one LTS burst that coincided with {d['sync_thal']} other thalamic "
                 f"bursts\n(session {d['session']}, {d['block']} block, {'running' if d['running'] else 'at rest'}; "
                 "blue dots: the bursting unit)", loc="left")
    save(fig, "probe_snapshot")


def decoding() -> None:
    s = pd.read_csv(P / "decode_summary.csv")
    tnames = {"rate_VISp": "V1 firing rate", "rate_VIS_higher": "higher visual cortex rate", "rate_SC_MRN": "SC/MRN rate",
              "rate_other_midbrain": "other midbrain rate", "rate_hippocampus": "hippocampus rate",
              "cortex_synchrony": "cortical synchrony", "VIS_delta": "cortical delta power", "VIS_gamma": "cortical gamma power",
              "CA1_theta": "CA1 theta power", "TH_delta": "thalamic delta power", "CA1_ripples": "CA1 ripple count",
              "run_speed": "running speed", "pupil": "pupil size", "licks": "licks", "saccades": "saccades"}
    models = [("B", "burst types", "o", "#0b0b0b"), ("U", "untyped burst count", "s", "#898781"),
              ("R", "thalamic firing rate", "D", "#c3c2b7"), ("RB", "rate + burst types", "^", "#52514e"),
              ("B_null", "burst types, shuffled", "x", "#c3c2b7")]
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True)
    order = (s[(s.model == "B") & (s.bin_s == 10)].sort_values("median").target.tolist())
    order = [t for t in order if t in tnames]
    for j, b in enumerate((1.0, 10.0)):
        ax = axs[j]
        for k, (m, nm, mk, col) in enumerate(models):
            g = s[(s.model == m) & (s.bin_s == b)].set_index("target").reindex(order)
            yv = np.arange(len(order)) + (k - 2) * 0.13
            ax.errorbar(g["median"], yv, xerr=[g["median"] - g.lo, g.hi - g["median"]], fmt=mk, color=col,
                        ms=5, lw=1, capsize=0, label=nm)
        ax.axvline(0, color=REF, lw=0.8)
        ax.set_title(f"{int(b)}-s bins", loc="left")
        ax.set_xlabel("cross-validated R² (median over sessions, 95% CI)")
    axs[0].set_yticks(range(len(order)), [tnames[t] for t in order])
    axs[0].legend(loc="lower right", fontsize=7.5)
    s.to_csv(OUT / "decoding_summary.csv", index=False)
    fig.suptitle("How much of the rest of the brain can be read from thalamic burst counts alone",
                 x=0.01, ha="left", y=1.0)
    save(fig, "probe_decoding")


def corr_map() -> None:
    c = pd.read_csv(P / "corr.csv")
    targets = ["run_speed", "pupil", "rate_VISp", "rate_VIS_higher", "cortex_synchrony", "VIS_delta", "VIS_gamma",
               "rate_SC_MRN", "rate_hippocampus", "CA1_theta", "CA1_ripples", "licks", "saccades"]
    targets = [t for t in targets if t in set(c.target)]
    rows = [f"{s}|{t}" for s in SRC for t in TYPE_ORDER]
    M = c.pivot(index="feature", columns="target", values="mean").reindex(index=rows, columns=targets)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(M.to_numpy(), cmap=DIVERGING, vmin=-0.3, vmax=0.3, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(rows)), [f"{SRC_NAME[r.split('|')[0]]} · T{r.split('|')[1]}" for r in rows], fontsize=7.5)
    for i, r in enumerate(rows):
        ax.get_yticklabels()[i].set_color(TYPE_COLOR[int(r.split("|")[1])])
    ax.set_xticks(range(len(targets)), [t.replace("rate_", "").replace("_", " ") for t in targets], rotation=45,
                  ha="left", fontsize=8)
    ax.xaxis.tick_top()
    for k in range(1, len(SRC)):
        ax.axhline(k * 7 - 0.5, color="white", lw=2)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.5, label="Spearman ρ, 1-s bins (mean over sessions)")
    M.to_csv(OUT / "corr_map.csv")
    fig.suptitle("Which burst types track which signals, second by second", x=0.01, ha="left", y=0.995)
    save(fig, "probe_corr_map")


def decode_trace() -> None:
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    g, _, _ = pick_glance()
    g = g[g.ok].reset_index(drop=True)
    X = np.sqrt(g[[f"n_type{t}" for t in range(7)]].to_numpy(float))
    X = np.c_[X, pd.DataFrame(X).rolling(10, min_periods=1).mean().to_numpy()]
    targets = [c for c in ("pupil", "cortex_synchrony", "CA1_theta", "run_speed") if c in g]
    fig, axs = plt.subplots(len(targets), 1, figsize=(13, 2.1 * len(targets)), sharex=True)
    rows = []
    for ax, tg in zip(np.atleast_1d(axs), targets):
        y = g[tg].to_numpy(float)
        ok = np.isfinite(y)
        Xo, yo = X[ok], y[ok]
        pred = np.empty(len(yo))
        edges = np.linspace(0, len(yo), 11).astype(int)
        for a, b in zip(edges[:-1], edges[1:]):
            tr = np.r_[0:a, b:len(yo)]
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 11))).fit(Xo[tr], yo[tr])
            pred[a:b] = m.predict(Xo[a:b])
        r2 = 1 - np.sum((yo - pred) ** 2) / np.sum((yo - yo.mean()) ** 2)
        t = (g.t[ok] - g.t.iloc[0]).to_numpy() / 60
        sm = lambda x: pd.Series(x).rolling(15, center=True, min_periods=1).mean()  # noqa: E731
        ax.plot(t, sm(yo), color="#9a9993", lw=1, label="observed")
        ax.plot(t, sm(pred), color=TYPE_COLOR[5], lw=1.2, label="predicted from burst counts")
        ax.set_ylabel(tg.replace("_", " "), rotation=0, ha="right", va="center")
        ax.text(0.995, 0.92, f"R² = {r2:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK2)
        ax.grid(False)
        rows.append(dict(target=tg, r2=r2))
    np.atleast_1d(axs)[0].legend(loc="upper left", ncol=2, fontsize=8)
    np.atleast_1d(axs)[-1].set_xlabel("time in session (min)")
    pd.DataFrame(rows).to_csv(OUT / "decode_trace_r2.csv", index=False)
    fig.suptitle(f"Reading state from bursts in one session ({int(g.session.iloc[0])}): held-out predictions from "
                 "7 burst-type counts (current second and preceding 10 s)", x=0.01, ha="left", y=1.0)
    save(fig, "probe_decode_trace")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ex = pd.read_json(P / "examples.json")
    cv = curves()
    for f in (lambda: gallery(ex), lambda: aligned(ex), lambda: amp_ladder(ex), lambda: behaviour(cv), glance,
              lambda: peth(cv), lambda: fine(cv), window_map, lambda: lfp(cv), lambda: ripples(cv), snapshot,
              decoding, corr_map, decode_trace):
        f()


if __name__ == "__main__":
    main()
