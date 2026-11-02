"""Group statistics, result tables and figures for the lick-timing experiment.

Reads per_session/psth_<sid>.npz and per_session/decode_<sid>.npz, writes
results/*.csv, results/summary.json and figs/*.png.

Usage:  OMP_NUM_THREADS=2 python figures.py
"""
import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import (COLORS, EXCLUDED, FLAGGED, FIG, GROUPS, LABELS, PER, RES, SESS, TASK_SESSIONS, THAL,  # noqa: E402
                    boot_ci, gauss_smooth, halfmax_latency, onset_latency, sessions_for)

warnings.filterwarnings("ignore", category=RuntimeWarning)
GRAY, INK, MUTED, GRID = "#8a8984", "#2b2b2a", "#6b6a66", "#e8e7e3"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": "#b9b8b3", "axes.linewidth": 0.7, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "lines.linewidth": 1.7, "legend.frameon": False, "legend.fontsize": 8,
    "savefig.dpi": 160, "axes.titleweight": "bold", "axes.titlelocation": "left",
})
MAIN = ["LGd", "LP", "VISp", "VIS_higher", "SC_MRN"]
RNG = np.random.default_rng(1)
B = 2000

P = {s: dict(np.load(PER / f"psth_{s}.npz")) for s in SESS.index if (PER / f"psth_{s}.npz").exists()}
D = {s: dict(np.load(PER / f"decode_{s}.npz")) for s in TASK_SESSIONS if (PER / f"decode_{s}.npz").exists()}
tf = next(iter(P.values()))["tf"]
tl10 = next(iter(P.values()))["tl10"]
SUM = {"n_sessions_total": len(SESS), "excluded": EXCLUDED, "flagged": FLAGGED,
       "n_mice_task": int(SESS.loc[TASK_SESSIONS, "mouse_id"].nunique())}


def ms(x):
    return None if x is None or not np.isfinite(x) else round(float(x) * 1000, 1)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def zero_line(ax, vertical=True):
    (ax.axvline if vertical else ax.axhline)(0, color=GRAY, lw=0.9, ls="-", zorder=0)


def sess_list(g, include_flagged=False, need=None):
    out = [s for s in sessions_for(g, include_flagged) if s in P and f"{g}_nunits" in P[s]]
    if need:
        out = [s for s in out if need in P[s]]
    return out


def base_sub(x, t, base=(-0.2, 0.0)):
    return x - x[(t >= base[0]) & (t < base[1])].mean()


def mean_sem(arr):
    arr = np.asarray(arr)
    return np.nanmean(arr, 0), np.nanstd(arr, 0, ddof=1) / np.sqrt(np.isfinite(arr).sum(0).clip(1))


def boot_group_latency(traces, t, fn, **kw):
    """Latency of the session-averaged trace, with a session bootstrap CI."""
    traces = np.asarray(traces)
    est = fn(traces.mean(0), t, **kw)
    bs = [fn(traces[RNG.integers(0, len(traces), len(traces))].mean(0), t, **kw) for _ in range(B)]
    bs = np.array(bs)
    return est, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5), np.isfinite(bs).mean()


# =========================================================== 1. behaviour
rows = []
for s, d in P.items():
    ba, be = d["beh_all"], d["beh_eng"]
    rows.append(dict(
        session=s, mouse=SESS.loc[s, "mouse_id"], experience=SESS.loc[s, "experience_level"],
        excluded=s in EXCLUDED, thal_flag=s in FLAGGED,
        hits=int(ba[0]), misses=int(ba[1]), fa=int(ba[2]), cr=int(ba[3]),
        hit_rate=ba[4], fa_rate=ba[5], dprime=ba[6],
        hits_eng=int(be[0]), misses_eng=int(be[1]), fa_eng=int(be[2]), cr_eng=int(be[3]),
        hit_rate_eng=be[4], fa_rate_eng=be[5], dprime_eng=be[6],
        rt_median=np.median(d["rt_hit"]) if len(d["rt_hit"]) else np.nan,
        rt_q25=np.percentile(d["rt_hit"], 25) if len(d["rt_hit"]) else np.nan,
        rt_q75=np.percentile(d["rt_hit"], 75) if len(d["rt_hit"]) else np.nan,
        rt_median_eng=np.median(d["rt_hit_eng"]) if len(d["rt_hit_eng"]) else np.nan,
        reward_lat_median=np.nanmedian(d["reward_lat"]) if len(d["reward_lat"]) else np.nan,
        n_fa_licks=len(d["rt_fa"]), fa_lick_lat_median=np.median(d["rt_fa"]) if len(d["rt_fa"]) else np.nan,
        n_early_licks=len(d["early_phase"]),
    ))
beh = pd.DataFrame(rows).sort_values("session")
beh.to_csv(RES / "behavior_per_session.csv", index=False)
bt = beh[~beh.excluded]
for col in ["hit_rate_eng", "fa_rate_eng", "dprime_eng", "hit_rate", "fa_rate", "dprime", "rt_median", "rt_median_eng", "reward_lat_median"]:
    SUM[f"beh_{col}"] = list(boot_ci(bt[col].to_numpy()))
SUM["beh_n_fa_total"] = int(bt.n_fa_licks.sum())
SUM["beh_n_early_total"] = int(bt.n_early_licks.sum())
SUM["beh_n_hits_total"] = int(bt.hits.sum())
SUM["beh_n_hits_eng_total"] = int(bt.hits_eng.sum())
SUM["beh_n_miss_eng_total"] = int(bt.misses_eng.sum())
rt_all = np.concatenate([P[s]["rt_hit_eng"] for s in TASK_SESSIONS])
fa_all = np.concatenate([P[s]["rt_fa"] for s in TASK_SESSIONS])
early_ph = np.concatenate([P[s]["early_phase"] for s in TASK_SESSIONS])
SUM["rt_pooled_pct"] = [float(x) for x in np.percentile(rt_all, [5, 25, 50, 75, 95])]
SUM["fa_lat_pooled_median"] = float(np.median(fa_all))
SUM["fa_lat_pooled_iqr"] = [float(x) for x in np.percentile(fa_all, [25, 75])]
SUM["early_phase_pct"] = [float(x) for x in np.percentile(early_ph, [25, 50, 75])]
SUM["frac_rt_lt_150ms"] = float(np.mean(rt_all < 0.15))

fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw=dict(width_ratios=[0.8, 1.2, 1.2], wspace=0.38))
a = ax[0]
for _, r in bt.iterrows():
    a.plot([0, 1], [r.hit_rate_eng, r.fa_rate_eng], color="#c9c8c3", lw=1, marker="o", ms=3.5, mfc="white", mec=GRAY)
a.plot([0, 1], [bt.hit_rate_eng.median(), bt.fa_rate_eng.median()], color=INK, lw=2, marker="o", ms=6)
a.set_xticks([0, 1], ["Hit rate", "False-alarm\nrate"])
a.set_xlim(-0.35, 1.35)
a.set_ylim(0, 1)
a.set_ylabel("Fraction of trials (engaged)")
a.set_title(f"a  d′ = {bt.dprime_eng.median():.2f} (median, n = {len(bt)})")
a = ax[1]
for s in TASK_SESSIONS:
    x = np.sort(P[s]["rt_hit_eng"])
    a.plot(x * 1000, np.arange(1, len(x) + 1) / len(x), color="#cfcec9", lw=0.8)
x = np.sort(rt_all)
a.plot(x * 1000, np.arange(1, len(x) + 1) / len(x), color=INK, lw=2)
a.text(SUM["rt_pooled_pct"][2] * 1000 + 25, 0.47, f"hits, median {SUM['rt_pooled_pct'][2] * 1000:.0f} ms", color=INK, fontsize=8)
x = np.sort(fa_all)
a.plot(x * 1000, np.arange(1, len(x) + 1) / len(x), color=GRAY, lw=1.8, ls="--")
a.text(np.median(fa_all) * 1000 + 30, 0.25, f"false alarms (n = {len(fa_all)})", color=MUTED, fontsize=8)
zero_line(a)
a.set_xlim(-20, 1000)
a.set_xlabel("First lick after change / sham-change flash (ms)")
a.set_ylabel("Cumulative fraction")
a.set_title("b  Hits: first lick 0.3–0.6 s after the change")
a = ax[2]
bins = np.arange(0, 0.76, 0.025)
a.hist(early_ph * 1000, bins=bins * 1000, color="#b9b8b3", edgecolor="white", linewidth=0.8, density=True)
a.set_xlabel("Spontaneous lick: time since last flash onset (ms)")
a.set_ylabel("Density (1/ms)")
a.set_title(f"c  Spontaneous licks (n = {len(early_ph)}) follow flashes by 250–450 ms")
zero_line(a)
save(fig, "fig1_behavior")

# =========================================================== 2. change-aligned PSTHs and latencies
lat_rows = []
GT = {}  # group traces for later figures
for g in GROUPS:
    for incl in (False, True):
        ss = sess_list(g, incl)
        if not ss:
            continue
        tag = "" if not incl else "_withflagged"
        r = dict(region=g, include_flagged=incl, n_sessions=len(ss),
                 n_mice=int(SESS.loc[ss, "mouse_id"].nunique()),
                 n_units_total=int(sum(P[s][f"{g}_nunits"] for s in ss)),
                 n_units_median=float(np.median([P[s][f"{g}_nunits"] for s in ss])))
        for key in ["onset", "half", "onset_N10", "half_N10", "chg_onset", "chg_half"]:
            v = [float(P[s].get(f"{g}_{key}", np.nan)) for s in ss]
            m, lo, hi, n = boot_ci(v)
            r.update({f"{key}_ms": ms(m), f"{key}_lo": ms(lo), f"{key}_hi": ms(hi), f"{key}_n": n})
        allp = np.array([base_sub(P[s][f"{g}_psth_all"], tf) for s in ss])
        diff = np.array([base_sub(P[s][f"{g}_diff"], tf) for s in ss])
        for key, tr_, fn, kw in [("grand_onset", allp, onset_latency, {}), ("grand_half", allp, halfmax_latency, {}),
                                 ("grand_chg_onset", diff, onset_latency, dict(search=(0, 0.2))),
                                 ("grand_chg_half", diff, halfmax_latency, dict(search=(0, 0.2)))]:
            e, lo, hi, fr = boot_group_latency(tr_, tf, fn, **kw)
            r.update({f"{key}_ms": ms(e), f"{key}_lo": ms(lo), f"{key}_hi": ms(hi), f"{key}_bootfrac": round(fr, 2)})
        # hit - miss PSTH divergence on the session average (sessions with >= 5 engaged misses)
        sh = [s for s in ss if f"{g}_psth_miss" in P[s]]
        if len(sh) >= 3:
            hm = np.array([base_sub(P[s][f"{g}_psth_hit"], tf) - base_sub(P[s][f"{g}_psth_miss"], tf) for s in sh])
            e, lo, hi, fr = boot_group_latency(hm, tf, onset_latency, search=(0, 0.5), sustain=0.02)
            r.update(hitmiss_psth_onset_ms=ms(e), hitmiss_psth_onset_lo=ms(lo), hitmiss_psth_onset_hi=ms(hi),
                     hitmiss_psth_n=len(sh), hitmiss_psth_bootfrac=round(fr, 2))
        lat_rows.append(r)
        if not incl:
            GT[g] = dict(ss=ss, allp=allp, diff=diff,
                         hit=np.array([base_sub(P[s][f"{g}_psth_hit"], tf) for s in ss]),
                         miss=np.array([base_sub(P[s][f"{g}_psth_miss"], tf) for s in sh]) if len(sh) >= 3 else None,
                         pre=np.array([base_sub(P[s][f"{g}_psth_pre"], tf) for s in ss]))
lat = pd.DataFrame(lat_rows)
lat.to_csv(RES / "latencies_change_aligned.csv", index=False)
SUM["latency"] = {f"{r.region}{'_withflagged' if r.include_flagged else ''}": r.to_dict() for _, r in lat.iterrows()}

fig, axs = plt.subplots(2, 4, figsize=(11, 5.0), sharex=True, gridspec_kw=dict(hspace=0.45, wspace=0.32))
xl = (-0.05, 0.3)
for a, g in zip(axs.flat, GROUPS):
    G, c = GT[g], COLORS[g]
    m = (tf >= xl[0]) & (tf <= xl[1])
    for key, ls, lab, col in [("hit", "-", "hit", c), ("miss", "--", "miss", c), ("pre", "-", "preceding flash", GRAY)]:
        if G[key] is None:
            continue
        mu, se = mean_sem(G[key])
        a.plot(tf[m] * 1000, mu[m], color=col, ls=ls, lw=1.6 if key != "pre" else 1.3, label=lab)
        a.fill_between(tf[m] * 1000, (mu - se)[m], (mu + se)[m], color=col, alpha=0.15, lw=0)
    zero_line(a)
    n_u = int(sum(P[s][f"{g}_nunits"] for s in G["ss"]))
    a.set_title(LABELS[g], color=INK)
    a.text(0.98, 0.97, f"{len(G['ss'])} sessions\n{n_u} units", transform=a.transAxes, fontsize=7, color=MUTED, ha="right", va="top")
    if g in ("LGd", "MG"):
        a.set_ylabel("Δ rate from baseline (Hz)")
    if g in ("MG", "post_thal", "other_thal", "SC_MRN") or True:
        pass
for a in axs[1]:
    a.set_xlabel("Time from change flash (ms)")
h, l_ = axs[0, 0].get_legend_handles_labels()
fig.legend([type(h[0])([], [], color=INK, ls=x.get_linestyle()) if i < 2 else h[i] for i, x in enumerate(h)], ["hit (change flash)", "miss (change flash)", "preceding repeated flash"],
           loc="upper right", ncol=3, bbox_to_anchor=(0.99, 0.97), fontsize=8)
fig.suptitle("LGd, VISp and higher visual areas respond ~30 ms after the change; hit > miss in cortex, SC/MRN and posterior thalamus, not in LGd",
             x=0.08, ha="left", fontsize=9.5, fontweight="bold", y=0.995)
save(fig, "fig2_psth_hit_miss")

# latency figure: (a) normalised change-minus-repeat traces, (b) latency dot plot
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.35))
a = ax[0]
m = (tf >= -0.02) & (tf <= 0.15)
for g in MAIN:
    mu = GT[g]["diff"].mean(0)
    pk = mu[(tf >= 0) & (tf < 0.15)].max()
    a.plot(tf[m] * 1000, mu[m] / pk, color=COLORS[g], lw=1.8, label=LABELS[g])
zero_line(a)
a.axhline(0.5, color=GRAY, lw=0.7, ls=":")
a.set_xlabel("Time from change flash (ms)")
a.set_ylabel("Change − repeat response (norm. to peak)")
a.legend(loc="upper left", fontsize=7.5)
a.set_title("a  Change minus preceding-flash response (session mean)")
a.set_xlim(-20, 150)
a = ax[1]
regs = GROUPS[::-1]
for i, g in enumerate(regs):
    r = lat[(lat.region == g) & (~lat.include_flagged)].iloc[0]
    for off, key, mk, lab in [(0.22, "onset_N10", "o", "visual onset (10 units)"), (0, "half", "s", "visual half-max"),
                              (-0.22, "chg_onset", "D", "change-signal onset")]:
        v, lo, hi = r[f"{key}_ms"], r[f"{key}_lo"], r[f"{key}_hi"]
        if v is None or not np.isfinite(v):
            continue
        a.plot([lo, hi], [i + off] * 2, color=COLORS[g], lw=1.4)
        a.plot(v, i + off, marker=mk, color=COLORS[g], mfc="white" if mk == "D" else COLORS[g], ms=5.5, ls="none", mew=1.3,
               label=lab if g == "LGd" else None)
a.set_yticks(range(len(regs)), [LABELS[g] for g in regs])
a.set_xlabel("Latency from change flash (ms); median and 95% CI across sessions")
a.set_xlim(0, 160)
a.grid(axis="y", visible=False)
h, l_ = a.get_legend_handles_labels()
for hh in h:
    hh.set_color(INK)
    hh.set_markerfacecolor("white" if hh.get_marker() == "D" else INK)
a.legend(h, l_, loc="lower right", fontsize=7.5)
a.set_title("b  Visual and change-signal latencies by region")
fig.suptitle("Visual onsets: LGd ≈ VISp < higher visual ≈ LP < SC/MRN; the change signal starts at 43–55 ms and LP's reaches half-max first",
             x=0.06, ha="left", fontsize=9.5, fontweight="bold", y=1.03)
save(fig, "fig3_latencies")


# =========================================================== 3. decoding
def group_null(nulls, n_draw=3000):
    """Null distribution of the session-averaged accuracy, pooled over time points."""
    draws = np.mean([n[RNG.integers(0, n.shape[0], n_draw)] for n in nulls], axis=0)  # (n_draw, T)
    return draws


def first_cross(acc, thr, ends, t_min=0.0, run=3):
    above = acc > thr
    for i in np.where(ends >= t_min)[0]:
        if above[i:i + run].all() and i + run <= len(acc):
            return ends[i]
    return np.nan


def half_rise_acc(mu, ends, base, t_max=0.25, run=2):
    """First window end in [0, t_max] where accuracy holds half of its rise from `base` to its
    maximum in [0, t_max] for `run` steps (restricted to before most first licks)."""
    m = np.where((ends >= 0) & (ends <= t_max + 1e-9))[0]
    pk = mu[m].max()
    if pk - base <= 0.01:
        return np.nan
    above = mu - base >= 0.5 * (pk - base)
    for i in m:
        if above[i:i + run].all():
            return ends[i]
    return np.nan


ends = next(iter(D.values()))["ends"]
dec_rows, DC = [], {}
for contrast in ("change", "hitmiss"):
    for N in (10, 20):
        for g in GROUPS:
            for incl in (False, True):
                key = f"{contrast}_{g}_N{N}"
                ss = [s for s in sessions_for(g, incl) if s in D and key in D[s]]
                if len(ss) < 3:
                    continue
                acc = np.array([D[s][key] for s in ss])
                nulls = [D[s][key + "_null"] for s in ss]
                gn = group_null(nulls)
                thr = np.percentile(gn, 99)
                mu = acc.mean(0)
                base = mu[ends <= 0].mean()
                tc = first_cross(mu, thr, ends)
                tc_rel = first_cross(mu - base + 0.5, thr, ends)
                th = half_rise_acc(mu, ends, base)
                # family-wise false-positive rate of the crossing rule on null curves, whole window
                fwer = np.mean([np.isfinite(first_cross(c, thr, ends, t_min=-1)) for c in gn[:1000]])
                bs, bs_rel, bs_half = [], [], []
                for _ in range(500):
                    ix = RNG.integers(0, len(ss), len(ss))
                    gnb = group_null([nulls[i] for i in ix], 600)
                    thb = np.percentile(gnb, 99)
                    mub = acc[ix].mean(0)
                    bs.append(first_cross(mub, thb, ends))
                    bs_rel.append(first_cross(mub - mub[ends <= 0].mean() + 0.5, thb, ends))
                    bs_half.append(half_rise_acc(mub, ends, mub[ends <= 0].mean()))
                # per-session crossings with per-session thresholds
                per = [first_cross(D[s][key], np.percentile(D[s][key + "_null"], 99), ends) for s in ss]
                pm, plo, phi, pn = boot_ci(per)
                r = dict(contrast=contrast, N=N, region=g, include_flagged=incl, n_sessions=len(ss),
                         threshold=thr, pre_acc=base, peak_acc=mu.max(), peak_t_ms=ms(ends[mu.argmax()]),
                         cross_ms=ms(tc), cross_lo=ms(np.nanpercentile(bs, 2.5)), cross_hi=ms(np.nanpercentile(bs, 97.5)),
                         cross_bootfrac=float(np.isfinite(bs).mean()),
                         cross_rel_ms=ms(tc_rel), cross_rel_lo=ms(np.nanpercentile(bs_rel, 2.5)), cross_rel_hi=ms(np.nanpercentile(bs_rel, 97.5)),
                         fwer=fwer, per_session_median_ms=ms(pm), per_session_lo=ms(plo), per_session_hi=ms(phi), per_session_n=pn,
                         half_ms=ms(th), half_lo=ms(np.nanpercentile(bs_half, 2.5)), half_hi=ms(np.nanpercentile(bs_half, 97.5)),
                         acc_at_100ms=float(mu[np.isclose(ends, 0.1)][0]), acc_at_200ms=float(mu[np.isclose(ends, 0.2)][0]),
                         acc_at_250ms=float(mu[np.isclose(ends, 0.25)][0]))
                dec_rows.append(r)
                if not incl:
                    DC[key] = dict(acc=acc, thr=thr, ss=ss, cross=tc if contrast == "change" else tc_rel)
dec = pd.DataFrame(dec_rows)
dec.to_csv(RES / "decoding_onsets.csv", index=False)
SUM["decoding"] = {f"{r.contrast}_{r.region}_N{r.N}{'_withflagged' if r.include_flagged else ''}": r.to_dict() for _, r in dec.iterrows()}
curves = {"ends_ms": (ends * 1000).round(1).tolist()}
for k, v in DC.items():
    curves[k] = dict(mean=v["acc"].mean(0).round(4).tolist(), sem=(v["acc"].std(0, ddof=1) / np.sqrt(len(v["ss"]))).round(4).tolist(),
                     threshold=round(float(v["thr"]), 4), sessions=[int(s) for s in v["ss"]])
json.dump(curves, open(RES / "decoding_curves.json", "w"))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), sharey=False, gridspec_kw=dict(wspace=0.25))
for a, contrast, title in [(ax[0], "change", "a  Change vs preceding flash"), (ax[1], "hitmiss", "b  Hit vs miss (same change flash)")]:
    yoff = 0
    for g in MAIN:
        k = f"{contrast}_{g}_N10"
        if k not in DC:
            continue
        mu, se = DC[k]["acc"].mean(0), DC[k]["acc"].std(0, ddof=1) / np.sqrt(len(DC[k]["ss"]))
        a.plot(ends * 1000, mu, color=COLORS[g], lw=1.7, label=f"{LABELS[g]} ({len(DC[k]['ss'])})")
        a.fill_between(ends * 1000, mu - se, mu + se, color=COLORS[g], alpha=0.13, lw=0)
        tc = DC[k]["cross"]
        if np.isfinite(tc):
            a.plot(tc * 1000, 0.43 + yoff, marker="|", ms=9, mew=2, color=COLORS[g])
        yoff += 0.012
    zero_line(a)
    a.axhline(0.5, color=GRAY, lw=0.9, ls="--")
    a.set_xlabel("End of 50 ms decoding window, from change flash (ms)")
    a.set_title(title)
    a.set_xlim(-150, 750)
    a.legend(loc="lower right", ncol=2, title="10 units per region (n sessions)", title_fontsize=7.5, fontsize=7.5)
ax[0].set_ylabel("Cross-validated accuracy")
fig.suptitle("Change information appears in every region 50–70 ms after the change; hit/miss information grows largest in SC/MRN, before the first lick",
             x=0.08, ha="left", fontsize=9.5, fontweight="bold", y=1.02)
save(fig, "fig4_decoding")

# =========================================================== 4. lick-aligned activity
lick_rows, LK = [], {}
bmask = (tl10 >= -1.0) & (tl10 < -0.7)


def nochange(d, g, kind):
    parts = [(d.get(f"{g}_lick_{kind}_{lab}"), int(d.get(f"n_lick_{lab}", 0))) for lab in ("early", "fa")]
    parts = [(x, n) for x, n in parts if x is not None and n > 0]
    if not parts:
        return None
    return np.nansum([x * n for x, n in parts], 0) / sum(n for _, n in parts)


def ramp_onset(x, t, k=3.0, t_end=-0.02, t_min=-0.7):
    """Earliest time t0 such that x stays beyond baseline +- k SD from t0 until t_end (contiguous run
    ending just before the lick). Returns (t0, sign)."""
    b = x[bmask]
    for sgn in (1, -1):
        y = sgn * (x - b.mean())
        above = y > k * b.std()
        i_end = np.where(t <= t_end)[0][-1]
        if not above[i_end]:
            continue
        i = i_end
        while i - 1 >= 0 and above[i - 1] and t[i - 1] >= t_min:
            i -= 1
        return t[i], sgn
    return np.nan, 0


for g in GROUPS:
    for incl in (False, True):
        ss = sess_list(g, incl)
        res = {}
        for cond in ("hit", "nochange", "fa", "early"):
            tr_ = []
            for s in ss:
                d = P[s]
                x = nochange(d, g, "res") if cond == "nochange" else d.get(f"{g}_lick_res_{cond}")
                if x is None or np.isnan(x[bmask]).all():
                    continue
                tr_.append(x - np.nanmean(x[bmask]))
            if len(tr_) < 3:
                continue
            tr_ = np.array(tr_)
            mu = np.nanmean(tr_, 0)
            t0, sg = ramp_onset(mu, tl10)
            bs = []
            for _ in range(B):
                bb = np.nanmean(tr_[RNG.integers(0, len(tr_), len(tr_))], 0)
                bs.append(ramp_onset(bb, tl10)[0])
            bs = np.array(bs)
            pre = (tl10 >= -0.1) & (tl10 < 0)
            # mean residual in the last 100 ms before the lick, per session
            v = np.nanmean(tr_[:, pre], 1)
            mv, lo, hi, n = boot_ci(v, stat=np.nanmean)
            lick_rows.append(dict(region=g, include_flagged=incl, cond=cond, n_sessions=len(tr_),
                                  ramp_onset_ms=ms(t0), sign=sg, ramp_lo=ms(np.nanpercentile(bs, 2.5)) if np.isfinite(bs).any() else None,
                                  ramp_hi=ms(np.nanpercentile(bs, 97.5)) if np.isfinite(bs).any() else None,
                                  ramp_bootfrac=float(np.isfinite(bs).mean()),
                                  pre100_mean_hz=mv, pre100_lo=lo, pre100_hi=hi))
            if not incl:
                res[cond] = tr_
        if not incl:
            LK[g] = res
lk = pd.DataFrame(lick_rows)
lk.to_csv(RES / "lick_aligned_ramps.csv", index=False)
SUM["lick"] = {f"{r.region}_{r.cond}{'_withflagged' if r.include_flagged else ''}": r.to_dict() for _, r in lk.iterrows()}
SUM["n_lick_events"] = {lab: int(sum(P[s].get(f"n_lick_{lab}", 0) for s in TASK_SESSIONS)) for lab in ("hit", "fa", "early")}
lick_tr = {"t_ms": (tl10 * 1000).round(1).tolist()}
for g, res in LK.items():
    for cond, tr_ in res.items():
        mu, se = mean_sem(tr_)
        lick_tr[f"{g}_{cond}"] = dict(mean=np.round(mu, 3).tolist(), sem=np.round(se, 3).tolist(), n=len(tr_))
json.dump(lick_tr, open(RES / "lick_aligned_residuals.json", "w"))

fig, axs = plt.subplots(2, 4, figsize=(11, 5.0), sharex=True, gridspec_kw=dict(hspace=0.45, wspace=0.32))
xm = (tl10 >= -0.8) & (tl10 <= 0.3)
for a, g in zip(axs.flat, GROUPS):
    c = COLORS[g]
    for cond, ls, lab in [("hit", "-", "hit"), ("nochange", "--", "no-change lick")]:
        if cond not in LK[g]:
            continue
        mu, se = mean_sem(LK[g][cond])
        a.plot(tl10[xm] * 1000, mu[xm], color=c, ls=ls, lw=1.7, label=lab)
        a.fill_between(tl10[xm] * 1000, (mu - se)[xm], (mu + se)[xm], color=c, alpha=0.14, lw=0)
    a.axhline(0, color=GRAY, lw=0.7)
    zero_line(a)
    a.set_title(f"{LABELS[g]}  ({len(LK[g].get('hit', []))} sessions)", fontsize=8)
    if g in ("LGd", "MG"):
        a.set_ylabel("Residual rate (Hz)")
for a in axs[1]:
    a.set_xlabel("Time from first lick (ms)")
axs[0, 0].legend(loc="upper left", handlelength=2.2)
fig.suptitle("Around the first lick (flash-locked responses removed): SC/MRN and posterior thalamus rise ~350 ms before hit and no-change licks;\nvisual cortex and LGd dip just before the lick",
             x=0.08, ha="left", fontsize=9.5, fontweight="bold", y=0.995)
save(fig, "fig5_lick_aligned")

# =========================================================== 4b. repeated flashes followed by a lick vs not
FL = {s: dict(np.load(PER / f"flashlick_{s}.npz")) for s in TASK_SESSIONS if (PER / f"flashlick_{s}.npz").exists()}
fl_rows, FLC, FLD = [], {}, {}
for g in GROUPS:
    for incl in (False, True):
        ss = [s for s in sessions_for(g, incl) if s in FL and f"{g}_psth_lick" in FL[s] and FL[s]["n_lick"] >= 10]
        if len(ss) < 3:
            continue
        dif = np.array([base_sub(FL[s][f"{g}_psth_lick"], tf) - base_sub(FL[s][f"{g}_psth_nolick"], tf) for s in ss])
        e, lo, hi, fr = boot_group_latency(dif, tf, onset_latency, search=(0, 0.3), sustain=0.02)
        r = dict(region=g, include_flagged=incl, n_sessions=len(ss), n_mice=int(SESS.loc[ss, "mouse_id"].nunique()),
                 n_lick_flashes=int(sum(FL[s]["n_lick"] for s in ss)), n_nolick_flashes=int(sum(FL[s]["n_nolick"] for s in ss)),
                 psth_diff_onset_ms=ms(e), psth_diff_lo=ms(lo), psth_diff_hi=ms(hi), psth_diff_bootfrac=fr)
        sd = [s for s in ss if f"{g}_acc" in FL[s]]
        if len(sd) >= 3:
            acc = np.array([FL[s][f"{g}_acc"] for s in sd])
            nulls = [FL[s][f"{g}_null"] for s in sd]
            thr = np.percentile(group_null(nulls), 99)
            mu = acc.mean(0)
            base = mu[ends <= 0].mean()
            tc, th = first_cross(mu - base + 0.5, thr, ends), half_rise_acc(mu, ends, base)
            bs, bsh = [], []
            for _ in range(500):
                ix = RNG.integers(0, len(sd), len(sd))
                thb = np.percentile(group_null([nulls[i] for i in ix], 600), 99)
                mub = acc[ix].mean(0)
                bb = mub[ends <= 0].mean()
                bs.append(first_cross(mub - bb + 0.5, thb, ends))
                bsh.append(half_rise_acc(mub, ends, bb))
            r.update(dec_n=len(sd), threshold=thr, pre_acc=base, acc_at_150ms=float(mu[np.isclose(ends, 0.15)][0]),
                     acc_at_250ms=float(mu[np.isclose(ends, 0.25)][0]),
                     cross_rel_ms=ms(tc), cross_rel_lo=ms(np.nanpercentile(bs, 2.5)), cross_rel_hi=ms(np.nanpercentile(bs, 97.5)),
                     half_ms=ms(th), half_lo=ms(np.nanpercentile(bsh, 2.5)), half_hi=ms(np.nanpercentile(bsh, 97.5)))
            if not incl:
                FLC[g] = dict(acc=acc, ss=sd, cross=tc)
        if not incl:
            FLD[g] = (ss, dif)
        fl_rows.append(r)
fl = pd.DataFrame(fl_rows)
fl.to_csv(RES / "flash_lick.csv", index=False)
SUM["flash_lick"] = {f"{r.region}{'_withflagged' if r.include_flagged else ''}": r.to_dict() for _, r in fl.iterrows()}
fl_lat = np.concatenate([FL[s]["lick_latency"] for s in FL])
SUM["flash_lick_latency_pct"] = [float(x) for x in np.percentile(fl_lat, [5, 25, 50, 75, 95])]
SUM["flash_lick_n"] = [int(sum(FL[s]["n_lick"] for s in FL)), int(sum(FL[s]["n_nolick"] for s in FL))]
json.dump({"t_ms": (tf * 1000).round(1).tolist(), **{g: dict(mean=np.round(v[1].mean(0), 3).tolist(), sessions=[int(x) for x in v[0]]) for g, v in FLD.items()},
           "decoding_ends_ms": (ends * 1000).round(1).tolist(), **{f"dec_{g}": np.round(v["acc"].mean(0), 4).tolist() for g, v in FLC.items()}},
          open(RES / "flash_lick_traces.json", "w"))

FL_REG = ["LGd", "LP", "VISp", "VIS_higher", "SC_MRN", "post_thal"]
fig = plt.figure(figsize=(11, 6.0))
gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.15], hspace=0.5, wspace=0.42)
for i, g in enumerate(FL_REG):
    a = fig.add_subplot(gs[0, i])
    ss = FLD[g][0]
    m = (tf >= -0.05) & (tf <= 0.3)
    for cls, ls in (("lick", "-"), ("nolick", "--")):
        mu, se = mean_sem([base_sub(FL[s][f"{g}_psth_{cls}"], tf) for s in ss])
        a.plot(tf[m] * 1000, mu[m], color=COLORS[g], ls=ls, lw=1.6, label="lick follows" if cls == "lick" else "no lick")
        a.fill_between(tf[m] * 1000, (mu - se)[m], (mu + se)[m], color=COLORS[g], alpha=0.13, lw=0)
    zero_line(a)
    a.set_title(f"{LABELS[g]} ({len(ss)})", fontsize=8.5)
    a.set_xlabel("From flash (ms)")
    if i == 0:
        a.set_ylabel("Δ rate (Hz)")
        a.legend(loc="upper right", fontsize=7, handlelength=2)
a = fig.add_subplot(gs[1, :4])
yoff = 0
for g in FL_REG:
    if g not in FLC:
        continue
    mu, se = FLC[g]["acc"].mean(0), FLC[g]["acc"].std(0, ddof=1) / np.sqrt(len(FLC[g]["ss"]))
    a.plot(ends * 1000, mu, color=COLORS[g], lw=1.7, label=f"{LABELS[g]} ({len(FLC[g]['ss'])})")
    a.fill_between(ends * 1000, mu - se, mu + se, color=COLORS[g], alpha=0.13, lw=0)
    if np.isfinite(FLC[g]["cross"]):
        a.plot(FLC[g]["cross"] * 1000, 0.44 + yoff, marker="|", ms=9, mew=2, color=COLORS[g])
    yoff += 0.01
zero_line(a)
a.axhline(0.5, color=GRAY, lw=0.9, ls="--")
a.set_xlim(-150, 750)
a.set_xlabel("End of 50 ms decoding window, from flash onset (ms)")
a.set_ylabel("Cross-validated accuracy")
a.legend(loc="upper left", ncol=2, fontsize=7.5, title="10 units per region (n sessions)", title_fontsize=7.5)
a.set_title("b  Decoding lick-follows vs no-lick flashes (ticks: rise above pre-flash level)")
a = fig.add_subplot(gs[1, 4:])
a.hist(fl_lat * 1000, bins=np.arange(150, 760, 20), color="#b9b8b3", edgecolor="white", linewidth=0.8)
a.set_xlabel("First lick after the flash (ms)")
a.set_ylabel("Count")
a.set_title(f"c  Lick latency (n = {len(fl_lat)})")
fig.text(0.08, 0.93, "a  Population responses to repeated flashes that are or are not followed by a lick (no image change)", fontsize=9, fontweight="bold")
fig.suptitle("Without any image change, SC/MRN and posterior thalamus already respond more to the flashes the mouse will lick to",
             x=0.08, ha="left", fontsize=9.5, fontweight="bold", y=0.995)
save(fig, "fig5b_flash_lick")

# =========================================================== 5. trial-by-trial link to RT
rho_rows = []
RHO_NAMES = ["mag", "mag_partial", "lat", "lat_partial", "base", "base_partial", "mag_minus_base"]
for g in GROUPS:
    for incl in (False, True):
        ss = [s for s in sess_list(g, incl) if f"{g}_rho" in P[s]]
        if len(ss) < 3:
            continue
        R = np.array([P[s][f"{g}_rho"] for s in ss])
        r = dict(region=g, include_flagged=incl, n_sessions=len(ss))
        for j, nm in enumerate(RHO_NAMES):
            z = np.arctanh(np.clip(R[:, j], -0.99, 0.99))
            m, lo, hi, n = boot_ci(z, stat=np.nanmean)
            from scipy.stats import ttest_1samp, wilcoxon
            p = ttest_1samp(z[np.isfinite(z)], 0).pvalue
            r.update({f"{nm}_rho": np.tanh(m), f"{nm}_lo": np.tanh(lo), f"{nm}_hi": np.tanh(hi), f"{nm}_p": p,
                      f"{nm}_n_neg": int((z < 0).sum())})
        # fast vs slow tertile latency (paired, per session)
        for key in ("onset", "half"):
            f_ = np.array([P[s].get(f"{g}_{key}_fast", np.nan) for s in ss], float)
            sl = np.array([P[s].get(f"{g}_{key}_slow", np.nan) for s in ss], float)
            m, lo, hi, n = boot_ci(sl - f_, stat=np.nanmean)
            r.update({f"{key}_slow_minus_fast_ms": ms(m), f"{key}_smf_lo": ms(lo), f"{key}_smf_hi": ms(hi), f"{key}_smf_n": n})
        rho_rows.append(r)
rho = pd.DataFrame(rho_rows)
rho.to_csv(RES / "rt_correlations.csv", index=False)
SUM["rt"] = {f"{r.region}{'_withflagged' if r.include_flagged else ''}": r.to_dict() for _, r in rho.iterrows()}
SUM["rt_tertile_medians"] = np.nanmedian([P[s]["rt_tertile_median"] for s in TASK_SESSIONS if "rt_tertile_median" in P[s]], 0).tolist()

fig = plt.figure(figsize=(11, 5.6))
gs = fig.add_gridspec(2, 5, height_ratios=[1, 1], hspace=0.55, wspace=0.4)
for i, g in enumerate(MAIN):
    a = fig.add_subplot(gs[0, i])
    ss = [s for s in sess_list(g) if f"{g}_psth_fast" in P[s]]
    m = (tf >= -0.05) & (tf <= 0.3)
    for tert, ls, lw in [("fast", "-", 1.8), ("slow", ":", 1.8)]:
        mu, se = mean_sem([base_sub(P[s][f"{g}_psth_{tert}"], tf) for s in ss])
        a.plot(tf[m] * 1000, mu[m], color=COLORS[g], ls=ls, lw=lw, label=f"{tert} RT")
        a.fill_between(tf[m] * 1000, (mu - se)[m], (mu + se)[m], color=COLORS[g], alpha=0.12, lw=0)
    zero_line(a)
    a.set_title(f"{LABELS[g]} ({len(ss)})", fontsize=8.5)
    a.set_xlabel("From change (ms)")
    if i == 0:
        a.set_ylabel("Δ rate (Hz)")
        a.legend(loc="upper right", fontsize=7, handlelength=2)
a = fig.add_subplot(gs[1, :])
regs = [g for g in GROUPS if g in set(rho.region)]
for i, g in enumerate(regs):
    ss = [s for s in sess_list(g) if f"{g}_rho" in P[s]]
    R = np.array([P[s][f"{g}_rho"] for s in ss])
    r = rho[(rho.region == g) & (~rho.include_flagged)].iloc[0]
    for off, j, nm, mk in [(-0.2, 1, "mag_partial", "o"), (0.0, 3, "lat_partial", "s"), (0.2, 5, "base_partial", "D")]:
        a.plot(np.full(len(R), i + off) + RNG.uniform(-0.04, 0.04, len(R)), R[:, j], ls="none", marker=mk, ms=3, color=COLORS[g], alpha=0.35, mew=0)
        a.plot([i + off] * 2, [r[f"{nm}_lo"], r[f"{nm}_hi"]], color=COLORS[g], lw=1.6)
        a.plot(i + off, r[f"{nm}_rho"], marker=mk, ms=6.5, color=COLORS[g], mfc="white" if mk != "o" else COLORS[g], mew=1.4, ls="none")
a.axhline(0, color=GRAY, lw=0.9)
a.set_xticks(range(len(regs)), [LABELS[g] for g in regs])
a.set_ylabel("Spearman ρ with RT\n(partial: trial time, running)")
a.grid(axis="x", visible=False)
from matplotlib.lines import Line2D  # noqa: E402
a.legend([Line2D([], [], marker=mk, color=INK, mfc=f, ls="none") for mk, f in [("o", INK), ("s", "white"), ("D", "white")]],
         ["early response magnitude", "median spike time 0–150 ms", "pre-change baseline"], loc="lower right", ncol=3, fontsize=7.5)
a.set_title("b  Per-session rank correlations with reaction time (dots: sessions; markers: mean, 95% CI)")
fig.text(0.08, 0.93, "a  Change-aligned PSTHs for the fastest and slowest third of engaged hits", fontsize=9, fontweight="bold")
fig.suptitle("Fast and slow hits share the same early visual response; single-trial correlations with RT are weak (|ρ| ≤ 0.11)",
             x=0.08, ha="left", fontsize=9.5, fontweight="bold", y=0.99)
save(fig, "fig6_rt_link")

# =========================================================== 5b. stimulus- vs lick-locked (RT tertiles)
def half_rise(x, t, base, top, t_hi):
    """Last time before t_hi at which x is still below half-way between its base and top levels."""
    b0, b1 = x[(t >= base[0]) & (t < base[1])].mean(), x[(t >= top[0]) & (t < top[1])].mean()
    if b1 <= b0:
        return np.nan
    half = b0 + 0.5 * (b1 - b0)
    i = np.where(t <= t_hi)[0][-1]
    while i > 0 and x[i] >= half:
        i -= 1
    return t[i + 1] if i + 1 < len(t) else np.nan


TERTS = [("fast", "-", 2.0), ("mid", "--", 1.4), ("slow", ":", 2.0)]
lock_rows = []
fig, axs = plt.subplots(3, 2, figsize=(9.5, 7.2), gridspec_kw=dict(hspace=0.55, wspace=0.25))
for row, g in enumerate(["SC_MRN", "post_thal", "VIS_higher"]):
    ss = [s for s in sess_list(g) if f"{g}_lick_obs_fast" in P[s]]
    rtm = np.nanmedian([P[s]["rt_tertile_median"] for s in ss], 0)
    for col, (frame, t, keyfmt, xl, base, top, t_hi) in enumerate([
            ("change", tf, "{g}_psth_{k}", (-0.1, 0.7), (-0.2, 0.0), None, None),
            ("lick", tl10, "{g}_lick_obs_{k}", (-0.8, 0.2), (-1.0, -0.75), (-0.05, 0.0), -0.05)]):
        a = axs[row, col]
        m = (t >= xl[0]) & (t <= xl[1])
        for j, (k, ls, lw) in enumerate(TERTS):
            tr_ = np.array([P[s][keyfmt.format(g=g, k=k)] for s in ss])
            tr_ = tr_ - tr_[:, (t >= base[0]) & (t < base[1])].mean(1, keepdims=True)
            mu, se = mean_sem(tr_)
            if frame == "change" and g != "VIS_higher":
                mu, se = gauss_smooth(mu, 5), gauss_smooth(se, 5)
            a.plot(t[m] * 1000, mu[m], color=COLORS[g], ls=ls, lw=lw, label=f"{k} (median RT {rtm[j] * 1000:.0f} ms)")
            a.fill_between(t[m] * 1000, (mu - se)[m], (mu + se)[m], color=COLORS[g], alpha=0.08, lw=0)
            if frame == "change":
                a.axvline(rtm[j] * 1000, color=GRAY, ls=ls, lw=0.9)
            if frame == "lick":
                hr = half_rise(mu, t, base, top, t_hi)
                bs = []
                for _ in range(1000):
                    ix = RNG.integers(0, len(ss), len(ss))
                    bs.append(half_rise(tr_[ix].mean(0), t, base, top, t_hi))
                lock_rows.append(dict(region=g, tertile=k, n_sessions=len(ss), rt_median_ms=ms(rtm[j]),
                                      lick_half_rise_ms=ms(hr), lo=ms(np.nanpercentile(bs, 2.5)), hi=ms(np.nanpercentile(bs, 97.5)),
                                      change_frame_ms=ms(rtm[j] + hr) if np.isfinite(hr) else None))
        zero_line(a)
        a.set_xlim(xl[0] * 1000, xl[1] * 1000)
        a.set_xlabel("Time from change flash (ms)" if frame == "change" else "Time from first lick (ms)")
        a.set_ylabel("Δ rate (Hz)")
        a.set_title(f"{LABELS[g]} ({len(ss)} sessions), aligned to {'change' if frame == 'change' else 'first lick'}", fontsize=8.5)
        if col == 0:
            a.legend(loc="upper right", fontsize=7, handlelength=2.2)
lock = pd.DataFrame(lock_rows)
lock.to_csv(RES / "rt_tertile_locking.csv", index=False)
SUM["locking"] = lock.to_dict(orient="records")
fig.suptitle("On hits, SC/MRN and posterior-thalamic activity follows the change: aligned to the lick, its rise shifts with RT (gray lines: tertile median RT)",
             x=0.06, ha="left", fontsize=9.5, fontweight="bold", y=0.995)
save(fig, "fig7_stim_vs_lick_locking")

# =========================================================== 6. cascade
def L(g, key, incl=False):
    r = lat[(lat.region == g) & (lat.include_flagged == incl)].iloc[0]
    return r[f"{key}_ms"], r[f"{key}_lo"], r[f"{key}_hi"]


def Dx(contrast, g, N=10, key="cross"):
    r = dec[(dec.contrast == contrast) & (dec.region == g) & (dec.N == N) & (~dec.include_flagged)]
    if not len(r):
        return None, None, None
    r = r.iloc[0]
    return r[f"{key}_ms"], r[f"{key}_lo"], r[f"{key}_hi"]


rt_med = SUM["beh_rt_median"]
rw_med = SUM["beh_reward_lat_median"]
fl_med = boot_ci([np.median(FL[s]["lick_latency"]) for s in FL])
items = [("Stimulus", None, "Change flash on screen", (0, 0, 0), None)]
S_VIS = "Visual onset (PSTH, 10 units)"
for g in ["LGd", "VISp", "VIS_higher", "LP", "SC_MRN"]:
    items.append((S_VIS, g, LABELS[g], L(g, "onset_N10"), {"LGd": 38, "VISp": 45, "VIS_higher": 49, "SC_MRN": 64}.get(g)))
S_CHG = "Change signal (change − repeat PSTH)"
for g in ["LP", "LGd", "VISp", "VIS_higher"]:
    items.append((S_CHG, g, LABELS[g], L(g, "chg_onset"), None))
S_CDEC = "Change vs repeat decodable (10 units)"
for g in ["LGd", "LP", "VISp", "VIS_higher", "SC_MRN", "post_thal"]:
    v = Dx("change", g)
    if v[0] is not None:
        items.append((S_CDEC, g, LABELS[g], v, {"LP": 52, "LGd": 60, "VISp": 60, "VIS_higher": 62, "SC_MRN": 64}.get(g)))
S_HM = "Hit vs miss above pre-change level (10 units)"
for g in ["LGd", "VISp", "VIS_higher", "LP", "post_thal", "SC_MRN"]:
    v = Dx("hitmiss", g, key="cross_rel")
    if v[0] is not None:
        items.append((S_HM, g, LABELS[g], v, None))
items.append((S_HM, "SC_MRN", "SC/MRN, half-rise", Dx("hitmiss", "SC_MRN", key="half"), 123))
S_FL = "No change: lick vs no-lick flash (from that flash)"
for g in ["SC_MRN", "post_thal", "LP", "VIS_higher", "LGd", "VISp"]:
    r = fl[(fl.region == g) & (~fl.include_flagged)]
    if len(r) and "cross_rel_ms" in r and r.cross_rel_ms.notna().iloc[0]:
        r = r.iloc[0]
        items.append((S_FL, g, LABELS[g], (r.cross_rel_ms, r.cross_rel_lo, r.cross_rel_hi), None))
items.append((S_FL, None, "First lick after that flash", tuple(x * 1000 for x in fl_med[:3]), None))
items.append(("Behaviour (hits)", None, "First lick", tuple(x * 1000 for x in rt_med[:3]), 424))
items.append(("Behaviour (hits)", None, "Reward delivery", tuple(x * 1000 for x in rw_med[:3]), None))
CASCADE_TITLE = "From change to lick: visual onset 31–40 ms, change signal 43–55 ms, outcome information from 50–90 ms (largest in SC/MRN), first lick ~390 ms"
casc = pd.DataFrame([dict(stage=st, region=g, label=lb, median_ms=v[0], lo_ms=v[1], hi_ms=v[2], reference_ms=ref) for st, g, lb, v, ref in items])
SUM["flash_lick_session_median"] = list(fl_med)
casc.to_csv(RES / "cascade.csv", index=False)

n_rows = len(items) + len({it[0] for it in items})
fig, axs = plt.subplots(1, 2, figsize=(10.5, 0.24 * n_rows + 1.3), sharey=True,
                        gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.06))
y = 0
yt, yl, hdr, prev = [], [], [], None
for st, g, lb, v, ref in items:
    if st != prev:
        if prev is not None:
            for a in axs:
                a.axhline(-(y - 0.6), color=GRID, lw=1.0)
        yt.append(-y)
        yl.append(st)
        hdr.append(True)
        y += 1
    c = COLORS.get(g, INK) if g else INK
    for a in axs:
        if v[0] is not None and np.isfinite(v[0]):
            a.plot([v[1], v[2]], [-y, -y], color=c, lw=2.2, solid_capstyle="round")
            a.plot(v[0], -y, "o", color=c, ms=6.5, mec="white", mew=1)
        if ref is not None:
            a.plot(ref, -y, marker="D", ms=5.5, mfc="none", mec=GRAY, mew=1.2, ls="none")
    yt.append(-y)
    yl.append("   " + lb)
    hdr.append(False)
    prev = st
    y += 1
axs[0].set_yticks(yt, yl, fontsize=8)
for t_, h_ in zip(axs[0].get_yticklabels(), hdr):
    if h_:
        t_.set_fontweight("bold")
        t_.set_color(INK)
for a, xl in zip(axs, [(-3, 160), (-10, 620)]):
    a.axvline(0, color=GRAY, lw=0.9)
    a.set_xlim(*xl)
    a.grid(axis="y", visible=False)
    a.set_ylim(-y + 0.4, 0.6)
axs[0].set_title("a  First 160 ms", fontsize=9)
axs[1].set_title("b  Full timeline to the lick", fontsize=9)
axs[0].set_xlabel("Time from change flash onset (ms)")
axs[1].set_xlabel("Time from change flash onset (ms)")
axs[1].plot([], [], marker="D", ms=5.5, mfc="none", mec=GRAY, ls="none", label="Bennett et al. reference")
axs[1].plot([], [], marker="o", ms=6, color=INK, ls="-", lw=2, label="median, 95% CI across sessions")
axs[1].legend(loc="upper right", fontsize=7.5)
fig.subplots_adjust(top=1 - 0.55 / fig.get_figheight())
fig.suptitle(CASCADE_TITLE, x=0.02, ha="left", fontsize=9.5, fontweight="bold", y=1 - 0.12 / fig.get_figheight())
save(fig, "fig8_cascade")

json.dump(SUM, open(RES / "summary.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("figures done")
