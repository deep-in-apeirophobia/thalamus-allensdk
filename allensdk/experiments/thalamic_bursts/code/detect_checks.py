"""Checks on the detection output: thresholds vs return maps, counts, QC vs non-QC units, and
amplitude decrement across burst spikes.

    python detect_checks.py            all checks, figures in figs/, tables in results/

Reads work/returnmaps*, work/units/, work/events/ and the raw spike amplitudes (for each unit's
amplitude floor). Every per-session number uses QC units unless stated.
"""

from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from detect import LOG_EDGES, CLASSIC_SILENCE, find_events, pick_threshold, thalamic_units, windowed_spikes  # noqa: E402
from session import load  # noqa: E402
from style import GRAY, LS, RESULTS, THAL, WORK, color, plt, save  # noqa: E402
from timing import log_timing  # noqa: E402

N_PROC = int(os.environ.get("N_PROC", "4"))
RNG = np.random.default_rng(0)
SEL = pd.read_csv(RESULTS / "sessions_selected.csv").set_index("ecephys_session_id")
FLAGGED = set(SEL.index[SEL.thalamus_histology_flag.astype(bool)])


def sessions():
    return sorted(int(p.stem) for p in (WORK / "events").glob("*.parquet"))


# ------------------------------------------------------------------ thresholds
def threshold_checks():
    thr = json.loads((RESULTS / "thresholds.json").read_text())
    per = {}
    for p in sorted((WORK / "returnmaps").glob("*.npz")):
        with np.load(p) as z:
            per[int(p.stem)] = {g: z[f"qc|group:{g}"] for g in THAL if f"qc|group:{g}" in z.files}
    sids = np.array(sorted(per))
    rows = []
    for g in THAL:
        have = [s for s in sids if g in per[s]]
        # per-session thresholds (where the session alone has enough post-silence ISIs)
        ps = [pick_threshold(per[s][g]) for s in have]
        ok = [r["threshold_s"] * 1e3 for r in ps if r["method"] == "half_height"]
        # bootstrap over sessions of the pooled threshold
        boot = []
        for _ in range(200):
            pick = RNG.choice(have, len(have), replace=True)
            h = sum(per[s][g] for s in pick)
            r = pick_threshold(h)
            boot.append(r["threshold_s"] * 1e3 if r["method"] == "half_height" else np.nan)
        boot = np.array(boot)
        # the same pooled threshold without the histology-flagged sessions
        clean = [s for s in have if s not in FLAGGED]
        r_clean = pick_threshold(sum(per[s][g] for s in clean))
        rows.append(dict(
            group=g, threshold_ms=thr[g]["threshold_s"] * 1e3, method=thr[g]["method"],
            peak_ms=thr[g].get("peak_ms", np.nan), peak_to_background=thr[g].get("peak_to_background", np.nan),
            n_sessions=len(have), boot_lo=np.nanpercentile(boot, 2.5) if np.isfinite(boot).any() else np.nan,
            boot_hi=np.nanpercentile(boot, 97.5) if np.isfinite(boot).any() else np.nan,
            boot_frac_peak=float(np.isfinite(boot).mean()),
            n_sessions_own_peak=len(ok), per_session_median_ms=np.median(ok) if ok else np.nan,
            per_session_iqr_ms=(np.percentile(ok, 75) - np.percentile(ok, 25)) if ok else np.nan,
            threshold_ms_no_flagged=r_clean["threshold_s"] * 1e3, method_no_flagged=r_clean["method"]))
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS / "thresholds_check.csv", index=False)

    with np.load(WORK / "returnmaps_pooled.npz") as z:
        pooled = {g: z[f"qc|group:{g}"] for g in THAL}
    c = (LOG_EDGES[:-1] + LOG_EDGES[1:]) / 2
    # Figure: return maps
    fig, axs = plt.subplots(1, 5, figsize=(13, 2.9), sharey=True)
    for ax, g in zip(axs, THAL):
        h = pooled[g].astype(float)
        h = h / h.sum()
        im = ax.pcolormesh(LOG_EDGES, LOG_EDGES, np.log10(h.T + 1e-9), cmap="Blues", vmin=-6.5,
                           vmax=np.log10(h.max()), rasterized=True)
        t = np.log10(thr[g]["threshold_s"])
        ax.axvline(np.log10(CLASSIC_SILENCE), color=GRAY, lw=1, ls=":")
        ax.axhline(t, color=color(g), lw=1.5)
        ax.axvline(t, color=color(g), lw=1.5, ls="--")
        ticks = [-3, -2, -1, 0, 1]
        ax.set_xticks(ticks, ["1", "10", "100", "1000", "10$^4$"])
        ax.set_yticks(ticks, ["1", "10", "100", "1000", "10$^4$"])
        ax.set_xlim(-3.3, 1.2), ax.set_ylim(-3.3, 1.2)
        ax.set_title(f"{g}: threshold {thr[g]['threshold_s']*1e3:.1f} ms ({thr[g]['method']})")
        ax.set_xlabel("preceding ISI (ms)")
        ax.grid(False)
    axs[0].set_ylabel("following ISI (ms)")
    cb = fig.colorbar(im, ax=axs, shrink=0.8, pad=0.01)
    cb.set_label("log$_{10}$ fraction of ISI pairs")
    fig.suptitle("ISI return maps (QC units, 75 sessions): an LTS cluster (long silence, then a 2-6 ms ISI) "
                 "is clear in LGd, LP and MG; solid line = intraburst threshold, dotted = 100 ms", y=1.04, fontsize=9.5)
    save(fig, "fig01_return_maps")

    # Figure: ISI density after >= 100 ms silence
    width_ms = np.diff(10 ** LOG_EDGES) * 1e3
    ms = 10 ** c * 1e3
    fig, axs = plt.subplots(1, 5, figsize=(13, 2.6))
    dens_rows = []
    for ax, g in zip(axs, THAL):
        cnt = pooled[g][c >= np.log10(CLASSIC_SILENCE)].sum(axis=0).astype(float)
        dens = cnt / width_ms
        dens = dens / dens.sum()
        sel = (ms >= 0.5) & (ms <= 100)
        ax.plot(ms[sel], dens[sel], color=color(g), ls=LS[g])
        bg = np.median(dens[(ms >= 15) & (ms <= 40)])
        ax.axhline(bg, color=GRAY, lw=1, ls=":")
        thr_ms = thr[g]["threshold_s"] * 1e3
        ax.axvline(thr_ms, color="k", lw=1)
        ax.text(thr_ms * 1.1, ax.get_ylim()[1] * 0.9, f"{thr_ms:.1f} ms", fontsize=8, va="top")
        ax.set_xscale("log")
        ax.set_xlabel("first ISI after ≥100 ms silence (ms)")
        r = tab.set_index("group").loc[g]
        ci = f"CI {r.boot_lo:.1f}-{r.boot_hi:.1f}" if np.isfinite(r.boot_lo) else "no peak"
        ax.set_title(f"{g} ({ci})")
        for m_, d_ in zip(ms[sel], dens[sel]):
            dens_rows.append(dict(group=g, isi_ms=m_, density=d_))
    axs[0].set_ylabel("density per ms (normalised)")
    fig.suptitle("Post-silence ISI density: a burst peak at 2-4 ms sits on a flat tonic floor (dotted); "
                 "the threshold is the half-height crossing (bootstrap 95% CI over sessions)", y=1.05, fontsize=9.5)
    save(fig, "fig02_isi_density")
    pd.DataFrame(dens_rows).to_csv(RESULTS / "isi_density_post_silence.csv", index=False)
    return tab


# ------------------------------------------------------------------ per-session pass
AMP_COLS = [f"amp_{k}" for k in range(1, 10)]


def session_pass(sid: int):
    """Per-unit amplitude floor and per-position amplitude of burst spikes for one session."""
    s = load(sid)
    lo, hi = s.analysis_window()
    units = thalamic_units(s)
    thr = json.loads((RESULTS / "thresholds.json").read_text())
    urows = []
    for uid, row in units.iterrows():
        t, amp, _ = windowed_spikes(s, uid, lo, hi)
        if len(t) < 100 or not np.isfinite(amp).any():
            continue
        first, last, _ = find_events(t, thr.get(row.group, {}).get("threshold_s", 0.004))
        n = last - first + 1
        in_ev = np.zeros(len(t), bool)
        if len(first):
            in_ev[np.repeat(first, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)] = True
        ref = np.nanmedian(amp[~in_ev])
        urows.append(dict(session=sid, unit_id=int(uid), amp_ref=ref,
                          floor_p01=np.nanpercentile(amp, 0.1) / ref, floor_p1=np.nanpercentile(amp, 1) / ref,
                          floor_p5=np.nanpercentile(amp, 5) / ref))
    uf = pd.DataFrame(urows)
    cols = ["unit_id", "group", "qc", "n_spikes", "lts_classic", "invalid", "block", "amp_last",
            "pre_censored", "post_censored"] + AMP_COLS
    ev = pd.read_parquet(WORK / "events" / f"{sid}.parquet", columns=cols)
    ev = ev[ev.qc & ~ev.invalid & (ev.block != "between")]
    ev = ev.merge(uf[["unit_id", "floor_p1"]], on="unit_id", how="inner")
    ev["nclass"] = np.clip(ev.n_spikes, 2, 7)
    out = []
    for (g, nc, lts), sub in ev.groupby(["group", "nclass", "lts_classic"], observed=True):
        if len(sub) < 20:
            continue
        for k in range(1, min(nc, 9) + 1):
            a = sub[f"amp_{k}"].to_numpy()
            ok = np.isfinite(a)
            out.append(dict(session=sid, group=g, nclass=nc, lts=lts, pos=k, n=int(ok.sum()),
                            amp_median=float(np.median(a[ok])),
                            near_floor=float(np.mean(a[ok] < 1.1 * sub.floor_p1.to_numpy()[ok]))))
        a = sub.amp_last.to_numpy()
        out.append(dict(session=sid, group=g, nclass=nc, lts=lts, pos=99, n=len(a),
                        amp_median=float(np.nanmedian(a)),
                        near_floor=float(np.nanmean(a < 1.1 * sub.floor_p1.to_numpy()))))
    return uf, pd.DataFrame(out)


def _pass(sid):
    with log_timing("detect_checks_session", session=sid):
        return session_pass(sid)


# ------------------------------------------------------------------ counts and QC
def units_table() -> pd.DataFrame:
    u = pd.concat([pd.read_parquet(p) for p in sorted((WORK / "units").glob("*.parquet"))], ignore_index=True)
    dur = u.n_spikes / u.rate_hz.replace(0, np.nan)
    u["duration_s"] = dur.groupby(u.session).transform("max")
    u["event_rate_hz"] = u.n_events / u.duration_s
    u["lts_rate_hz"] = u.n_lts / u.duration_s
    u["flagged"] = u.session.isin(FLAGGED)
    return u


def count_checks(u: pd.DataFrame):
    q = u[u.qc & ~u.flagged]
    per = q.groupby(["session", "group"]).agg(
        n_units=("unit_id", "size"), events=("n_events", "sum"), lts=("n_lts", "sum"),
        event_rate_hz=("event_rate_hz", "mean"), lts_rate_hz=("lts_rate_hz", "mean"),
        rate_hz=("rate_hz", "mean"), event_spike_fraction=("event_spike_fraction", "mean"),
        lts_spike_fraction=("lts_spike_fraction", "mean")).reset_index()
    per.to_csv(RESULTS / "counts_per_session_region.csv", index=False)

    def ci(x):
        x = np.asarray(x, float)
        b = [RNG.choice(x, len(x)).mean() for _ in range(2000)]
        return np.percentile(b, [2.5, 97.5])

    rows = []
    for g in THAL:
        sub = per[per.group == g]
        r = dict(group=g, n_sessions=len(sub), n_units=int(sub.n_units.sum()),
                 events_total=int(sub.events.sum()), lts_total=int(sub.lts.sum()))
        for m in ("rate_hz", "event_rate_hz", "lts_rate_hz", "event_spike_fraction", "lts_spike_fraction"):
            lo, hi = ci(sub[m])
            r[m] = sub[m].mean()
            r[m + "_lo"], r[m + "_hi"] = lo, hi
        rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS / "counts_per_region.csv", index=False)
    return per, tab


def qc_checks(u: pd.DataFrame):
    u = u[~u.flagged & (u.n_spikes >= 100)].copy()
    rows, stats_rows = [], []
    for (sid, g), sub in u.groupby(["session", "group"]):
        a, b = sub[sub.qc], sub[~sub.qc]
        if len(a) >= 2 and len(b) >= 2:
            rows.append(dict(session=sid, group=g, n_qc=len(a), n_fail=len(b),
                             **{f"{m}_{k}": x[m].median() for k, x in (("qc", a), ("fail", b))
                                for m in ("event_rate_hz", "lts_rate_hz", "lts_spike_fraction",
                                          "event_spike_fraction", "rate_hz")}))
    pr = pd.DataFrame(rows)
    pr.to_csv(RESULTS / "qc_vs_fail_paired.csv", index=False)
    for g in THAL + ["all"]:
        sub = pr if g == "all" else pr[pr.group == g]
        for m in ("event_rate_hz", "lts_rate_hz", "lts_spike_fraction", "event_spike_fraction", "rate_hz"):
            if len(sub) < 5:
                continue
            d = np.log10(sub[f"{m}_fail"] + 1e-4) - np.log10(sub[f"{m}_qc"] + 1e-4)
            p = stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0
            bt = [RNG.choice(d.to_numpy(), len(d)).mean() for _ in range(2000)]
            stats_rows.append(dict(group=g, measure=m, n_pairs=len(sub),
                                   ratio_fail_over_qc=10 ** d.mean(), lo=10 ** np.percentile(bt, 2.5),
                                   hi=10 ** np.percentile(bt, 97.5), p=p))
    st = pd.DataFrame(stats_rows)
    st["q_fdr"] = multipletests(st.p, method="fdr_bh")[1]
    st.to_csv(RESULTS / "qc_vs_fail_stats.csv", index=False)

    # which criterion: rank correlation of burstiness with each QC metric, within session x group
    crit = []
    for m in ("amplitude_cutoff", "isi_violations", "presence_ratio"):
        rhos = []
        for (sid, g), sub in u[u.quality == "good"].groupby(["session", "group"]):
            if len(sub) >= 8 and sub[m].nunique() > 2:
                rhos.append(stats.spearmanr(sub.lts_spike_fraction, sub[m]).statistic)
        rhos = np.array([r for r in rhos if np.isfinite(r)])
        bt = [RNG.choice(rhos, len(rhos)).mean() for _ in range(2000)]
        crit.append(dict(metric=m, mean_rho=rhos.mean(), lo=np.percentile(bt, 2.5), hi=np.percentile(bt, 97.5),
                         n_session_groups=len(rhos), p=stats.wilcoxon(rhos).pvalue))
    good = u[u.quality == "good"]
    fails = dict(
        amplitude_cutoff=float((good.amplitude_cutoff >= 0.1).mean()),
        isi_violations=float((good.isi_violations >= 0.5).mean()),
        presence_ratio=float((good.presence_ratio <= 0.9).mean()),
        quality_not_good=float((u.quality != "good").mean()))
    crit = pd.DataFrame(crit)
    crit.to_csv(RESULTS / "qc_criterion_correlation.csv", index=False)
    (RESULTS / "qc_fail_fractions.json").write_text(json.dumps(fails, indent=1))

    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, m, lab in zip(axs[:2], ("event_rate_hz", "lts_spike_fraction"),
                          ("candidate events per s per unit", "LTS spike fraction")):
        for i, g in enumerate(THAL):
            sub = pr[pr.group == g]
            if not len(sub):
                continue
            x = np.array([i - 0.17, i + 0.17])
            for _, r in sub.iterrows():
                ax.plot(x, [r[f"{m}_qc"], r[f"{m}_fail"]], color=color(g), alpha=0.35, lw=0.8)
            ax.plot(x, [sub[f"{m}_qc"].median(), sub[f"{m}_fail"].median()], color="k", lw=2)
        ax.set_xticks(range(5), THAL, rotation=20)
        ax.set_yscale("log")
        ax.set_ylabel(lab)
        ax.set_title(f"{lab}: QC (left) vs failing (right)\nper session median, black = median")
    ax = axs[2]
    ax.barh(crit.metric, crit.mean_rho, xerr=[crit.mean_rho - crit.lo, crit.hi - crit.mean_rho], color=GRAY)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Spearman ρ with LTS spike fraction\n(mean over session × region, 95% CI)")
    ax.set_title("Which QC metric tracks burstiness")
    fig.tight_layout()
    save(fig, "fig04_qc_vs_fail")
    return pr, st, crit


def amplitude_fig(amp: pd.DataFrame, uf: pd.DataFrame):
    amp = amp[~amp.session.isin(FLAGGED)]
    amp.to_csv(RESULTS / "amp_by_position_session.csv", index=False)
    # per-session medians, then mean across sessions with bootstrap CI
    a = amp[(amp.pos < 99) & amp.lts].groupby(["group", "nclass", "pos"])
    summ = a.agg(amp=("amp_median", "mean"), near=("near_floor", "mean"), n_sessions=("session", "nunique")).reset_index()
    summ.to_csv(RESULTS / "amp_by_position.csv", index=False)
    fl = uf.floor_p1.median()
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    for g in ["LGd", "LP", "MG", "post_thal"]:
        for nc, alpha in ((3, 0.45), (5, 0.7), (7, 1.0)):
            sub = summ[(summ.group == g) & (summ.nclass == nc) & (summ.n_sessions >= 5)]
            if len(sub):
                axs[0].plot(sub.pos, sub.amp, color=color(g), alpha=alpha, marker="o", ms=3,
                            label=f"{g}, n={nc}{'+' if nc == 7 else ''}" if nc == 7 else None)
                axs[1].plot(sub.pos, sub.near * 100, color=color(g), alpha=alpha, marker="o", ms=3)
    axs[0].axhline(fl, color=GRAY, ls=":", lw=1)
    axs[0].text(1, fl + 0.02, f"median unit floor (1st pct.) {fl:.2f}", fontsize=8, color=GRAY)
    axs[0].axhline(1, color=GRAY, lw=0.8)
    axs[0].set_xlabel("spike position in burst")
    axs[0].set_ylabel("amplitude / unit median (outside bursts)")
    axs[0].set_title("LTS bursts: amplitude falls with each spike\n(light → dark: 3, 5, ≥7-spike bursts)")
    axs[0].legend(fontsize=7)
    axs[1].set_xlabel("spike position in burst")
    axs[1].set_ylabel("% spikes within 10% of unit floor")
    axs[1].set_title("Late burst spikes approach the detection floor")
    fig.tight_layout()
    save(fig, "fig05_amplitude_decrement")
    return summ


def main():
    with log_timing("detect_checks"):
        tab = threshold_checks()
        print(tab.to_string())
        u = units_table()
        u.to_parquet(RESULTS / "units_all.parquet", compression="zstd")
        per, ctab = count_checks(u)
        print(ctab.to_string())
        pr, st, crit = qc_checks(u)
        print(st.to_string()); print(crit.to_string())
        with Pool(N_PROC) as pool:
            res = pool.map(_pass, sessions())
        uf = pd.concat([r[0] for r in res], ignore_index=True)
        amp = pd.concat([r[1] for r in res], ignore_index=True)
        uf.to_parquet(RESULTS / "unit_amp_floor.parquet")
        summ = amplitude_fig(amp, uf)
        print(summ[summ.nclass == 5].to_string())


if __name__ == "__main__":
    main()
