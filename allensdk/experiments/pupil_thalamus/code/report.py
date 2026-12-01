"""Build the figures, summary tables and report.html from the per-session results.

Reads results/{coupling,lags,bursts,flashes}_<sid>.csv, results/audit_<sid>.json,
results/example.csv and results/sessions_selected.csv (all written by analyze.py, except
the session table, which is copied from /data/vbn), and writes:

  results/01_..07_*.png       the seven figures
  results/*.csv               session- and region-level tables behind the figures and text
  results/figure_manifest.json
  results/summary.html        compact SVG version of the main summary
  report.html                 the self-contained report

Sessions are the unit of replication. Primary results exclude the sessions with a thalamus
histology flag; histology_sensitivity.csv shows what changes when they are included.
"""

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import base64
import json
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"

GROUPS = ["LGd", "LP", "MG", "post_thal", "other_thal", "VISp", "VIS_higher", "SC_MRN", "hippocampus"]
CORE = ["LGd", "LP", "VISp", "VIS_higher"]
COLORS = {
    "LGd": "#2a78d6",
    "LP": "#eb6834",
    "MG": "#e87ba4",
    "post_thal": "#6250d6",
    "other_thal": "#6250d6",
    "VISp": "#1baf7a",
    "VIS_higher": "#eda100",
    "SC_MRN": "#008300",
    "hippocampus": "#e34948",
}
GRAY = "#8a8984"
N_BOOTSTRAP = 3000

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.15,
        "lines.linewidth": 1.7,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
    }
)

# One generator draws every bootstrap resample and the jitter in the dot plots. The exact CI
# values therefore depend on the order of the calls in this script; keep it to reproduce them.
rng = np.random.default_rng(1101)


@lru_cache(maxsize=None)
def _bootstrap(values):
    a = np.asarray(values, float)
    if not len(a):
        return np.nan, np.nan, np.nan
    means = np.mean(rng.choice(a, (N_BOOTSTRAP, len(a))), axis=1)
    return np.mean(a), *np.quantile(means, [0.025, 0.975])


def mean_ci(values):
    """Mean and 95% percentile-bootstrap CI, ignoring NaN. The same values give the same CI."""
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    return _bootstrap(tuple(sorted(a)))


def fmt(values, scale=1, digits=3):
    """'mean [95% CI lo, hi]', with every number multiplied by `scale`."""
    m, lo, hi = mean_ci(values)
    return f"{m * scale:.{digits}f} [95% CI {lo * scale:.{digits}f}, {hi * scale:.{digits}f}]"


def prose(text):
    """Join a paragraph wrapped across source lines into one line."""
    return " ".join(text.split())


def paragraph(text):
    return f"<p>{prose(text)}</p>"


def read_results(prefix):
    return pd.concat([pd.read_csv(p) for p in sorted(RESULTS.glob(f"{prefix}_*.csv"))], ignore_index=True)


def session_coupling_table(units):
    """Per session, region, context, mode and signal: median unit r, the fractions of units
    with significant positive and negative coupling (BH q < 0.05), and the unit count."""
    x = units.copy()
    x["positive"] = (x.q < 0.05) & (x.r > 0)
    x["negative"] = (x.q < 0.05) & (x.r < 0)
    return (
        x.groupby(["session", "group", "context", "mode", "signal"])
        .agg(
            median_r=("r", "median"),
            positive=("positive", "mean"),
            negative=("negative", "mean"),
            n_units=("unit", "size"),
        )
        .reset_index()
    )


# --- Load results -----------------------------------------------------------------------------

sessions = pd.read_csv(RESULTS / "sessions_selected.csv")
flagged = sessions.loc[sessions.thalamus_histology_flag, "ecephys_session_id"].tolist()
audits = pd.DataFrame([json.loads(p.read_text()) for p in sorted(RESULTS.glob("audit_*.json"))])
clean_audits = audits[~audits.session.isin(flagged)]
n_sessions = len(clean_audits)
n_mice = clean_audits.mouse.nunique()

coupling_all = read_results("coupling")
coupling = coupling_all[~coupling_all.session.isin(flagged)]
lags = read_results("lags")
lags = lags[~lags.session.isin(flagged)]
bursts = read_results("bursts")
bursts = bursts[~bursts.session.isin(flagged)]
flashes = read_results("flashes")
flashes = flashes[~flashes.session.isin(flagged)]

# --- Session- and region-level tables --------------------------------------------------------

session_coupling = session_coupling_table(coupling)
session_coupling_all = session_coupling_table(coupling_all)
session_coupling.to_csv(RESULTS / "session_coupling_summary.csv", index=False)
session_coupling_all.to_csv(RESULTS / "session_coupling_including_flagged.csv", index=False)

peak_lags = lags[lags.peak].copy()
peak_lags.to_csv(RESULTS / "session_peak_lags.csv", index=False)


def coupling_summary(group, context="all", mode="raw", signal="pupil", table=session_coupling):
    """Session rows of one region in one context, mode and signal."""
    return table[
        (table.group == group)
        & (table.context == context)
        & (table["mode"] == mode)
        & (table.signal == signal)
    ]


def all_lag_peaks(group):
    return peak_lags[(peak_lags.group == group) & (peak_lags.context == "all")]


main_rows = session_coupling[
    (session_coupling.context == "all")
    & (session_coupling["mode"] == "raw")
    & (session_coupling.signal == "pupil")
]

region_rows = []
for g in GROUPS:
    rows = coupling_summary(g)
    peaks = all_lag_peaks(g)
    row = dict(
        group=g,
        n_boundary_peak=int((abs(peaks.lag_s) == 10).sum()),
        n_sessions=len(rows),
        n_mice=sessions[sessions.ecephys_session_id.isin(rows.session)].mouse_id.nunique(),
        n_units=rows.n_units.sum(),
    )
    for name, values in [
        ("median_r", rows.median_r),
        ("positive", rows.positive),
        ("negative", rows.negative),
        ("lag_s", peaks.lag_s),
    ]:
        row[name], row[name + "_lo"], row[name + "_hi"] = mean_ci(values)
    region_rows.append(row)
region_summary = pd.DataFrame(region_rows)
region_summary.to_csv(RESULTS / "region_summary.csv", index=False)

# --- Figures ----------------------------------------------------------------------------------

figure_manifest = []


def save_figure(fig, name, caption):
    """Save the PNG to results/ and return it as an inline <figure> for the report."""
    fig.tight_layout()
    path = RESULTS / f"{name}.png"
    fig.savefig(path, dpi=135, bbox_inches="tight")
    plt.close(fig)
    caption = prose(caption)
    figure_manifest.append((name, caption))
    png = base64.b64encode(path.read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{png}"><figcaption>{caption}</figcaption></figure>'


def dot_plot(ax, table, value, title, xlabel, groups=GROUPS):
    """One row per region: jittered session dots, with the mean and bootstrap 95% CI on top."""
    for j, g in enumerate(groups):
        a = table[table.group == g][value].to_numpy()
        m, lo, hi = mean_ci(a)
        jitter = rng.uniform(-0.10, 0.10, len(a))
        ax.scatter(a, np.full(len(a), j) + jitter, s=9, color=COLORS[g], alpha=0.35)
        ax.errorbar(m, j, xerr=[[max(0, m - lo)], [max(0, hi - m)]], fmt="o", color=COLORS[g], capsize=3)
    ax.set(yticks=range(len(groups)), yticklabels=groups, xlabel=xlabel, title=title)
    ax.invert_yaxis()
    ax.axvline(0, color=GRAY, lw=1)


# Figure 1: which regions track pupil size
fig, axs = plt.subplots(1, 4, figsize=(15, 5), sharey=True)
panels = [
    ("median_r", "Population-wide coupling differs by region", "Session median Pearson r"),
    ("positive", "Significantly positive units", "Fraction of units, FDR < 0.05"),
    ("negative", "Significantly negative units", "Fraction of units, FDR < 0.05"),
]
for ax, (value, title, xlabel) in zip(axs[:3], panels):
    dot_plot(ax, main_rows, value, title, xlabel)
dot_plot(
    axs[3],
    peak_lags[peak_lags.context == "all"],
    "lag_s",
    "Timing is heterogeneous",
    "Peak lag (s); positive = neural lead",
)
axs[3].set_xlim(-11, 11)
fig_main = save_figure(
    fig,
    "01_region_summary",
    """Primary analysis excludes all three histology-flagged sessions for every region, giving
    paired comparisons. Dots are sessions; large markers and bars are equal-session means and
    bootstrap 95% CIs. Coupling uses active, long spontaneous and passive blocks; significance
    uses 199 circular shifts and BH FDR within each session, context, mode and signal. Peak lag
    maximizes absolute population correlation over ±10 s; a boundary peak is unresolved.
    Region-specific n appears in the table below.""",
)

# Figure 2: example traces, 180 s starting a third of the way into the active block
example = pd.read_csv(RESULTS / "example.csv")
active = example[(example.block == 0) & example.pupil.notna()]
start = float(active.iloc[len(active) // 3].time)
window = example[(example.time >= start) & (example.time < start + 180)]
fig, axs = plt.subplots(5, 1, figsize=(12, 8), sharex=True)
traces = [
    ("pupil", "Pupil area (z)", "#555555"),
    ("speed", "Running (cm/s)", GRAY),
    ("LGd", "LGd (spikes/s/unit)", COLORS["LGd"]),
    ("LP", "LP (spikes/s/unit)", COLORS["LP"]),
    ("VISp", "VISp (spikes/s/unit)", COLORS["VISp"]),
]
for ax, (column, ylabel, color) in zip(axs, traces):
    ax.plot(window.time - start, window[column], color=color)
    ax.set_ylabel(ylabel)
    ax.axvline(0, color=GRAY, lw=0.8)
axs[0].set_title("Pupil, movement and population firing fluctuate together in an example active block")
axs[-1].set_xlabel("Time from example start (s)")
fig_example = save_figure(
    fig,
    "02_example",
    f"""Example from session {int(audits.sort_values("session").iloc[0].session)}. Each panel has
    its own scale; population rates are means across QC-passing units. Gaps remain after long
    tracking losses. This trace illustrates covariation, not causal influence.""",
)

# Figure 3: unit-level distributions
fig, axs = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
for ax, signal in zip(axs, ["pupil", "derivative"]):
    data = [
        coupling[
            (coupling.group == g)
            & (coupling.context == "all")
            & (coupling["mode"] == "raw")
            & (coupling.signal == signal)
        ].r.to_numpy()
        for g in GROUPS
    ]
    boxes = ax.boxplot(data, vert=False, labels=GROUPS, showfliers=False, patch_artist=True)
    for box, g in zip(boxes["boxes"], GROUPS):
        box.set_facecolor(COLORS[g])
        box.set_alpha(0.6)
    ax.axvline(0, color=GRAY)
    ax.set_xlabel("Unit Pearson r")
    ax.set_title("Pupil size" if signal == "pupil" else "Pupil derivative")
    ax.invert_yaxis()
fig_distribution = save_figure(
    fig,
    "03_distributions",
    """Boxes show pooled unit medians and quartiles; whiskers are 1.5 IQR. They describe unit
    heterogeneity and are not independent replicates. The session-based estimates and
    uncertainty in the main figure support inference. Derivative units are pupil z-score/s
    before correlation.""",
)

# Figure 4: raw, stationary and running-adjusted coupling in each block
MODES = ["raw", "stationary", "partial"]
MARKERS = ["o", "s", "^"]
fig, axs = plt.subplots(1, 3, figsize=(15, 6), sharey=True)
for ax, context in zip(axs, ["active", "spontaneous", "passive"]):
    for j, g in enumerate(GROUPS):
        for k, mode in enumerate(MODES):
            m, lo, hi = mean_ci(coupling_summary(g, context, mode).median_r)
            ax.errorbar(
                m,
                j + (k - 1) * 0.19,
                xerr=[[max(0, m - lo)], [max(0, hi - m)]],
                fmt=MARKERS[k],
                color=COLORS[g],
                capsize=2,
                ms=4,
            )
    ax.set(
        yticks=range(len(GROUPS)),
        yticklabels=GROUPS,
        xlabel="Mean session median Pearson r",
        title=context.capitalize(),
    )
    ax.axvline(0, color=GRAY)
    ax.invert_yaxis()
axs[0].legend(
    [Line2D([], [], marker=m, color="gray", linestyle="") for m in MARKERS],
    ["Raw", "Stationary <2 cm/s", "Running-adjusted"],
    fontsize=8,
)
fig_controls = save_figure(
    fig,
    "04_controls",
    """Equal-session means with bootstrap 95% CIs. Partial correlation removes intercept, running
    speed, speed squared and block indicators from both firing and pupil. Stationary analysis
    selects 1-s bins with mean speed <2 cm/s. The spontaneous analysis uses the approximately
    5-minute block 3; the 10-s block 1 is too short for a slow-signal shift null. Tables retain
    n_bins and n_units for each context.""",
)

# Figure 5: population correlation with pupil as a function of lag
fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, context in zip(axs, ["active", "spontaneous", "passive"]):
    for g in CORE:
        curve = lags[(lags.group == g) & (lags.context == context)].groupby("lag_s").r.agg(["mean", "sem"])
        ax.plot(curve.index, curve["mean"], label=g, color=COLORS[g])
        ax.fill_between(
            curve.index,
            curve["mean"] - curve["sem"],
            curve["mean"] + curve["sem"],
            color=COLORS[g],
            alpha=0.12,
        )
    ax.axvline(0, color=GRAY)
    ax.axhline(0, color=GRAY, lw=0.6)
    ax.set(xlabel="Lag (s); positive = neural lead", title=context.capitalize())
axs[0].set_ylabel("Population Pearson r")
axs[-1].legend(fontsize=8)
fig_timing = save_figure(
    fig,
    "05_timing",
    """Curves average population correlations across sessions; shading is ±1 SEM. At positive
    lag, firing at time t is correlated with pupil at t+lag. Lag pairs stay in the same block
    and exclude tracking gaps and invalid bins. The peak CI summarizes variability of session
    peaks, not the precision of a single biological delay. A broad or endpoint maximum cannot
    establish a specific 1-s lead.""",
)

# Figure 6: burst fraction by pupil size and phase (units averaged within session)
session_bursts = (
    bursts.groupby(["session", "group", "context", "factor", "level"]).fraction.mean().reset_index()
)
session_bursts.to_csv(RESULTS / "session_burst_summary.csv", index=False)
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
burst_panels = [
    ("size", ["small", "middle", "large"], "Burst fraction falls with pupil size"),
    ("phase", ["constriction", "stable", "dilation"], "Constriction favors burst spikes"),
]
for ax, (factor, levels, title) in zip(axs, burst_panels):
    for k, g in enumerate(["LGd", "LP"]):
        means, below, above = [], [], []
        for level in levels:
            rows = session_bursts[
                (session_bursts.group == g)
                & (session_bursts.context == "all")
                & (session_bursts.factor == factor)
                & (session_bursts.level == level)
            ]
            m, lo, hi = mean_ci(rows.fraction)
            means.append(100 * m)
            below.append(100 * (m - lo))
            above.append(100 * (hi - m))
        ax.errorbar(
            np.arange(3) + (k - 0.5) * 0.05,
            means,
            yerr=[below, above],
            fmt="o-",
            color=COLORS[g],
            label=g,
            capsize=3,
        )
    ax.set(xticks=range(3), xticklabels=levels, ylabel="Burst spikes (% of all spikes)", title=title)
    ax.legend()
fig_bursts = save_figure(
    fig,
    "06_bursts",
    """Per unit, burst fraction is the number of spikes in bursts divided by all spikes in
    eligible bins. Units are averaged within session; markers average sessions with bootstrap
    95% CIs. A burst begins after ≥100 ms silence and contains ≥2 spikes separated by ≤4 ms.
    Size groups are session thirds. Dilation requires derivative >0.05 z/s; constriction
    requires <−0.05 z/s. Stable bins lie between these thresholds. All eligible blocks are
    combined here; block-specific results are in the CSV files.""",
)

# Figure 7: flash-evoked responses and pupil gain models
session_flashes = flashes.drop_duplicates(["session", "group"]).copy()
session_flashes["cv_difference"] = session_flashes.mse_multiplicative - session_flashes.mse_additive
session_flashes.to_csv(RESULTS / "session_flash_models.csv", index=False)
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
for g in CORE:
    means, below, above = [], [], []
    for q in range(3):
        rows = flashes[(flashes.group == g) & (flashes["quantile"] == q)]
        m, lo, hi = mean_ci(rows.response_hz - rows.baseline_hz)
        means.append(m)
        below.append(m - lo)
        above.append(hi - m)
    axs[0].errorbar(range(3), means, yerr=[below, above], fmt="o-", label=g, color=COLORS[g], capsize=3)
axs[0].set(
    xticks=range(3),
    xticklabels=["Small", "Middle", "Large"],
    xlabel="Preflash pupil tertile",
    ylabel="Evoked minus baseline (spikes/s/unit)",
    title="Descriptive pupil split",
)
axs[0].legend(fontsize=8)
dot_plot(
    axs[1],
    session_flashes,
    "pupil_slope",
    "Image- and running-adjusted effect",
    "Evoked-rate slope (spikes/s/unit per pupil z)",
    groups=CORE,
)
dot_plot(
    axs[2],
    session_flashes,
    "cv_difference",
    "Gain models have similar predictive error",
    "MSE multiplicative − additive (Hz²)",
    groups=CORE,
)
fig_flashes = save_figure(
    fig,
    "07_flashes",
    """Active natural-image flashes, excluding omissions. Response is 30–250 ms after
    display-corrected start_time; baseline is −220–0 ms. Pupil and speed are sampled 125 ms
    before onset. Left panel is descriptive and does not match running. Middle panel regresses
    baseline-subtracted response on image identity, pupil, speed and speed squared. Right panel
    compares five-fold prediction error for baseline-subtracted responses with 100-flash blocks
    assigned cyclically to folds. Additive gain uses a common pupil slope; multiplicative gain
    scales training-set image tuning by pupil. Negative MSE difference favors multiplicative
    gain. Dependence and temporal drift limit this exploratory comparison; it is not a
    definitive gain mechanism test.""",
)

# --- Numbers for the report text --------------------------------------------------------------


def burst_contrast(g, factor, one, two):
    """Per session: burst fraction at level `one` minus level `two`."""
    rows = session_bursts[
        (session_bursts.group == g) & (session_bursts.context == "all") & (session_bursts.factor == factor)
    ]
    by_level = rows.pivot(index="session", columns="level", values="fraction")
    return (by_level[one] - by_level[two]).dropna()


def difference_from_visp(by_group, g):
    """Per session: region g minus VISp, over sessions that recorded both."""
    return (by_group[g] - by_group["VISp"]).dropna()


paired_r = main_rows.pivot(index="session", columns="group", values="median_r")
paired_text = " ".join(
    f"{g} minus VISp: {fmt(difference_from_visp(paired_r, g))}, "
    f"n={len(difference_from_visp(paired_r, g))} paired sessions."
    for g in ["LGd", "LP"]
)
summary_text = prose(f"""
    Pupil size tracked thalamic and cortical firing, but baseline-subtracted flash responses
    showed no clear pupil effect. Across {n_sessions} sessions from {n_mice} mice after
    histology exclusions, mean session-median correlations were
    LGd {fmt(coupling_summary("LGd").median_r)}, LP {fmt(coupling_summary("LP").median_r)} and
    VISp {fmt(coupling_summary("VISp").median_r)}. Running-adjusted correlations were
    LGd {fmt(coupling_summary("LGd", mode="partial").median_r)} and
    LP {fmt(coupling_summary("LP", mode="partial").median_r)}. LP population activity preceded
    pupil by {fmt(all_lag_peaks("LP").lag_s, 1, 2)} s, based on session peak lags. LGd burst
    fraction during constriction minus dilation was
    {fmt(burst_contrast("LGd", "phase", "constriction", "dilation"), 100, 2)} percentage points;
    LP was {fmt(burst_contrast("LP", "phase", "constriction", "dilation"), 100, 2)}. These
    associations do not identify a causal thalamus-to-pupil pathway.
""")

derivative_rows = []
for g in GROUPS:
    rows = coupling_summary(g, signal="derivative")
    derivative_rows.append(
        dict(
            group=g,
            n_sessions=len(rows),
            n_units=int(rows.n_units.sum()),
            median_r=fmt(rows.median_r),
            positive_fraction=fmt(rows.positive),
            negative_fraction=fmt(rows.negative),
        )
    )
derivative_summary = pd.DataFrame(derivative_rows)
derivative_summary.to_csv(RESULTS / "derivative_summary.csv", index=False)

# One mouse contributes two sessions: average within mouse, then bootstrap across mice.
by_mouse = (
    main_rows.merge(
        sessions[["ecephys_session_id", "mouse_id"]], left_on="session", right_on="ecephys_session_id"
    )
    .groupby(["mouse_id", "group"])
    .median_r.mean()
    .reset_index()
)
mouse_summary = pd.DataFrame(
    [
        dict(
            group=g,
            n_mice=len(by_mouse[by_mouse.group == g]),
            mean_mouse_correlation=fmt(by_mouse[by_mouse.group == g].median_r),
        )
        for g in GROUPS
    ]
)
mouse_summary.to_csv(RESULTS / "mouse_sensitivity.csv", index=False)

summary_table = region_summary[["group", "n_sessions", "n_mice", "n_units"]].copy()
for key in ["median_r", "positive", "negative", "lag_s"]:
    summary_table[key] = region_summary.apply(
        lambda x: f"{x[key]:.3f} [{x[key + '_lo']:.3f}, {x[key + '_hi']:.3f}]", axis=1
    )
summary_table = summary_table.rename(
    columns={
        "median_r": "Median r, mean [95% CI]",
        "positive": "Positive fraction [95% CI]",
        "negative": "Negative fraction [95% CI]",
        "lag_s": "Peak lag s [95% CI]",
    }
)

histology_rows = []
for g in GROUPS:
    with_flagged = coupling_summary(g, table=session_coupling_all)
    without = coupling_summary(g)
    histology_rows.append(
        dict(
            group=g,
            clean=fmt(without.median_r),
            including_flagged=fmt(with_flagged.median_r),
            n_clean=len(without),
            n_all=len(with_flagged),
        )
    )
histology = pd.DataFrame(histology_rows)
histology.to_csv(RESULTS / "histology_sensitivity.csv", index=False)

lag_text = " ".join(
    f"{g}: {fmt(all_lag_peaks(g).lag_s, 1, 2)} s, n={len(all_lag_peaks(g))} sessions." for g in CORE
)
stationary_text = " ".join(
    f"{g} stationary correlation: {fmt(coupling_summary(g, mode='stationary').median_r)}, "
    f"n={len(coupling_summary(g, mode='stationary'))} sessions."
    for g in ["LGd", "LP", "VISp"]
)
burst_text = " ".join(
    f"{g} large-minus-small pupil burst fraction: {fmt(burst_contrast(g, 'size', 'large', 'small'), 100, 2)} "
    f"percentage points, n={len(burst_contrast(g, 'size', 'large', 'small'))} sessions."
    for g in ["LGd", "LP"]
)
slope_text = " ".join(
    f"{g} pupil slope: {fmt(session_flashes[session_flashes.group == g].pupil_slope, 1, 2)} "
    f"spikes/s/unit per pupil z, n={len(session_flashes[session_flashes.group == g])} sessions."
    for g in CORE
)
paired_slope = session_flashes.pivot(index="session", columns="group", values="pupil_slope")
slope_comparison_text = " ".join(
    f"{g} minus VISp adjusted slope: {fmt(difference_from_visp(paired_slope, g), 1, 2)}, "
    f"n={len(difference_from_visp(paired_slope, g))} paired sessions."
    for g in ["LGd", "LP"]
)
gain_text = " ".join(
    f"{g} multiplicative-minus-additive MSE: "
    f"{fmt(session_flashes[session_flashes.group == g].cv_difference, 1, 3)} Hz², "
    f"n={len(session_flashes[session_flashes.group == g])} sessions."
    for g in CORE
)
coverage_text = " ".join(
    f"{k}: {fmt(audits[k], 100, 1)}%, n={len(audits)} sessions." for k in ["raw_rejected", "coverage"]
)

# --- Report -----------------------------------------------------------------------------------


def table_html(df):
    return df.to_html(index=False, border=0)


sections = [
    f'<h1>Pupil dynamics and thalamic activity</h1><p class="lead">{summary_text}</p>',
    "<h2>1. Pupil preprocessing and example activity</h2>"
    + paragraph(f"""
        {coverage_text} Pupil area is an image-derived area, not a calibrated diameter. Session
        z-scoring makes fluctuations comparable but removes between-session absolute size.
    """)
    + fig_example,
    "<h2>2. Which regions track pupil?</h2>"
    + paragraph(f"""
        The main summary places thalamic nuclei alongside visual cortex and other recorded
        regions. A positive correlation means higher firing with a larger pupil; derivative
        coupling instead measures alignment with dilation or constriction. Unit distributions
        include both positive and negative relationships. Inferential estimates average
        sessions equally, rather than treating every unit as an independent animal. Paired
        regional differences support stronger pupil coupling in visual thalamus than VISp:
        {paired_text}
    """)
    + fig_main
    + table_html(summary_table)
    + fig_distribution
    + paragraph("""
        Derivative coupling, with equal-session means and 95% CIs, is summarized separately
        below. A positive derivative correlation indicates greater firing during dilation.
    """)
    + table_html(derivative_summary),
    "<h2>3. Timing relative to pupil</h2>"
    + paragraph(f"""
        {lag_text} The ±10-s search uses 1-s bins and the strongest absolute correlation.
        Sign-changing correlations and slow drift make peak timing ambiguous. A positive lag
        alone does not imply that the region causes pupil dilation.
    """)
    + fig_timing,
    "<h2>4. Running and stimulus context</h2>"
    + paragraph(f"""
        {stationary_text} Stationary selection and running regression reduce locomotor
        confounding but cannot separate pupil from every facial or behavioral state. Active and
        passive blocks share image sequences but differ in engagement and occur at different
        times; differences are not a randomized task effect. Block-specific correlations remove
        gross between-block mixing, while the flash model below additionally controls image
        identity.
    """)
    + fig_controls,
    "<h2>5. Thalamic burst and tonic firing</h2>"
    + paragraph(f"""
        {burst_text} The phase comparison tests whether burst-spike fraction is higher during
        constriction, while nonburst spikes are the operational tonic complement.
        <a href="https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3002614">Crombie
        et al., 2024</a> found opposing pupil-phase preferences of tonic spikes and bursts in
        their own mouse dLGN recordings. This analysis is a simpler, single-filter-timescale
        test in a separate dataset, rather than a reproduction of their multiscale method.
        Falling spike amplitude within a burst can cause missed or misassigned later spikes,
        biasing the detected burst fraction.
    """)
    + fig_bursts,
    "<h2>6. Relation to visual cortex and flash gain</h2>"
    + paragraph(f"""
        {slope_text} {slope_comparison_text} {gain_text} All four adjusted evoked-response slope
        CIs include zero, so the data do not establish different pupil scaling of flash-evoked
        responses in LGd, LP and cortex. No region has a clear mean predictive advantage for
        multiplicative gain at the session level. The pupil-tertile response plot is
        descriptive; the adjusted regression addresses image and running differences.
        Gain-model comparisons ask whether pupil adds a common offset or scales the
        image-dependent response. They do not isolate feedforward thalamocortical transmission
        or prove a synaptic mechanism.
    """)
    + fig_flashes,
    "<h2>Histology sensitivity</h2>"
    + paragraph("""
        The same three flagged sessions are excluded from all primary region estimates to keep
        comparisons paired. The table shows the effect of restoring them; this is a sensitivity
        check, not validation of uncertain anatomical labels. Including all 16 sessions from 15
        mice leaves the main pattern unchanged: LGd and LP mean session-median r retain their
        positive sign and remain close to their primary estimates; CIs are shown below.
    """)
    + table_html(histology)
    + paragraph("""
        One mouse contributes two of the 16 sessions. As a sensitivity check, correlations were
        first averaged within mouse and then bootstrapped across mice.
    """)
    + table_html(mouse_summary),
    "<h2>Methods</h2>"
    + paragraph(f"""
        All {len(audits)} extracted sessions were analyzed sequentially using the supplied
        compact-cache loader and QC: good quality, amplitude_cutoff &lt;0.1, presence_ratio
        &gt;0.9 and isi_violations &lt;0.5. Primary results use {n_sessions} sessions and
        {n_mice} mice; region-specific units and n are in the summary table. Histology-flagged
        session IDs: {flagged}. Every session's block names, times, mouse and coverage are
        recorded in audit JSON files and sessions_selected.csv.
    """),
    paragraph("""
        Preprocessing drops likely_blink frames, missing/nonpositive area and deviations beyond
        six robust SD from the median. Interpolation bridges gaps no longer than 0.5 s on a
        30-Hz grid. A third-order zero-phase Butterworth filter with 1-Hz cutoff is applied only
        within usable runs longer than 3 s, followed by session z-scoring and a numerical
        derivative. One-second bin means require at least 70% valid pupil samples. Spikes are
        counted in 1-s bins. Invalid recording intervals, where available, are conservatively
        excluded for every unit. Population rates average QC-passing units without variance
        normalization. A descriptive clock check in session 1043752325 found the first LGd PSTH
        bin above preflash mean plus three baseline SD at 37.5 ms after start_time, consistent
        with the expected 30–40 ms latency. The checked PSTH and numerical batch-correlation
        validation are saved in results/.
    """),
    paragraph("""
        Each two-sided unit test uses 199 random circular shifts of the full pupil and
        derivative trace separately within each eligible block, with at least 30 s circular
        separation. Tracking gaps shift with the signal. P-values are (exceedances+1)/200; BH
        correction is across all included units separately for each session, context, mode and
        signal. The minimum attainable p is 0.005, so small significant fractions are hard to
        resolve. Observed and shifted correlations use exactly the same available rows in every
        permutation, with nuisance coefficients refitted on those rows. A circular-shift null
        preserves within-block autocorrelation except the circular join; it assumes sufficient
        within-block stationarity. Long temporal drift can still confound it. Stationary
        selection uses bin-mean speed, not every instantaneous sample. All reported 95% CIs are
        percentile bootstrap intervals from 3,000 resamples of sessions, with fixed random seed.
        They describe sampled-session variability; the separate mouse-averaged sensitivity
        table accounts for the one repeated mouse.
    """),
    "<h2>Limitations</h2>"
    + paragraph("""
        This is an observational analysis. Pupil reflects multiple processes, and running
        adjustment does not remove licking, facial movement, reward, stimulus history or slow
        recording drift. The 1-s spike bins and 1-Hz pupil filter limit temporal resolution.
        Zero-phase filtering uses samples on both sides of each time point, so nominally
        preflash pupil estimates can include a small postflash contribution. Peak lag is
        selected over many lags and can be unstable; its CI does not correct peak selection.
        The 5-minute spontaneous block provides fewer independent slow fluctuations than active
        and passive blocks. Burst fractions depend on sorting completeness and the operational
        ISI rule; the pooled phase comparison does not match running or size. Subtracting the
        preflash baseline adds measurement noise and does not remove all stimulus history.
        Cross-validation has no purge gap between neighboring folds. Motor thalamus VAL/VM and
        somatosensory VPM/VPL were not represented in these selected sessions; SC_MRN is the
        available movement-related comparison. Results do not cover the whole thalamus.
    """),
    paragraph("""
        Reproduction: run code/analyze.py in the documented droplet environment, copy
        /data/vbn/sessions_selected.csv into results/, then run code/report.py. The analysis
        reads only /data/vbn and writes only the experiment working folder. All figure PNGs and
        numerical CSV/JSON files are in results/.
    """),
]

STYLE = (
    "body{font:16px/1.55 system-ui,sans-serif;color:#242a30;max-width:1250px;margin:35px auto;"
    "padding:0 22px;background:#fafbf9}"
    "h1{font-size:30px}"
    "h2{margin-top:38px;font-size:23px}"
    "p{max-width:1100px}"
    ".lead{font-size:18px}"
    "figure{margin:25px 0}"
    "img{width:100%;height:auto}"
    "figcaption{font-size:13px;color:#525b61}"
    "table{font-size:12px;border-collapse:collapse;width:100%}"
    "td,th{text-align:left;border-bottom:1px solid #d8dcdd;padding:7px}"
    "a{color:#195c9a}"
)
html = (
    '<!doctype html><html lang="en"><meta charset="utf-8"><title>Pupil and thalamus</title>'
    f"<style>{STYLE}</style><body>" + "\n".join(sections) + "</body></html>"
)
(EXPERIMENT / "report.html").write_text(html)
(RESULTS / "figure_manifest.json").write_text(json.dumps(figure_manifest, indent=2))
print(summary_text)
print("Report bytes", len(html.encode()))


# --- Compact SVG summary of figure 1 ------------------------------------------------------------


def summary_svg(summary):
    """Correlation CI bars, significant fractions and peak lags per region, as one SVG."""

    def x_of(r):  # map r in [-0.4, 0.5] to the plot's x range
        return 105 + (r + 0.4) / 0.9 * 260

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 440" role="img" '
        'aria-label="Regional pupil coupling, confidence intervals, significant fractions and timing">',
        "<style>text{font:12px system-ui;fill:var(--foreground,#242a30)}"
        ".muted{fill:var(--muted-foreground,#687078)}</style>",
    ]
    for tick in [-0.4, -0.2, 0, 0.2, 0.4]:
        x = x_of(tick)
        opacity = 0.65 if tick == 0 else 0.15
        svg.append(
            f'<line x1="{x}" y1="36" x2="{x}" y2="385" stroke="{GRAY}" opacity="{opacity}"/>'
            f'<text x="{x}" y="407" text-anchor="middle">{tick:.1f}</text>'
        )
    headers = [
        (8, "Region"),
        (235, "Correlation [95% CI]"),
        (415, "Positive"),
        (490, "Negative"),
        (602, "Peak lag [95% CI], s"),
    ]
    for x, text in headers:
        anchor = "start" if x == 8 else "middle"
        svg.append(f'<text x="{x}" y="20" text-anchor="{anchor}">{text}</text>')
    for j, (_, row) in enumerate(summary.iterrows()):
        y = 57 + j * 38
        color = COLORS[row["group"]]
        svg.append(
            f'<text x="8" y="{y + 4}">{row["group"]}</text>'
            f'<line x1="{x_of(row.median_r_lo)}" x2="{x_of(row.median_r_hi)}" y1="{y}" y2="{y}" '
            f'stroke="{color}" stroke-width="3"/>'
            f'<circle cx="{x_of(row.median_r)}" cy="{y}" r="4" fill="{color}"/>'
            f'<text x="415" y="{y + 4}" text-anchor="middle">{100 * row.positive:.1f}%</text>'
            f'<text x="490" y="{y + 4}" text-anchor="middle">{100 * row.negative:.1f}%</text>'
            f'<text x="602" y="{y + 4}" text-anchor="middle">'
            f"{row.lag_s:.2f} [{row.lag_s_lo:.2f}, {row.lag_s_hi:.2f}]</text>"
        )
    svg.append('<text x="235" y="432" text-anchor="middle">Mean session-median Pearson r</text></svg>')
    return "".join(svg)


summary_page = (
    '<!doctype html><html><meta charset="utf-8"><style>'
    "body{font-family:var(--font-sans,system-ui);color:var(--foreground,#242a30);margin:0}"
    "svg{width:100%;height:auto}"
    "p{font-size:13px;line-height:1.5} .plot{min-width:620px}.wrap{overflow-x:auto}"
    '</style><body><div class="wrap"><div class="plot">'
    + summary_svg(region_summary)
    + f"</div></div><p>{n_sessions} sessions, {n_mice} mice; three histology-flagged sessions excluded. "
    "FDR-significant unit fractions use circular-shift tests. Positive lag means neural activity "
    "precedes pupil. Sparse regions have fewer sessions, as detailed in the report. Correlation "
    "does not establish causation.</p></body></html>"
)
(RESULTS / "summary.html").write_text(summary_page)
