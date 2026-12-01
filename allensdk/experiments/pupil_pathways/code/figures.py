"""Figures for the pupil-pathways report, drawn from the tables that summarize.py writes.

Each function saves one PNG to ../results/ and returns its path. report.py embeds them.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ccg import SPIKE_TYPES  # noqa: E402
from pathways import REGION_PAIRS, STATES  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"

PAIR_NAMES = [f"{a}-{b}" for a, b in REGION_PAIRS]
REGION_LABELS = {"LGd": "LGd", "LP": "LP", "VISp": "VISp", "VIS_higher": "higher visual", "SC_MRN": "SC/MRN"}
REGION_COLORS = {
    "LGd": "#2a78d6",
    "LP": "#eb6834",
    "VISp": "#1baf7a",
    "VIS_higher": "#eda100",
    "SC_MRN": "#008300",
}
GRAY = "#8a8984"
INK = "#242a30"
MUTED = "#687078"
# Pupil tertiles: one blue hue, light to dark (validated as an ordinal ramp); running in orange.
STATE_COLORS = {"low": "#5fa2d6", "mid": "#2b6cb0", "high": "#0b3471", "running": "#d95f02"}
STATE_LABELS = {"low": "low pupil", "mid": "mid pupil", "high": "high pupil", "running": "running"}
TERTILES = ["low", "mid", "high"]
RELATIVE_MEASURES = ["fast", "forward", "reverse", "direction", "sharp"]
PERCENT = "(% of jitter expectation)"

plt.rcParams.update(
    {
        "font.size": 10,
        "font.family": "sans-serif",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c9cdcf",
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": "#e6e8e8",
        "grid.linewidth": 0.8,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "legend.frameon": False,
    }
)


def pair_label(name, arrow=True):
    """'LGd-VIS_higher' -> 'LGd → higher visual'."""
    a, b = name.split("-")
    return f"{REGION_LABELS[a]} {'→' if arrow else '–'} {REGION_LABELS[b]}"


def save(fig, name):
    path = RESULTS / f"{name}.png"
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def zero_lines(ax, x=True, y=True):
    if x:
        ax.axvline(0, color=GRAY, lw=1, zorder=0)
    if y:
        ax.axhline(0, color=GRAY, lw=1, zorder=0)


def band(ax, table, color, label):
    """Mean line with a shaded 95% interval; table has lag_ms, mean, lo, hi."""
    table = table.sort_values("lag_ms")
    ax.fill_between(table.lag_ms, table.lo, table.hi, color=color, alpha=0.15, lw=0)
    ax.plot(table.lag_ms, table["mean"], color=color, label=label)


def fig_what_is_measured(shapes, title_a, title_b):
    """LGd -> VISp cross-correlogram shapes pooled over states: fast, noise and sharp parts."""
    data = shapes[
        (shapes.region_pair == "LGd-VISp") & (shapes.state == "all") & (shapes.sessions == "unflagged")
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    band(axes[0], data[data.kind == "fast"], GRAY, "25-ms jitter only")
    band(axes[0], data[data.kind == "noise"], REGION_COLORS["LGd"], "after shift predictor")
    axes[0].set_ylabel("Excess coincidences\n(% of jitter expectation)")
    axes[0].legend(loc="upper left")
    axes[0].set_title(title_a, loc="left", fontsize=10.5)
    band(axes[1], data[data.kind == "sharp"], REGION_COLORS["LGd"], "5-ms jitter")
    axes[1].set_ylabel("Excess coincidences\n(% of 5-ms jitter expectation)")
    axes[1].set_title(title_b, loc="left", fontsize=10.5)
    for ax in axes:
        zero_lines(ax)
        ax.set_xlabel("Lag of VISp spike after LGd spike (ms)")
        ax.set_xlim(-20, 20)
    fig.tight_layout(w_pad=3)
    return save(fig, "01_lgd_visp_ccg")


def state_panel(ax, table, pair, measure):
    """Per-session values across states (gray lines) and the mean with 95% interval per state."""
    data = table[(table.region_pair == pair) & ~table.histology_flag & table.stationary_ok]
    wide = data.pivot_table(index="session", columns="state", values=measure)[STATES]
    x = np.arange(len(STATES))
    for _, row in wide.iterrows():
        ax.plot(x[:3], row.to_numpy()[:3], color=GRAY, lw=0.8, alpha=0.55, zorder=1)
        ax.plot(x[3], row.to_numpy()[3], "o", color=GRAY, ms=3, alpha=0.55, zorder=1)
    return wide, x


def add_state_means(ax, summary, pair, measure, x):
    rows = summary[
        (summary.region_pair == pair) & (summary.measure == measure) & (summary.sessions == "main")
    ]
    rows = rows.set_index("state").loc[STATES]
    for k, state in enumerate(STATES):
        r = rows.loc[state]
        ax.errorbar(
            x[k],
            r["mean"],
            yerr=[[r["mean"] - r.lo], [r.hi - r["mean"]]],
            fmt="o",
            ms=8,
            color=STATE_COLORS[state],
            mec="white",
            mew=1.5,
            capsize=0,
            elinewidth=2,
            zorder=3,
        )


def fig_lgd_visp_states(by_state, summary, by_running, running_summary, quintiles, titles):
    """LGd -> VISp forward coupling by state, by pupil tertile while running, and by quintile."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
    ylabel = f"LGd leads VISp, 1-10 ms\n{PERCENT}"

    _, x = state_panel(axes[0], by_state, "LGd-VISp", "forward")
    add_state_means(axes[0], summary, "LGd-VISp", "forward", x)
    axes[0].set_xticks(x, [STATE_LABELS[s].replace(" ", "\n") for s in STATES])
    axes[0].set_xlabel("Stationary pupil tertile, or running")

    data = by_running[
        (by_running.region_pair == "LGd-VISp") & ~by_running.histology_flag & by_running.running_ok
    ]
    wide = data.pivot_table(index="session", columns="tertile", values="forward")[TERTILES]
    x = np.arange(3)
    for _, row in wide.iterrows():
        axes[1].plot(x, row.to_numpy(), color=GRAY, lw=0.8, alpha=0.55, zorder=1)
    rows = (
        running_summary[
            (running_summary.region_pair == "LGd-VISp")
            & (running_summary.measure == "forward")
            & (running_summary.sessions == "main")
        ]
        .set_index("tertile")
        .loc[TERTILES]
    )
    for k, tertile in enumerate(TERTILES):
        r = rows.loc[tertile]
        axes[1].errorbar(
            x[k],
            r["mean"],
            yerr=[[r["mean"] - r.lo], [r.hi - r["mean"]]],
            fmt="o",
            ms=8,
            color=STATE_COLORS[tertile],
            mec="white",
            mew=1.5,
            elinewidth=2,
            zorder=3,
        )
    axes[1].set_xticks(x, [f"{t}\npupil" for t in TERTILES])
    axes[1].set_xlabel("Pupil tertile while running")

    q = quintiles[(quintiles.region_pair == "LGd-VISp") & (quintiles.measure == "forward")].sort_values(
        "quintile"
    )
    axes[2].fill_between(q.quintile, q.lo, q.hi, color=STATE_COLORS["mid"], alpha=0.15, lw=0)
    axes[2].plot(q.quintile, q["mean"], "o-", color=STATE_COLORS["mid"], ms=6, mec="white", mew=1.5)
    axes[2].set_xticks(range(1, 6), ["1\nsmallest", "2", "3", "4", "5\nlargest"])
    axes[2].set_xlabel("Stationary pupil quintile (within block)")
    for ax, title in zip(axes, titles):
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.axhline(0, color=GRAY, lw=1, zorder=0)
    fig.tight_layout()
    return save(fig, "02_lgd_visp_states")


COMPARISONS = [
    ("stationary", STATE_COLORS["high"], "o", "high minus low pupil, stationary"),
    ("running", "#7a5cc7", "s", "high minus low pupil, running"),
    ("locomotion", STATE_COLORS["running"], "D", "running minus low pupil (stationary)"),
]


def fig_pathway_contrasts(contrasts, title_a, title_b):
    """Pupil and locomotion contrasts of forward and reverse coupling for every pathway."""
    data = contrasts[contrasts.sessions == "main"]
    names = [n for n in PAIR_NAMES if n in set(data.region_pair)]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.62 * len(names) + 1.8), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, measure, title in zip(axes, ["forward", "reverse"], [title_a, title_b]):
        for offset, (comparison, color, marker, label) in zip([0.2, 0, -0.2], COMPARISONS):
            rows = data[(data.measure == measure) & (data.comparison == comparison)].set_index("region_pair")
            rows = rows.reindex(names)
            ax.errorbar(
                rows["mean"],
                y + offset,
                xerr=[rows["mean"] - rows.lo, rows.hi - rows["mean"]],
                fmt=marker,
                ms=6.5,
                color=color,
                mec="white",
                mew=1.2,
                elinewidth=2,
                label=label,
            )
        ax.axvline(0, color=GRAY, lw=1, zorder=0)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_xlabel(f"Change in coupling, percentage points {PERCENT}")
    axes[0].set_yticks(y, [pair_label(n) for n in names])
    fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05))
    return save(fig, "03_pathway_contrasts")


def fig_pathway_ccgs(shapes, title):
    """Cross-correlograms after the shift predictor, low vs high pupil vs running, per pathway."""
    names = [n for n in PAIR_NAMES if n in set(shapes.region_pair)]
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), sharex=True)
    axes = axes.ravel()
    for ax, name in zip(axes, names):
        data = shapes[(shapes.region_pair == name) & (shapes.kind == "noise") & (shapes.sessions == "main")]
        for state in ["low", "high", "running"]:
            band(ax, data[data.state == state], STATE_COLORS[state], STATE_LABELS[state])
        zero_lines(ax)
        ax.set_title(pair_label(name), loc="left", fontsize=10)
        ax.set_xlim(-20, 20)
    for ax in axes[len(names) :]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].legend(handles, labels, loc="center left", title="State")
    for ax in axes[4:]:
        ax.set_xlabel("Lag of target after reference (ms)")
    for ax in axes[::4]:
        ax.set_ylabel("Excess coincidences\n(% of jitter expectation)")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return save(fig, "04_pathway_ccgs")


def fig_spike_types(type_summary, rate_summary, titles):
    """Coupling after each type of thalamic spike, and burst fraction by state."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1.2, 1.2, 1]))
    order = SPIKE_TYPES
    labels = ["1st", "2nd", "3rd+", "<10", "10-30", "30-100", "≥100"]
    for ax, name, title in zip(axes[:2], ["LGd-VISp", "LP-VIS_higher"], titles[:2]):
        rows = (
            type_summary[
                (type_summary.region_pair == name)
                & (type_summary.state == "all")
                & (type_summary.measure == "forward")
            ]
            .set_index("spike_type")
            .reindex(order)
        )
        reverse = (
            type_summary[
                (type_summary.region_pair == name)
                & (type_summary.state == "all")
                & (type_summary.measure == "reverse")
            ]
            .set_index("spike_type")
            .reindex(order)
        )
        x = np.arange(len(order))
        a, b = (REGION_LABELS[r] for r in name.split("-"))
        for offset, table, color, label in [
            (-0.12, rows, REGION_COLORS[name.split("-")[0]], f"{b} spikes 1-10 ms after"),
            (0.12, reverse, GRAY, f"{b} spikes 1-10 ms before"),
        ]:
            ax.errorbar(
                x + offset,
                table["mean"],
                yerr=[table["mean"] - table.lo, table.hi - table["mean"]],
                fmt="o",
                ms=7,
                color=color,
                mec="white",
                mew=1.5,
                elinewidth=2,
                label=label,
            )
        ax.legend(loc="upper right", fontsize=9)
        ax.axvspan(-0.5, 2.5, color="#f1f2f2", zorder=0)
        ax.axhline(0, color=GRAY, lw=1, zorder=0)
        ax.set_xticks(x, labels)
        ax.set_xlim(-0.5, len(order) - 0.5)
        ax.set_xlabel("burst spike            tonic spike, preceding interval (ms)", loc="left")
        ax.set_ylabel(f"Coupling with each {a} spike\n(% of jitter expectation)")
        ax.set_title(title, loc="left", fontsize=10.5)
    rates = rate_summary[(rate_summary.measure == "burst_fraction") & rate_summary.region.isin(["LGd", "LP"])]
    x = np.arange(len(STATES))
    for offset, region in [(-0.08, "LGd"), (0.08, "LP")]:
        rows = rates[rates.region == region].set_index("state").loc[STATES]
        axes[2].errorbar(
            x + offset,
            100 * rows["mean"],
            yerr=[100 * (rows["mean"] - rows.lo), 100 * (rows.hi - rows["mean"])],
            fmt="o-",
            ms=7,
            color=REGION_COLORS[region],
            mec="white",
            mew=1.5,
            elinewidth=2,
            label=region,
        )
    axes[2].set_xticks(x, [STATE_LABELS[s].replace(" ", "\n") for s in STATES])
    axes[2].set_ylabel("Spikes in bursts (%)")
    axes[2].set_ylim(bottom=0)
    axes[2].legend(loc="upper right")
    axes[2].set_title(titles[2], loc="left", fontsize=10.5)
    fig.tight_layout()
    return save(fig, "05_spike_types")


def fig_matched(matched_summary, title):
    """Raw and spike-type-matched pupil effects on forward coupling, per thalamic pathway."""
    names = [n for n in PAIR_NAMES if n in set(matched_summary.region_pair)]
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(names) + 1.5))
    y = np.arange(len(names))[::-1]
    for offset, measure, color, label in [
        (0.12, "raw_effect", STATE_COLORS["high"], "observed"),
        (-0.12, "matched_effect", GRAY, "spike-type mix held fixed"),
    ]:
        rows = matched_summary[matched_summary.measure == measure].set_index("region_pair").loc[names]
        ax.errorbar(
            rows["mean"],
            y + offset,
            xerr=[rows["mean"] - rows.lo, rows.hi - rows["mean"]],
            fmt="o",
            ms=7,
            color=color,
            mec="white",
            mew=1.5,
            elinewidth=2,
            label=label,
        )
    ax.axvline(0, color=GRAY, lw=1, zorder=0)
    ax.set_yticks(y, [pair_label(n) for n in names])
    ax.set_xlabel("High minus low pupil, forward coupling (% of jitter expectation)")
    ax.set_title(title, loc="left", fontsize=10.5)
    fig.tight_layout()
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    return save(fig, "06_type_matched")


def load():
    """Every table the figures and report use, keyed by file stem."""
    names = [
        "coupling_by_state",
        "coupling_summary",
        "pupil_contrasts",
        "quintile_summary",
        "ccg_shapes",
        "spike_type_summary",
        "type_matched_summary",
        "type_matched_effect",
        "rates_summary",
        "pair_screens",
        "unit_level_summary",
        "coupling_by_spike_type",
        "coupling_by_running_tertile",
        "running_tertile_summary",
        "session_time",
    ]
    tables = {name: pd.read_csv(RESULTS / f"{name}.csv") for name in names}
    # Relative coupling measures are fractions of the jitter expectation; show them in percent.
    for name in [
        "coupling_summary",
        "pupil_contrasts",
        "quintile_summary",
        "spike_type_summary",
        "running_tertile_summary",
    ]:
        relative = tables[name].measure.isin(RELATIVE_MEASURES)
        tables[name].loc[relative, ["mean", "lo", "hi"]] *= 100
    tables["ccg_shapes"][["mean", "lo", "hi"]] *= 100
    effects = tables["type_matched_summary"].measure.isin(["raw_effect", "matched_effect"])
    tables["type_matched_summary"].loc[effects, ["mean", "lo", "hi"]] *= 100
    tables["coupling_by_state"][RELATIVE_MEASURES] *= 100
    tables["coupling_by_running_tertile"][RELATIVE_MEASURES] *= 100
    return tables
