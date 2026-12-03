"""Figure style for the burst atlas report (atlas.html).

Colour means burst type and nothing else in this report; regions are always separate panels.
The type palette is the validated 7-slot categorical order (dataviz reference palette, light mode:
all checks pass; three slots are below 3:1 contrast, so lines carry direct labels and every
figure has a table in results/). Types are listed in a fixed, meaningful order: the two
post-silence types, the decelerating type, then the four tonic types.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "figs"
RESULTS = ROOT / "results"

TYPE_ORDER = [5, 2, 3, 0, 1, 4, 6]
_SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
TYPE_COLOR = dict(zip(TYPE_ORDER, _SLOTS))
TYPE_NAME = {5: "LTS burst", 2: "post-silence doublet", 3: "decelerating burst", 0: "sparse tonic doublet",
             1: "high-rate tonic doublet", 4: "high-rate tonic run", 6: "sparse multi-spike"}
TYPE_GROUP = {5: "post-silence", 2: "post-silence", 3: "short silence", 0: "tonic", 1: "tonic", 4: "tonic", 6: "tonic"}


def label(ty: int) -> str:
    return f"T{ty} {TYPE_NAME[ty]}"


INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
NEUTRAL = "#f0efec"
REF = "#8a8984"  # reference lines and controls

# diverging blue <-> gray <-> red, equal steps per arm
DIVERGING = LinearSegmentedColormap.from_list(
    "bgr", ["#104281", "#2a78d6", "#86b6ef", NEUTRAL, "#f2a7a6", "#e34948", "#a32524"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#cde2fb", "#86b6ef", "#2a78d6", "#104281"])


def type_ramp(ty: int) -> LinearSegmentedColormap:
    """Single-hue ramp (surface -> type colour) for per-type density panels."""
    return LinearSegmentedColormap.from_list(f"t{ty}", [SURFACE, TYPE_COLOR[ty]])


plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "font.size": 9, "axes.titlesize": 9.5,
    "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "lines.linewidth": 1.6, "axes.facecolor": SURFACE, "figure.facecolor": "white",
    "legend.frameon": False, "font.family": "sans-serif",
})


def save(fig, name: str) -> Path:
    FIGS.mkdir(parents=True, exist_ok=True)
    p = FIGS / f"{name}.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def type_legend(fig, types=TYPE_ORDER, ncol=7, y=-0.02):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=TYPE_COLOR[t], lw=2.2) for t in types]
    fig.legend(h, [label(t) for t in types], loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, y),
               handlelength=1.6, columnspacing=1.2)
