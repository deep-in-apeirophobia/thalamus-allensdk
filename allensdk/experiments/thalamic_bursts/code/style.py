"""Shared figure style and output helpers (COMMON_BRIEF figure rules)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from regions import COLORS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "figs"
RESULTS = ROOT / "results"
WORK = ROOT / "work"
GRAY = "#8a8984"
THAL = ["LGd", "LP", "MG", "post_thal", "other_thal"]
# other_thal shares post_thal's colour in the house style; a dashed line separates them
LS = {"LGd": "-", "LP": "-", "MG": "-", "post_thal": "-", "other_thal": "--"}

# Categorical palette for burst types: not region colours, distinct and colour-blind aware
TYPE_COLORS = ["#1f4e79", "#c0504d", "#4f9a94", "#d9a441", "#7f6aa8", "#6b8e23", "#b56576",
               "#5c5c5c", "#2e86ab", "#a0522d", "#3d405b", "#81b29a"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 120, "font.size": 9, "axes.titlesize": 9.5,
    "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.7,
    "axes.facecolor": "white", "figure.facecolor": "white", "legend.frameon": False,
})


def color(region: str) -> str:
    return COLORS.get(region, GRAY)


def save(fig, name: str) -> Path:
    FIGS.mkdir(parents=True, exist_ok=True)
    p = FIGS / f"{name}.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p
