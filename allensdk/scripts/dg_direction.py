"""Direction tuning of Visual Coding Neuropixels units to drifting gratings,
aggregated by brain region, plus two classifiers:

  1. anatomy -> preferred direction  (does *where* a unit sits predict *which*
     direction it prefers?)
  2. population activity -> direction, per region  (does the region as a whole
     carry motion-direction information, and for which directions?)

Usage
-----
  python scripts/dg_direction.py --n-sessions 1          # quick test
  python scripts/dg_direction.py --n-sessions 32         # all brain_observatory_1.1
  python scripts/dg_direction.py --session-ids 715093703 719161530

Per-session tuning tables are cached in results/units/<session_id>.csv so
re-running only re-downloads sessions you have not touched yet.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "visual-coding-neuropixels" / "manifest.json"
RESULTS = ROOT / "results"
UNIT_DIR = RESULTS / "units"

# Grating drift directions used by brain_observatory_1.1 (degrees).
DIRECTIONS = np.arange(0, 360, 45)

# Convention from Siegle et al. 2021 (Nature) Methods, brain_observatory_1.1:
# "8 directions (0, 45, ..., 315 deg, clockwise from 0 deg = right-to-left)".
# The monitor sits in front of the RIGHT eye, so screen-left is toward the nose
# (nasal) and screen-right is toward the ear (temporal).
DIRECTION_NAMES = {
    0: "left (nasal)", 45: "up-left", 90: "up", 135: "up-right",
    180: "right (temporal)", 225: "down-right", 270: "down", 315: "down-left",
}

# Unit quality thresholds (same ones the Allen tutorials use).
QC = dict(snr_min=1.0, isi_violations_max=0.5, presence_ratio_min=0.9,
          amplitude_cutoff_max=0.1, firing_rate_min=0.1)

GRATING_DURATION = 2.0  # s
MIN_UNITS_PER_REGION = 10


# --------------------------------------------------------------------------- #
# Per-session tuning
# --------------------------------------------------------------------------- #
def load_cache():
    from allensdk.brain_observatory.ecephys.ecephys_project_cache import (
        EcephysProjectCache,
    )
    return EcephysProjectCache.from_warehouse(manifest=str(MANIFEST))


def drifting_grating_presentations(session) -> pd.DataFrame:
    dg = session.get_stimulus_table("drifting_gratings").copy()
    # Blank sweeps carry the string "null" (older) or NaN (newer) for orientation.
    ori = pd.to_numeric(dg["orientation"], errors="coerce")
    tf = pd.to_numeric(dg["temporal_frequency"], errors="coerce")
    return dg.assign(direction=ori, tf=tf)  # blank sweeps: direction is NaN


def good_units(session) -> pd.DataFrame:
    u = session.units
    keep = (
        (u["snr"] >= QC["snr_min"])
        & (u["isi_violations"] <= QC["isi_violations_max"])
        & (u["presence_ratio"] >= QC["presence_ratio_min"])
        & (u["amplitude_cutoff"] <= QC["amplitude_cutoff_max"])
        & (u["firing_rate"] >= QC["firing_rate_min"])
        & u["ecephys_structure_acronym"].notna()
    )
    return u[keep]


def presentation_rates(session, dg: pd.DataFrame, unit_ids) -> pd.DataFrame:
    """Rows = presentations, cols = units, values = firing rate (Hz) over the
    full 2 s grating."""
    counts = session.presentationwise_spike_counts(
        bin_edges=np.array([0.0, GRATING_DURATION]),
        stimulus_presentation_ids=dg.index.values,
        unit_ids=unit_ids,
    )
    arr = counts.values[:, 0, :] / GRATING_DURATION
    return pd.DataFrame(arr, index=dg.index, columns=unit_ids)


def circ_pref_direction(rates_by_dir: np.ndarray) -> float:
    """Vector-average preferred direction (deg) from 8 mean rates."""
    theta = np.deg2rad(DIRECTIONS)
    z = np.sum(rates_by_dir * np.exp(1j * theta))
    return float(np.rad2deg(np.angle(z)) % 360)


def _ratio(a, b):
    return (a - b) / (a + b) if (a + b) > 0 else np.nan


def unit_tuning(rates: pd.DataFrame, direction: np.ndarray, anat: pd.DataFrame,
                session_id: int) -> pd.DataFrame:
    """`rates` rows = presentations (blank sweeps included, direction NaN),
    cols = units. `anat` is indexed by unit_id."""
    is_blank = np.isnan(direction)
    rows = []
    for uid in rates.columns:
        r = rates[uid].values
        groups = [r[direction == d] for d in DIRECTIONS]
        by_dir = np.array([g.mean() for g in groups])
        blank = r[is_blank].mean() if is_blank.any() else 0.0
        # Any dependence on direction (this also fires for pure orientation tuning).
        try:
            p_kw = stats.kruskal(*groups).pvalue
        except ValueError:  # all identical
            p_kw = 1.0
        i_pref = int(np.argmax(by_dir))
        pref = DIRECTIONS[i_pref]
        i_null = int(np.where(DIRECTIONS == (pref + 180) % 360)[0][0])
        r_pref, r_null = by_dir[i_pref], by_dir[i_null]
        r_orth = by_dir[np.isin(DIRECTIONS, [(pref + 90) % 360, (pref + 270) % 360])].mean()
        # Direction specifically: preferred vs. opposite direction, trial by trial.
        try:
            p_pn = stats.mannwhitneyu(groups[i_pref], groups[i_null],
                                      alternative="greater").pvalue
        except ValueError:
            p_pn = 1.0
        rows.append(dict(
            unit_id=uid, session_id=session_id,
            pref_direction=pref, pref_direction_circ=circ_pref_direction(by_dir),
            dsi=_ratio(r_pref, r_null), osi=_ratio(r_pref, r_orth),
            # Same indices on blank-subtracted (evoked) rates; less baseline-diluted.
            dsi_evoked=_ratio(max(r_pref - blank, 0), max(r_null - blank, 0)),
            p_direction=p_kw, p_pref_vs_null=p_pn,
            rate_pref=r_pref, rate_null=r_null, rate_blank=blank, rate_mean=by_dir.mean(),
            **{f"rate_{d}": by_dir[i] for i, d in enumerate(DIRECTIONS)},
        ))
    return pd.DataFrame(rows).set_index("unit_id").join(anat)


def is_direction_selective(t: pd.DataFrame, alpha=0.05, dsi_min=0.3) -> pd.Series:
    return (t["p_direction"] < alpha) & (t["p_pref_vs_null"] < alpha) & (t["dsi"] >= dsi_min)


def is_orientation_selective(t: pd.DataFrame, alpha=0.05, osi_min=0.5) -> pd.Series:
    return (t["p_direction"] < alpha) & (t["osi"] >= osi_min)


ANAT_COLS = ["ecephys_structure_acronym", "probe_id", "probe_vertical_position",
             "anterior_posterior_ccf_coordinate", "dorsal_ventral_ccf_coordinate",
             "left_right_ccf_coordinate"]


def process_session(cache, session_id: int, force=False) -> pd.DataFrame:
    """Returns the per-unit tuning table. The expensive part (NWB -> trial x
    unit rate matrix + anatomy) is cached; tuning is always recomputed from
    the cache, so metric changes don't require re-reading the NWB."""
    UNIT_DIR.mkdir(parents=True, exist_ok=True)
    rates_path = UNIT_DIR / f"{session_id}_rates.parquet"
    anat_path = UNIT_DIR / f"{session_id}_anatomy.csv"

    if not (rates_path.exists() and anat_path.exists()) or force:
        print(f"[{session_id}] loading session (downloads NWB on first use)…")
        session = cache.get_session_data(session_id)
        dg = drifting_grating_presentations(session)
        units = good_units(session)
        print(f"[{session_id}] {dg['direction'].notna().sum()} grating + "
              f"{dg['direction'].isna().sum()} blank presentations, {len(units)} good units, "
              f"regions: {sorted(units['ecephys_structure_acronym'].unique())}")
        rates = presentation_rates(session, dg, units.index.values)
        rates.insert(0, "direction", dg.loc[rates.index, "direction"].values)
        rates.insert(1, "tf", dg.loc[rates.index, "tf"].values)
        rates.columns = rates.columns.astype(str)
        rates.to_parquet(rates_path)
        units[ANAT_COLS].rename(columns={"ecephys_structure_acronym": "structure"}) \
            .to_csv(anat_path, index_label="unit_id")
    else:
        print(f"[{session_id}] cached")

    rates = pd.read_parquet(rates_path)
    anat = pd.read_csv(anat_path, index_col="unit_id")
    direction = rates["direction"].values
    unit_rates = rates.drop(columns=["direction", "tf"])
    unit_rates.columns = unit_rates.columns.astype(int)
    tuning = unit_tuning(unit_rates, direction, anat, session_id)
    tuning.to_csv(UNIT_DIR / f"{session_id}.csv")
    return tuning


# --------------------------------------------------------------------------- #
# Region-level summaries
# --------------------------------------------------------------------------- #
def region_summary(tuning: pd.DataFrame, alpha=0.05, dsi_min=0.3) -> pd.DataFrame:
    sel = tuning[is_direction_selective(tuning, alpha, dsi_min)]
    n_os = tuning[is_orientation_selective(tuning, alpha)].groupby("structure").size()
    rows = []
    for region, g in tuning.groupby("structure"):
        gs = sel[sel["structure"] == region]
        counts = gs["pref_direction"].value_counts().reindex(DIRECTIONS, fill_value=0)
        if len(gs) >= 8:
            chi_p = stats.chisquare(counts.values).pvalue
        else:
            chi_p = np.nan
        # Population vector: does the region lean toward one direction?
        theta = np.deg2rad(gs["pref_direction"].values)
        resultant = np.abs(np.mean(np.exp(1j * theta))) if len(gs) else np.nan
        pop_dir = (np.rad2deg(np.angle(np.mean(np.exp(1j * theta)))) % 360) if len(gs) else np.nan
        rows.append(dict(
            structure=region, n_units=len(g), n_direction_selective=len(gs),
            frac_selective=len(gs) / len(g),
            n_orientation_selective=int(n_os.get(region, 0)),
            median_dsi=g["dsi"].median(), median_osi=g["osi"].median(),
            top_direction=counts.idxmax() if len(gs) else np.nan,
            top_direction_name=DIRECTION_NAMES.get(counts.idxmax(), "") if len(gs) else "",
            population_direction=pop_dir, population_resultant=resultant,
            p_uniform=chi_p,
            **{f"n_pref_{d}": int(counts[d]) for d in DIRECTIONS},
        ))
    return pd.DataFrame(rows).sort_values("n_units", ascending=False)


# --------------------------------------------------------------------------- #
# Classifier 1: anatomy -> preferred direction
# --------------------------------------------------------------------------- #
def anatomy_classifier(tuning: pd.DataFrame, alpha=0.05, dsi_min=0.3, n_perm=20, seed=0):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    sel = tuning[is_direction_selective(tuning, alpha, dsi_min)].dropna(
        subset=["anterior_posterior_ccf_coordinate"])
    if len(sel) < 40:
        print("Too few direction-selective units for anatomy classifier "
              f"({len(sel)}); skipping.")
        return None
    # Drop direction classes too rare to stratify across folds.
    counts = sel["pref_direction"].value_counts()
    sel = sel[sel["pref_direction"].isin(counts[counts >= 5].index)]
    y = sel["pref_direction"].astype(int).values
    num = ["anterior_posterior_ccf_coordinate", "dorsal_ventral_ccf_coordinate",
           "left_right_ccf_coordinate", "probe_vertical_position"]
    cat = ["structure"]
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    clf = make_pipeline(pre, RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=seed))
    n_splits = min(5, int(np.bincount(y).min()))
    if n_splits < 2:
        print("Some direction class has <2 units; skipping anatomy classifier.")
        return None
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    X = sel[num + cat]
    acc = cross_val_score(clf, X, y, cv=cv, scoring="balanced_accuracy")
    rng = np.random.default_rng(seed)
    null = [cross_val_score(clf, X, rng.permutation(y), cv=cv,
                            scoring="balanced_accuracy").mean() for _ in range(n_perm)]
    p = (np.sum(np.array(null) >= acc.mean()) + 1) / (n_perm + 1)
    res = dict(n_units=len(sel), n_classes=len(np.unique(y)),
               balanced_accuracy=acc.mean(), chance=1 / len(np.unique(y)),
               permutation_mean=float(np.mean(null)), permutation_p=p)
    print("\nAnatomy -> preferred direction classifier")
    for k, v in res.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    return res


# --------------------------------------------------------------------------- #
# Classifier 2: population activity -> direction, per region
# --------------------------------------------------------------------------- #
def population_decoding(tuning: pd.DataFrame, seed=0) -> tuple[pd.DataFrame, dict]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rows, confusions = [], {}
    for session_id, tun in tuning.groupby("session_id"):
        rates = pd.read_parquet(UNIT_DIR / f"{session_id}_rates.parquet")
        rates = rates[rates["direction"].notna()]
        y = rates["direction"].astype(int).values
        for region, g in tun.groupby("structure"):
            uids = [str(u) for u in g.index if str(u) in rates.columns]
            if len(uids) < MIN_UNITS_PER_REGION:
                continue
            X = rates[uids].values
            clf = make_pipeline(StandardScaler(), LogisticRegression(
                max_iter=2000, C=0.1, class_weight="balanced"))
            cv = StratifiedKFold(5, shuffle=True, random_state=seed)
            pred = cross_val_predict(clf, X, y, cv=cv)
            cm = confusion_matrix(y, pred, labels=DIRECTIONS)
            per_dir = np.diag(cm) / cm.sum(axis=1)
            confusions[(session_id, region)] = cm
            # Motion direction proper: for each orientation axis, can we tell the
            # two opposite drift directions apart? Chance = 0.5. This is immune
            # to orientation tuning, which the 8-way score is not.
            opp = {}
            for d in DIRECTIONS[:4]:
                m = np.isin(y, [d, d + 180])
                p2 = cross_val_predict(clf, X[m], y[m], cv=cv)
                opp[d] = float((p2 == y[m]).mean())
            rows.append(dict(
                session_id=session_id, structure=region, n_units=len(uids),
                n_trials=len(y), accuracy=float((pred == y).mean()), chance=1 / 8,
                best_decoded_direction=DIRECTIONS[int(np.argmax(per_dir))],
                acc_opposite_mean=float(np.mean(list(opp.values()))),
                **{f"acc_opp_{d}_vs_{d + 180}": v for d, v in opp.items()},
                **{f"acc_{d}": per_dir[i] for i, d in enumerate(DIRECTIONS)},
            ))
    return pd.DataFrame(rows), confusions


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def make_plots(tuning, summary, decoding, confusions):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = RESULTS / "figures"
    fig_dir.mkdir(exist_ok=True)

    regions = summary[summary["n_direction_selective"] >= 8]["structure"].tolist()
    if regions:
        n = len(regions)
        ncol = min(4, n)
        nrow = int(np.ceil(n / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(max(8, 3.2 * ncol), 3.4 * nrow),
                                 subplot_kw=dict(projection="polar"), squeeze=False)
        for ax, region in zip(axes.flat, regions):
            row = summary.set_index("structure").loc[region]
            counts = np.array([row[f"n_pref_{d}"] for d in DIRECTIONS])
            ax.bar(np.deg2rad(DIRECTIONS), counts, width=np.deg2rad(40),
                   color="#4C72B0", alpha=0.85)
            ax.set_title(f"{region}\n{int(row['n_direction_selective'])} DS units, "
                         f"p_uniform={row['p_uniform']:.2g}", fontsize=9)
            ax.set_yticklabels([])
        for ax in axes.flat[n:]:
            ax.axis("off")
        fig.suptitle("Preferred drift direction of direction-selective units, by region")
        fig.tight_layout()
        fig.savefig(fig_dir / "preferred_direction_by_region.png", dpi=150)
        plt.close(fig)

    if len(decoding):
        agg = decoding.groupby("structure")["accuracy"].agg(["mean", "sem", "count"])
        agg = agg.sort_values("mean", ascending=False)
        fig, ax = plt.subplots(figsize=(max(5, 0.5 * len(agg)), 3.5))
        ax.bar(agg.index, agg["mean"], yerr=agg["sem"].fillna(0), color="#4C72B0")
        ax.axhline(1 / 8, ls="--", color="grey", label="chance (1/8)")
        ax.set_ylabel("8-way decoding accuracy")
        ax.set_title("Direction decoded from population activity, per region")
        ax.legend(frameon=False)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        fig.tight_layout()
        fig.savefig(fig_dir / "population_decoding_by_region.png", dpi=150)
        plt.close(fig)

        # One confusion matrix per region, summed over sessions.
        by_region = {}
        for (sid, region), cm in confusions.items():
            by_region[region] = by_region.get(region, 0) + cm
        n = len(by_region)
        ncol = min(4, n)
        nrow = int(np.ceil(n / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3 * ncol, 3 * nrow), squeeze=False)
        for ax, (region, cm) in zip(axes.flat, sorted(by_region.items())):
            cmn = cm / cm.sum(axis=1, keepdims=True)
            ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(8)); ax.set_yticks(range(8))
            ax.set_xticklabels(DIRECTIONS, fontsize=6); ax.set_yticklabels(DIRECTIONS, fontsize=6)
            ax.set_title(region, fontsize=9)
            ax.set_xlabel("decoded"); ax.set_ylabel("true")
        for ax in axes.flat[n:]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(fig_dir / "decoding_confusion_by_region.png", dpi=150)
        plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sessions", type=int, default=1)
    ap.add_argument("--session-ids", type=int, nargs="*")
    ap.add_argument("--force", action="store_true", help="recompute cached sessions")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--dsi-min", type=float, default=0.3)
    args = ap.parse_args()

    cache = load_cache()
    sessions = cache.get_session_table()
    bo = sessions[sessions["session_type"] == "brain_observatory_1.1"]
    ids = args.session_ids or bo.index[: args.n_sessions].tolist()
    print(f"{len(bo)} brain_observatory_1.1 sessions available; using {ids}")

    tuning = pd.concat([process_session(cache, sid, args.force) for sid in ids])
    tuning.to_csv(RESULTS / "unit_tuning.csv")

    summary = region_summary(tuning, args.alpha, args.dsi_min)
    summary.to_csv(RESULTS / "region_summary.csv", index=False)
    print("\nRegion summary (DS = Kruskal p<alpha, pref>null p<alpha, DSI>=dsi_min; "
          "OS = Kruskal p<alpha, OSI>=0.5)")
    print(summary[["structure", "n_units", "n_direction_selective", "n_orientation_selective",
                   "median_dsi", "median_osi", "top_direction", "top_direction_name",
                   "population_resultant", "p_uniform"]].to_string(index=False))

    anat = anatomy_classifier(tuning, args.alpha, args.dsi_min)
    if anat:
        pd.Series(anat).to_csv(RESULTS / "anatomy_classifier.csv")

    decoding, confusions = population_decoding(tuning)
    decoding.to_csv(RESULTS / "population_decoding.csv", index=False)
    if len(decoding):
        print("\nPopulation decoding per region: 8-way accuracy (chance 0.125) and "
              "opposite-direction accuracy (chance 0.5):")
        print(decoding.groupby("structure")[["n_units", "accuracy", "acc_opposite_mean"]]
              .mean().sort_values("acc_opposite_mean", ascending=False).round(3).to_string())

    make_plots(tuning, summary, decoding, confusions)
    print(f"\nOutputs in {RESULTS}/")


if __name__ == "__main__":
    main()
