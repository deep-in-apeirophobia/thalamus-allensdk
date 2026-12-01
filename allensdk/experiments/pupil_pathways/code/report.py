"""Build ../report.html from the tables in ../results/ (run summarize.py first)."""

import base64
import json
from pathlib import Path

import pandas as pd

import figures
from ccg import SPIKE_TYPES
from figures import PAIR_NAMES, pair_label

EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"
SESSIONS_CSV = EXPERIMENT.parent / "_droplet_setup" / "sessions_selected.csv"

tables = figures.load()
summary = json.loads((RESULTS / "summary.json").read_text())
validation = json.loads((RESULTS / "validation.json").read_text())
state_summary = tables["coupling_summary"]
contrasts = tables["pupil_contrasts"]


# --- Text helpers ----------------------------------------------------------------------------


def prose(text):
    """Join a paragraph wrapped across source lines into one line."""
    return " ".join(text.split())


def paragraph(text):
    return f"<p>{prose(text)}</p>"


def p_text(p):
    """p from 999 circular shifts; its smallest possible value is 1/1000."""
    return "p ≤ 0.001" if p <= 0.0011 else f"p = {p:.3f}"


def embed(path, caption):
    png = base64.b64encode(Path(path).read_bytes()).decode()
    return (
        f'<figure><img src="data:image/png;base64,{png}" alt="{prose(caption)[:120]}">'
        f"<figcaption>{prose(caption)}</figcaption></figure>"
    )


def table_html(df):
    return df.to_html(index=False, border=0, escape=False)


STYLE = (
    "body{font:16px/1.55 system-ui,sans-serif;color:#242a30;max-width:1250px;margin:35px auto;"
    "padding:0 22px;background:#fafbf9}"
    "h1{font-size:30px}"
    "h2{margin-top:38px;font-size:23px}"
    "p,ul{max-width:1100px}"
    ".lead{font-size:18px}"
    "figure{margin:25px 0}"
    "img{width:100%;height:auto}"
    "figcaption{font-size:13px;color:#525b61}"
    "table{font-size:12px;border-collapse:collapse;width:100%}"
    "td,th{text-align:left;border-bottom:1px solid #d8dcdd;padding:7px}"
    "a{color:#195c9a}"
)


# --- Numbers for the text --------------------------------------------------------------------

screens = summary["pair_screens"]
units = summary["n_units"]
rates = tables["rates_summary"]
types = tables["spike_type_summary"]
matched = tables["type_matched_summary"]
unit_checks = tables["unit_level_summary"]
running_summary = tables["running_tertile_summary"]
time_table = tables["session_time"]


def c(pair, measure, comparison="stationary", sessions="main"):
    """One contrast row; mean, lo and hi are in percentage points except for per-spike measures."""
    rows = contrasts[
        (contrasts.region_pair == pair)
        & (contrasts.measure == measure)
        & (contrasts.comparison == comparison)
        & (contrasts.sessions == sessions)
    ]
    return rows.iloc[0]


def pp(row, digits=2):
    """'-0.33 pp [-0.57, -0.05]' from a contrast row already in percent."""
    return f"{row['mean']:.{digits}f} pp [{row.lo:.{digits}f}, {row.hi:.{digits}f}]"


def stat(row):
    """'-0.33 pp [-0.57, -0.05], shift p = 0.001, q = 0.003'."""
    text = pp(row)
    if pd.notna(row.p_shift):
        text += f", shift {p_text(row.p_shift)}"
    if "q_shift" in row and pd.notna(row.q_shift):
        text += f", q = {row.q_shift:.3f}"
    return text


def level(pair, state, measure="forward", sessions="main"):
    rows = state_summary[
        (state_summary.region_pair == pair)
        & (state_summary.state == state)
        & (state_summary.measure == measure)
        & (state_summary.sessions == sessions)
    ]
    r = rows.iloc[0]
    return f"{r['mean']:.2f}% [{r.lo:.2f}, {r.hi:.2f}]"


def type_value(pair, spike_type, measure="forward"):
    rows = types[
        (types.region_pair == pair)
        & (types.spike_type == spike_type)
        & (types.state == "all")
        & (types.measure == measure)
    ]
    r = rows.iloc[0]
    return f"{r['mean']:.2f}% [{r.lo:.2f}, {r.hi:.2f}]"


def tonic_range(pair, measure="forward"):
    rows = types[
        (types.region_pair == pair)
        & types.spike_type.str.startswith("tonic")
        & (types.state == "all")
        & (types.measure == measure)
    ]
    return f"{rows['mean'].min():.2f}% to {rows['mean'].max():.2f}%"


def burst_fraction(region, state):
    r = rates[(rates.region == region) & (rates.state == state) & (rates.measure == "burst_fraction")].iloc[0]
    return f"{100 * r['mean']:.1f}% [{100 * r.lo:.1f}, {100 * r.hi:.1f}]"


def matched_value(pair, measure):
    r = matched[(matched.region_pair == pair) & (matched.measure == measure)].iloc[0]
    return f"{r['mean']:.2f} pp [{r.lo:.2f}, {r.hi:.2f}]"


def unit_value(pair, measure):
    r = unit_checks[(unit_checks.region_pair == pair) & (unit_checks.measure == measure)].iloc[0]
    return f"{100 * r['mean']:.2f} pp [{100 * r.lo:.2f}, {100 * r.hi:.2f}]"


def per_spike(pair, measure, comparison):
    r = c(pair, measure, comparison)
    return f"{r['mean']:.2f} [{r.lo:.2f}, {r.hi:.2f}]"


def fast_vs_noise(pair="LGd-VISp"):
    """Range over states of the forward coupling before and after the shift predictor."""
    rows = state_summary[(state_summary.region_pair == pair) & (state_summary.sessions == "unflagged")]
    if rows.empty:
        rows = state_summary[
            (state_summary.region_pair == pair) & (state_summary.sessions == "no_time_minimum")
        ]
    fast = rows[rows.measure == "fast"]["mean"]
    noise = rows[rows.measure == "forward"]["mean"]
    return f"{fast.min():.2f}-{fast.max():.2f}%", f"{noise.min():.2f}-{noise.max():.2f}%"


n_main = summary["n_main_stationary_sessions"]
n_running = summary["n_main_running_sessions"]
lgd_visp_screen = screens["LGd-VISp"]
sharp_total = sum(v["n_sharp_forward"] + v["n_sharp_reverse"] for v in screens.values())
pairs_total = sum(v["n_pairs"] for v in screens.values())
fast_range, noise_range = fast_vs_noise()
stationary_minutes = time_table[~time_table.histology_flag].stationary_seconds_per_tertile * 3 / 60
running_share = time_table[~time_table.histology_flag].running_seconds / (
    time_table[~time_table.histology_flag].running_seconds
    + time_table[~time_table.histology_flag].stationary_seconds_per_tertile * 3
)


# --- Figures ---------------------------------------------------------------------------------

fig1 = figures.fig_what_is_measured(
    tables["ccg_shapes"],
    "a  VISp fires slightly more in the 10 ms around an LGd spike",
    "b  No sharp (<5 ms) peak after LGd spikes",
)
fig2 = figures.fig_lgd_visp_states(
    tables["coupling_by_state"],
    state_summary,
    tables["coupling_by_running_tertile"],
    running_summary,
    tables["quintile_summary"],
    [
        "a  Running lowers LGd→VISp coupling",
        "b  A larger pupil lowers it slightly while running",
        "c  No clear trend with stationary pupil",
    ],
)
fig3 = figures.fig_pathway_contrasts(
    contrasts,
    "a  Forward: source leads target by 1-10 ms",
    "b  Reverse: target leads source by 1-10 ms",
)
fig4 = figures.fig_pathway_ccgs(
    tables["ccg_shapes"],
    "After both corrections, coupling is weakest during running in every pathway with a clear peak",
)
fig5 = figures.fig_spike_types(
    types,
    rates,
    [
        "a  Cortex fires after LGd bursts, not before",
        "b  LP bursts lead higher visual areas less clearly",
        "c  Bursts are rare, and rarer during running",
    ],
)
fig6 = figures.fig_matched(matched, "Holding the burst share fixed barely changes the pupil effect")


# --- Tables ----------------------------------------------------------------------------------

screen_table = pd.DataFrame(
    [
        {
            "Pathway (source → target)": pair_label(name),
            "Unit pairs": f"{v['n_pairs']:,}",
            "Sharp, source leads": v["n_sharp_forward"],
            "Sharp, target leads": v["n_sharp_reverse"],
            "Broad, source leads": v["n_broad_forward"],
            "Broad, target leads": v["n_broad_reverse"],
        }
        for name, v in ((n, screens[n]) for n in PAIR_NAMES if n in screens)
    ]
)

result_rows = []
for name in PAIR_NAMES:
    if not (contrasts.region_pair == name).any():
        continue
    stationary = c(name, "forward")
    moving = c(name, "forward", "running")
    locomotion = c(name, "forward", "locomotion")
    result_rows.append(
        {
            "Pathway": pair_label(name),
            "Forward coupling, low pupil": level(name, "low"),
            "High − low pupil, stationary": f"{pp(stationary)}; q = {stationary.q_shift:.3f}",
            "High − low pupil, running": f"{pp(moving)}; q = {moving.q_shift:.3f}",
            "Running − low pupil": pp(locomotion),
            "Sessions (stationary / running)": f"{stationary.n_sessions} / {moving.n_sessions}",
        }
    )
result_table = pd.DataFrame(result_rows)

sessions_table = time_table.assign(
    stationary_minutes=lambda d: (d.stationary_seconds_per_tertile * 3 / 60).round(1),
    running_minutes=lambda d: (d.running_seconds / 60).round(1),
)[
    [
        "session",
        "mouse",
        "histology_flag",
        "stationary_minutes",
        "running_minutes",
        "stationary_ok",
        "running_ok",
    ]
]
sessions_table.columns = [
    "Session",
    "Mouse",
    "Thalamic histology flag",
    "Stationary min (pupil tertiles)",
    "Running min",
    "≥5 min per stationary tertile",
    "≥5 min per running tertile",
]


# --- Report ----------------------------------------------------------------------------------


def direction_range(pair, states=("low", "mid", "high", "running")):
    rows = state_summary[
        (state_summary.region_pair == pair)
        & (state_summary.measure == "direction")
        & (state_summary.sessions == "main")
        & state_summary.state.isin(states)
    ]
    return f"{rows['mean'].min():.2f}% to {rows['mean'].max():.2f}%"


stationary_family = contrasts[
    (contrasts.comparison == "stationary")
    & (contrasts.sessions == "main")
    & contrasts.measure.isin(["forward", "reverse"])
]
significant = stationary_family[stationary_family.q_shift < 0.05]
lgd_visp_flagged = c("LGd-VISp", "forward", sessions="with_flagged")
median_running_share = float(running_share.median())

sections = [
    "<h1>Pupil, running and millisecond coupling along thalamocortical pathways</h1>",
    paragraph(f"""
        <span class="lead">Experiment 4 of the Visual Behavior Neuropixels series. It asks whether spikes pass
        between visual thalamus and cortex differently when the pupil is large, using the same
        {summary["n_sessions"]} sessions ({summary["n_mice"]} mice) as the pupil and running experiments. The
        main results use the {summary["n_unflagged_sessions"]} sessions without thalamic histology flags:
        {units["LGd"]} LGd, {units["LP"]} LP, {units["VISp"]} VISp, {units["VIS_higher"]:,} higher visual and
        {units["SC_MRN"]} SC/MRN units.</span>
    """),
    "<h2>Summary</h2>",
    paragraph(f"""
        Sharp cross-correlogram peaks 1-4 ms after a spike, the usual sign of a monosynaptic connection, were
        almost absent ({sharp_total} of {pairs_total:,} unit pairs across all pathways, and
        {lgd_visp_screen["n_sharp_forward"]} of {lgd_visp_screen["n_pairs"]:,} LGd→VISp pairs). The analysis
        therefore measured fast coupling: extra target spikes 1-10 ms after a source spike, beyond what firing
        changes slower than 25 ms and the flash cycle predict. Running weakened forward coupling in most
        pathways, most for VISp→higher visual ({pp(c("VISp-VIS_higher", "forward", "locomotion"))}) and by
        {pp(c("LGd-VISp", "forward", "locomotion"))} for LGd→VISp. A larger pupil while the mouse was still
        weakened coupling from LGd and LP to higher visual areas, between VISp and higher visual areas, and
        from VISp to LP ({significant["mean"].max():.2f} to {significant["mean"].min():.2f} percentage points,
        q ≤ {significant.q_shift.max():.3f}, {n_main} sessions with at least 5 minutes per pupil tertile), but
        the LGd→VISp change ({pp(c("LGd-VISp", "forward"))}) was not distinguishable from zero. While the
        mouse ran, pupil size changed coupling little; the largest effect was a small drop in LGd→VISp
        coupling ({pp(c("LGd-VISp", "forward", "running"))}, q =
        {c("LGd-VISp", "forward", "running").q_shift:.2f}). LGd and LP burst spikes were followed by five to
        ten times more cortical coupling than tonic spikes, but bursts are 1-5% of thalamic spikes and explain
        little of the pupil effects.
    """),
    "<h2>1. What the cross-correlograms detect</h2>",
    paragraph("""
        For every pair of a source unit and a target unit recorded at the same time, the cross-correlogram
        counts target spikes in 1-ms bins around each source spike. Two corrections remove coincidences that
        need no millisecond coordination. The 25-ms jitter correction subtracts the coincidences expected if
        every target spike moved to a random time within its own 25-ms window, which removes all shared firing
        changes slower than about 25 ms (Smith and Kohn 2008; Amarasingham et al. 2012). The shift predictor
        repeats the count with the target train moved one flash cycle (750 ms) earlier and later, and
        subtracts what survives that shift: coordination locked to the flashes rather than to individual
        spikes (Perkel et al. 1967). A third version uses 5-ms jitter and keeps only structure finer than 5
        ms, which is where a monosynaptic connection appears.
    """),
    embed(
        fig1,
        """
        Figure 1. LGd→VISp cross-correlograms summed over all unit pairs and pooled over states, as excess
        coincidences in percent of the jitter expectation at each lag. Mean over 13 unflagged sessions; bands
        are 95% bootstrap intervals over mice. (a) Gray: after 25-ms jitter correction. Blue: after also
        subtracting the shift predictor. (b) After 5-ms jitter correction. Positive lags: VISp spike after LGd
        spike.
        """,
    ),
    paragraph(f"""
        Summed over all LGd→VISp pairs, VISp fired {fast_range} more often than expected in the 1-10 ms after
        an LGd spike before the shift predictor (range over the four states), and {noise_range} after it, so
        between half and most of the fast coupling was locked to the flash cycle. The corrected
        cross-correlogram is broad: it is positive from about -15 to +10 ms rather than forming a narrow peak
        after zero, and the 5-ms version is flat (Fig. 1b). The pair screens agree (Table 1). Only
        {lgd_visp_screen["n_sharp_forward"]} of {lgd_visp_screen["n_pairs"]:,} LGd→VISp pairs passed the sharp
        test, while {lgd_visp_screen["n_broad_forward"]} passed the same test with 25-ms jitter. LGd→V1
        connections exist in mice, but these probes rarely sample a connected pair: the VISp units span all
        layers and a large part of the retinotopic map, and 1-ms bins blur peaks that last 1-2 ms. The rest of
        this report is about fast coupling, which can come from synchronous common input and shared
        oscillations as well as from direct drive.
    """),
    "<h3>Table 1. Pair screens, 13 unflagged sessions</h3>",
    table_html(screen_table),
    paragraph("""
        Sharp: raw coincidences at lags +1 to +4 ms (or -4 to -1 ms) exceed the 5-ms jitter expectation with
        Poisson p &lt; 10<sup>-6</sup> and at least 20 coincidences, the excess is more than twice that of the
        mirror window, and the largest corrected bin within ±10 ms lies in the window. Broad: the same test
        with 25-ms jitter. Same-probe pairs closer than 100 µm are excluded.
    """),
    paragraph(f"""
        SC/MRN→LP has the highest share of sharp pairs ({screens["SC_MRN-LP"]["n_sharp_forward"]} of
        {screens["SC_MRN-LP"]["n_pairs"]:,}), but too few to analyse by state. They would be worth inspecting
        one by one.
    """),
    "<h2>2. Pupil and the LGd→VISp pathway</h2>",
    embed(
        fig2,
        f"""
        Figure 2. Forward LGd→VISp coupling (VISp spikes 1-10 ms after LGd spikes, both corrections). (a) By
        stationary pupil tertile and during running, in the {n_main} unflagged sessions with at least 5
        minutes per stationary tertile. Gray lines: sessions. Dots: means with 95% intervals over mice. (b) By
        pupil tertile within running, in the {n_running} unflagged sessions with at least 5 minutes per
        running tertile. (c) By stationary pupil quintile, {n_main} sessions; band: 95% interval.
        """,
    ),
    paragraph(f"""
        In the {n_main} sessions with at least 5 minutes in each stationary pupil tertile
        ({summary["n_main_stationary_mice"]} mice), forward LGd→VISp coupling was {level("LGd-VISp", "low")}
        at low pupil, {level("LGd-VISp", "mid")} at mid and {level("LGd-VISp", "high")} at high pupil, and
        {level("LGd-VISp", "running")} during running (Fig. 2a). The high-minus-low difference
        ({stat(c("LGd-VISp", "forward"))}) is not distinguishable from zero, and the quintiles show no clear
        trend (Fig. 2c). Running lowered coupling by {pp(c("LGd-VISp", "forward", "locomotion"))}.
    """),
    paragraph(f"""
        Most mice ran for most of the session (median {100 * median_running_share:.0f}% of the analysed time),
        which is why only {n_main} sessions have enough stationary time. Pupil size still varies during
        running, so the same comparison was made within running bins. There, a larger pupil lowered forward
        LGd→VISp coupling by {stat(c("LGd-VISp", "forward", "running"))} and raised reverse coupling (VISp
        leading) by {stat(c("LGd-VISp", "reverse", "running"))} ({n_running} sessions; Fig. 2b). Neither
        survives correction across pathways. Adding the one histology-flagged session with enough stationary
        time brings the stationary LGd→VISp shift test below 0.05 ({stat(lgd_visp_flagged)}), although the
        interval across mice still includes zero. A modest pupil effect on LGd→VISp coupling is therefore
        possible, but these data cannot establish it.
    """),
    "<h2>3. Other pathways</h2>",
    embed(
        fig3,
        f"""
        Figure 3. Change in forward and reverse coupling for each pathway: high minus low pupil while
        stationary ({n_main} sessions; SC/MRN→LP 4), high minus low pupil while running ({n_running} sessions;
        SC/MRN→LP 8), and running minus the low-pupil stationary state ({n_main} sessions). Dots: means over
        sessions; bars: 95% intervals over mice. One percentage point means coupling changed by 1% of the
        jitter expectation.
        """,
    ),
    "<h3>Table 2. Forward coupling by pathway (main sessions)</h3>",
    table_html(result_table),
    paragraph("""
        Coupling and differences are in percent (pp: percentage points) of the 25-ms jitter expectation, with
        95% intervals over mice. q: Benjamini-Hochberg adjusted circular-shift p-value across the 7 pathways
        and 2 directions of each comparison.
    """),
    paragraph(f"""
        Running lowered forward coupling wherever coupling was measurable: VISp→higher visual
        {pp(c("VISp-VIS_higher", "forward", "locomotion"))}, LGd→higher visual
        {pp(c("LGd-VIS_higher", "forward", "locomotion"))}, LP→higher visual
        {pp(c("LP-VIS_higher", "forward", "locomotion"))} and LGd→LP
        {pp(c("LGd-LP", "forward", "locomotion"))}. The drop is not an artifact of dividing by a larger jitter
        expectation when firing rates rise. In absolute terms, extra VISp spikes per 1000 LGd spikes per VISp
        unit changed by {per_spike("LGd-VISp", "forward_per_spike", "locomotion")} and extra higher-visual
        spikes per 1000 VISp spikes per unit by
        {per_spike("VISp-VIS_higher", "forward_per_spike", "locomotion")}.
    """),
    paragraph(f"""
        A larger pupil while still weakened forward coupling from LGd ({stat(c("LGd-VIS_higher", "forward"))})
        and LP ({stat(c("LP-VIS_higher", "forward"))}) to higher visual areas, coupling between VISp and
        higher visual areas in both directions ({stat(c("VISp-VIS_higher", "forward"))};
        {stat(c("VISp-VIS_higher", "reverse"))}), and coupling in which VISp leads LP
        ({stat(c("LP-VISp", "reverse"))}). These effects are about half the size of the running effects. The
        LGd→ and LP→higher visual effects also appear in the median reference unit
        ({unit_value("LGd-VIS_higher", "median_unit_forward")} and
        {unit_value("LP-VIS_higher", "median_unit_forward")}). For VISp→higher visual the median unit shows no
        change ({unit_value("VISp-VIS_higher", "median_unit_forward")}), while the population effect survives
        dropping the most coupled unit ({unit_value("VISp-VIS_higher", "forward_without_top_unit")}); that
        effect comes from a subset of strongly coupled units. Within running, pupil size changed coupling
        between VISp and higher visual areas by no more than
        {abs(c("VISp-VIS_higher", "forward", "running")["mean"]):.2f} pp.
    """),
    paragraph(f"""
        The lead between areas followed the visual hierarchy. VISp led higher visual areas in every state
        (forward minus reverse coupling {direction_range("VISp-VIS_higher")}), and this lead did not change
        with stationary pupil ({stat(c("VISp-VIS_higher", "direction"))}) or running
        ({pp(c("VISp-VIS_higher", "direction", "locomotion"))}). LP led higher visual areas at low pupil
        ({level("LP-VIS_higher", "low", "direction")}) and less at high pupil
        ({level("LP-VIS_higher", "high", "direction")}) and during running
        ({level("LP-VIS_higher", "running", "direction")}). SC/MRN→LP coupling was not measurable: only 4-8
        sessions had enough units, and superficial SC, the layer that projects to LP, was not recorded.
    """),
    embed(
        fig4,
        f"""
        Figure 4. Cross-correlograms after both corrections for each pathway at low pupil, high pupil and
        during running, as excess coincidences in percent of the jitter expectation at each lag. Mean over the
        {n_main} main stationary sessions; bands: 95% intervals over mice. Positive lags: the target (second
        region) fires after the source.
        """,
    ),
    "<h2>4. Thalamic bursts</h2>",
    paragraph(f"""
        Bursts were defined as in the pupil experiment: at least 100 ms of silence, then spikes at intervals
        of 4 ms or less (Lu et al. 1992). Pooled over states, an LGd burst spike was followed by far more VISp
        coupling than a tonic spike: {type_value("LGd-VISp", SPIKE_TYPES[0])} for the first spike of a burst,
        {type_value("LGd-VISp", SPIKE_TYPES[1])} and {type_value("LGd-VISp", SPIKE_TYPES[2])} for later
        spikes, against {tonic_range("LGd-VISp")} for tonic spikes (Fig. 5a). VISp did not fire more than
        expected just before a first burst spike ({type_value("LGd-VISp", SPIKE_TYPES[0], "reverse")}), so the
        excess runs from LGd to cortex. LP bursts showed a similar excess onto higher visual areas
        ({type_value("LP-VIS_higher", SPIKE_TYPES[0])} after a first burst spike), with a weaker asymmetry
        ({type_value("LP-VIS_higher", SPIKE_TYPES[0], "reverse")} before it). The 1-10 ms window after a first
        burst spike contains the rest of the burst, so these values describe whole bursts rather than single
        spikes. The result fits the high efficacy of thalamic bursts at thalamocortical synapses in awake
        rabbits (Swadlow and Gusev 2001), though fast coupling cannot separate synaptic efficacy from
        synchronous common input.
    """),
    embed(
        fig5,
        """
        Figure 5. (a, b) Coupling after (colored) and before (gray) each type of LGd or LP spike, pooled over
        states, 13 unflagged sessions. Shaded columns: burst spikes by position; tonic spikes are split by the
        interval since the previous spike. (c) Percentage of spikes in bursts per state, mean over sessions of
        unit means, 13 unflagged sessions. Bars: 95% intervals over mice.
        """,
    ),
    paragraph(f"""
        Bursts made up {burst_fraction("LGd", "low")} of LGd spikes at low pupil,
        {burst_fraction("LGd", "high")} at high pupil and {burst_fraction("LGd", "running")} during running;
        for LP the values were {burst_fraction("LP", "low")}, {burst_fraction("LP", "high")} and
        {burst_fraction("LP", "running")} (Fig. 5c). Fewer bursts at high pupil do not explain the pupil
        effects. Holding each pathway's mix of spike types fixed changed the effect little: for LP→higher
        visual the observed change was {matched_value("LP-VIS_higher", "raw_effect")} and the matched change
        {matched_value("LP-VIS_higher", "matched_effect")} (Fig. 6). Bursts are too rare to carry much of the
        total coupling.
    """),
    embed(
        fig6,
        f"""
        Figure 6. High minus low stationary pupil, forward coupling, observed and with the mix of spike types
        (bursts, and tonic spikes by preceding interval) held at its average over the two tertiles. {n_main}
        main sessions; bars: 95% intervals over mice.
        """,
    ),
    "<h2>Methods</h2>",
    paragraph("""
        <b>Data.</b> The 16 sessions were chosen for the shared experiments by thalamic coverage (at least 15
        good units in LGd and LP and at least 20 in VISp) and downloaded from the Allen Institute's S3 bucket
        with hash checks. Units passed the standard quality filters (quality good, amplitude cutoff &lt; 0.1,
        presence ratio &gt; 0.9, ISI violations &lt; 0.5). Regions: LGd; LP; VISp; higher visual areas (VISl,
        VISal, VISrl, VISam, VISpm and the remaining VIS labels); SC/MRN (deep SC layers and MRN). Three
        sessions with thalamic histology flags are excluded from the main results.
    """),
    paragraph("""
        <b>States.</b> The analysis covers the active task, the 5-minute spontaneous block and the passive
        replay (blocks 0, 3 and 5) in 1-s bins, without bins that overlap invalid recording intervals. The
        pupil trace was cleaned, filtered at 1 Hz and z-scored with the pupil experiment's code. A bin is
        stationary below 2 cm/s and running at 5 cm/s or more. Pupil tertiles are cut within each block,
        separately for stationary and running bins. A comparison uses a session only if each of its tertiles
        has at least 5 minutes (Table 3).
    """),
    paragraph("""
        <b>Cross-correlograms.</b> Spike times were put on a 1-ms grid. For each source unit, the
        cross-correlogram against each target unit was computed for lags of ±50 ms, separately by state and,
        for LGd and LP sources, by spike type. The 25-ms and 5-ms jitter expectations have closed forms
        (ccg.py). The shift predictor uses the target train moved by ±750 ms, averaged and jitter-corrected
        the same way. Same-probe pairs closer than 100 µm were excluded. Measures: forward coupling is the
        excess over lags +1 to +10 ms after both corrections, divided by the 25-ms jitter expectation over the
        same lags; reverse coupling uses lags -10 to -1 ms; the absolute version divides the excess by the
        number of source spikes and target units. Spike types: burst spikes by position (first, second, third
        or later), and tonic spikes by the interval since the previous spike (&lt;10, 10-30, 30-100, ≥100 ms).
    """),
    paragraph("""
        <b>Statistics.</b> Sessions are the unit of replication. Means across sessions carry 95% bootstrap
        intervals from 10,000 resamples of mice. For each pupil contrast, the pupil trace of each session was
        shifted circularly within each block by at least 30 s, 999 times, and the mean contrast across
        sessions was compared with its shifted distribution. Benjamini-Hochberg q-values cover the 7 pathways
        and 2 directions of each comparison. The running-minus-low contrast has no shift null, because running
        cannot be shifted independently of the spikes.
    """),
    paragraph(f"""
        <b>Validation.</b> validate.py checks the code on synthetic spike trains. The cross-correlograms match
        a brute-force count exactly, and the closed-form jitter expectations match brute force to
        {max(v["expected"] for v in validation["brute_force_max_error"].values()):.0e} and the mean of 1000
        jitter surrogates within |z| &lt; {max(validation["monte_carlo_jitter_max_abs_z"].values()):.1f}. An
        injected 2-3 ms connection with efficacy 0.05 passed both pair screens and was recovered at
        {validation["recovery"]["connected_sharp_estimate"]:.4f} (expected
        {validation["recovery"]["expected_sharp_recovery"]:.4f}), while an unconnected pair with shared input
        passed neither. For two trains driven by the same periodic flash, coupling fell from
        {100 * validation["shift_predictor"]["relative_fast_coupling"]:.1f}% after jitter correction to
        {100 * validation["shift_predictor"]["relative_after_shift_predictor"]:.1f}% after the shift
        predictor. Pilots on 5 real sessions found the broad, non-monosynaptic peaks that led to this design.
    """),
    "<h2>Limitations</h2>",
    "<ul>"
    + "".join(
        f"<li>{prose(item)}</li>"
        for item in [
            """No monosynaptic connections could be studied. Fast coupling mixes direct drive,
            synchronous common input and shared oscillations, and the lead of one area over another does
            not show that it drives the other.""",
            """The shift predictor removes coordination locked to the 750-ms flash cycle. Image identity,
            licks and rewards are not periodic, and their fast effects remain.""",
            f"""The stationary pupil comparison rests on {n_main} sessions. Mice that sat still for long
            enough may differ from mice that ran most of the time.""",
            """Pupil, running, licking, task engagement and time in session covary. The comparisons within
            blocks and within running reduce but do not remove this.""",
            """Population sums weight units by their firing. The unit-level checks show that the VISp→higher
            visual pupil effect depends on a subset of strongly coupled units.""",
            """Many measures were computed. q-values correct across pathways and directions within each
            comparison, not across measures; the main measure was fixed in advance.""",
            """The corrected LGd→VISp cross-correlogram has two broad humps about 14 ms apart (Fig. 1a), which
            would fit a shared oscillation near 70 Hz such as the narrowband gamma rhythm that LGd relays to
            V1
            (Saleem et al. 2017). This was not tested.""",
            """Motor thalamus (VAL, VM), VPM/VPL and superficial SC were not recorded in these sessions.""",
        ]
    )
    + "</ul>",
    "<h3>Table 3. Sessions</h3>",
    table_html(sessions_table),
    "<h2>Files</h2>",
    paragraph("""
        code/ holds the analysis (see code/README.md). results/ holds every table behind the figures:
        coupling_by_state.csv, coupling_by_running_tertile.csv and coupling_by_quintile.csv per session;
        coupling_summary.csv, running_tertile_summary.csv, pupil_contrasts.csv and quintile_summary.csv across
        sessions; ccg_shapes.csv for Figures 1 and 4; coupling_by_spike_type.csv, spike_type_summary.csv,
        type_matched_effect.csv and type_matched_summary.csv for Figures 5 and 6; rates_by_state.csv,
        unit_level_checks.csv, pair_screens.csv, session_time.csv, validation.json and summary.json.
    """),
    "<h2>References</h2>",
    "<ul>"
    + "".join(
        f"<li>{item}</li>"
        for item in [
            "Amarasingham A, Harrison MT, Hatsopoulos NG, Geman S (2012). Conditional modeling and the jitter"
            " method of spike resampling. J Neurophysiol 107:517-531.",
            "Lu SM, Guido W, Sherman SM (1992). Effects of membrane voltage on receptive field properties of"
            " lateral geniculate neurons in the cat. J Neurophysiol 68:2185-2198.",
            "Perkel DH, Gerstein GL, Moore GP (1967). Neuronal spike trains and stochastic point processes."
            " II. Simultaneous spike trains. Biophys J 7:419-440.",
            "Saleem AB, Lien AD, Krumin M, et al. (2017). Subcortical source and modulation of the narrowband"
            " gamma oscillation in mouse visual cortex. Neuron 93:315-322.",
            "Smith MA, Kohn A (2008). Spatial and temporal scales of neuronal correlation in primary visual"
            " cortex. J Neurosci 28:12591-12603.",
            "Swadlow HA, Gusev AG (2001). The impact of 'bursting' thalamic impulses at a neocortical"
            " synapse. Nat Neurosci 4:402-408.",
        ]
    )
    + "</ul>",
]

html = (
    '<!doctype html><html lang="en"><meta charset="utf-8"><title>Pupil and thalamocortical pathways</title>'
    f"<style>{STYLE}</style><body>" + "\n".join(sections) + "</body></html>"
)
(EXPERIMENT / "report.html").write_text(html)
print("Report bytes", len(html.encode()))
