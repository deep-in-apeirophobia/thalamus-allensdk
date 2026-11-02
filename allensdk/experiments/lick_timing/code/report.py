"""Build report.html from results/ and figs/ (standard library only).

Usage:  python3 report.py <experiment folder>
"""
import base64
import csv
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
RES, FIG = ROOT / "results", ROOT / "figs"
S = json.load(open(RES / "summary.json"))


def rows(name):
    return list(csv.DictReader(open(RES / name)))


LAT = {r["region"]: r for r in rows("latencies_change_aligned.csv") if r["include_flagged"] == "False"}
LATF = {r["region"]: r for r in rows("latencies_change_aligned.csv") if r["include_flagged"] == "True"}
DEC = {(r["contrast"], r["region"], r["N"]): r for r in rows("decoding_onsets.csv") if r["include_flagged"] == "False"}
DECF = {(r["contrast"], r["region"], r["N"]): r for r in rows("decoding_onsets.csv") if r["include_flagged"] == "True"}
LK = {(r["region"], r["cond"]): r for r in rows("lick_aligned_ramps.csv") if r["include_flagged"] == "False"}
RHO = {r["region"]: r for r in rows("rt_correlations.csv") if r["include_flagged"] == "False"}
LOCK = {(r["region"], r["tertile"]): r for r in rows("rt_tertile_locking.csv")}
BEH = rows("behavior_per_session.csv")
NAMES = {"LGd": "LGd", "LP": "LP", "VISp": "VISp", "VIS_higher": "higher visual areas", "SC_MRN": "SC/MRN",
         "MG": "MG", "post_thal": "posterior thalamus", "other_thal": "other thalamus"}
SHORT = {"LGd": "LGd", "LP": "LP", "VISp": "VISp", "VIS_higher": "VIS higher", "SC_MRN": "SC/MRN",
         "MG": "MG", "post_thal": "post. thal.", "other_thal": "other thal."}
ORDER = ["LGd", "LP", "VISp", "VIS_higher", "SC_MRN", "MG", "post_thal", "other_thal"]


def f(x, nd=0):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "–"
    if v != v:
        return "–"
    return f"{v:.{nd}f}"


def ci(r, key, nd=0, unit=" ms"):
    """'v (lo–hi) unit' from a row with key_ms, key_lo, key_hi columns."""
    v, lo, hi = r.get(f"{key}_ms", r.get(key)), r.get(f"{key}_lo"), r.get(f"{key}_hi")
    if f(v) == "–":
        return "not detected"
    return f"{f(v, nd)}{unit} ({f(lo, nd)}–{f(hi, nd)})"


def bci(key, scale=1.0, nd=2, unit=""):
    v = S[key]
    return f"{v[0] * scale:.{nd}f}{unit} ({v[1] * scale:.{nd}f}–{v[2] * scale:.{nd}f})"


def img(name, alt):
    b = base64.b64encode((FIG / f"{name}.png").read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b}" alt="{alt}">'


def table(header, body, cls=""):
    h = "".join(f"<th>{x}</th>" for x in header)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in body)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def dec_cell(contrast, g, N="10", src=DEC):
    r = src.get((contrast, g, N))
    if r is None:
        return "n/a"
    if f(r["cross_ms"]) == "–":
        return f"not detected ({r['n_sessions']})"
    return f"{f(r['cross_ms'])} ({f(r['cross_lo'])}–{f(r['cross_hi'])}) [{r['n_sessions']}]"


# ------------------------------------------------------------------ numbers used in the text
nT = len([b for b in BEH if b["excluded"] == "False"])
nM = S["n_mice_task"]
lg, lp, v1, vh, sc = (LAT[g] for g in ("LGd", "LP", "VISp", "VIS_higher", "SC_MRN"))
rtp = S["rt_pooled_pct"]
tm = S["rt_tertile_medians"]
nle = S["n_lick_events"]


def lk(g, c, key="ramp_onset_ms"):
    r = LK.get((g, c))
    return r[key] if r else None


def ramp(g, c):
    r = LK[(g, c)]
    if f(r["ramp_onset_ms"]) == "–" or float(r["ramp_bootfrac"]) < 0.5:
        return "no consistent onset"
    return f"{f(r['ramp_onset_ms'])} ms ({f(r['ramp_lo'])} to {f(r['ramp_hi'])})"


def pre100(g, c):
    r = LK[(g, c)]
    return f"{float(r['pre100_mean_hz']):+.1f} Hz ({float(r['pre100_lo']):+.1f} to {float(r['pre100_hi']):+.1f})"


def rho(g, k):
    r = RHO[g]
    return f"ρ = {float(r[k + '_rho']):+.2f} ({float(r[k + '_lo']):+.2f} to {float(r[k + '_hi']):+.2f}; p = {float(r[k + '_p']):.3f}; n = {r['n_sessions']})"


def smf(g, key="onset"):
    r = RHO[g]
    return f"{float(r[key + '_slow_minus_fast_ms']):+.1f} ms ({float(r[key + '_smf_lo']):+.1f} to {float(r[key + '_smf_hi']):+.1f})"


def lock(g, t):
    r = LOCK.get((g, t))
    return f(r["lick_half_rise_ms"]) if r else "–"


def lockci(g, t):
    r = LOCK.get((g, t))
    return f"{f(r['lick_half_rise_ms'])} ms ({f(r['lo'])} to {f(r['hi'])})" if r else "–"


dc = lambda c, g: dec_cell(c, g)  # noqa: E731


def dct(c, g):
    r = DEC[(c, g, "10")]
    return f"{f(r['cross_ms'])} ms ({f(r['cross_lo'])}–{f(r['cross_hi'])})"

CURV = json.load(open(RES / "decoding_curves.json"))


def acc_rng(c, g, t0=100, t1=150):
    """Range of the session-averaged accuracy over window ends t0..t1 ms."""
    e, m = CURV["ends_ms"], CURV[f"{c}_{g}_N10"]["mean"]
    v = [m[i] for i, t in enumerate(e) if t0 <= t <= t1]
    return f"{min(v):.2f}–{max(v):.2f}"

D10 = lambda c, g, k="cross_ms": DEC[(c, g, "10")][k] if (c, g, "10") in DEC else None  # noqa: E731

lat_table = table(
    ["Region", "Sessions (mice)", "Units", "Onset, all units", "Onset, 10 units", "Half-max", "Change-signal onset",
     "Change-signal half-max (session mean)", "Hit ≠ miss (session mean)"],
    [[SHORT[g], f"{LAT[g]['n_sessions']} ({LAT[g]['n_mice']})", LAT[g]["n_units_total"],
      ci(LAT[g], "onset") + f" [{LAT[g]['onset_n']}]", ci(LAT[g], "onset_N10") + f" [{LAT[g]['onset_N10_n']}]",
      ci(LAT[g], "half"), ci(LAT[g], "chg_onset") + f" [{LAT[g]['chg_onset_n']}]",
      ci(LAT[g], "grand_chg_half"),
      ci(LAT[g], "hitmiss_psth_onset") if float(LAT[g].get("hitmiss_psth_bootfrac") or 0) >= 0.5 else "not stable"]
     for g in ORDER])

dec_table = table(
    ["Region", "Change vs repeat, 10 units", "Change vs repeat, 20 units", "Hit vs miss, 10 units",
     "Hit vs miss, 20 units", "Hit vs miss, pre-change accuracy (10 units)"],
    [[SHORT[g], dc("change", g), dec_cell("change", g, "20"), dc("hitmiss", g), dec_cell("hitmiss", g, "20"),
      f(DEC[("hitmiss", g, "10")]["pre_acc"], 3) if ("hitmiss", g, "10") in DEC else "n/a"] for g in ORDER])

lick_table = table(
    ["Region", "Onset before hit lick", "Onset before no-change lick", "Last 100 ms, hit", "Last 100 ms, no-change"],
    [[SHORT[g], ramp(g, "hit") + (" ↓" if LK[(g, "hit")]["sign"] == "-1" else " ↑" if LK[(g, "hit")]["sign"] == "1" else ""),
      ramp(g, "nochange") + (" ↓" if LK[(g, "nochange")]["sign"] == "-1" else " ↑" if LK[(g, "nochange")]["sign"] == "1" else ""),
      pre100(g, "hit"), pre100(g, "nochange")] for g in ORDER])

FLR = {r["region"]: r for r in rows("flash_lick.csv") if r["include_flagged"] == "False"}
FLRF = {r["region"]: r for r in rows("flash_lick.csv") if r["include_flagged"] == "True"}
CASC = rows("cascade.csv")


def flv(g, key, nd=0):
    return f(FLR[g].get(key), nd)


def flci(g, key):
    r = FLR[g]
    if f(r.get(f"{key}_ms")) == "–":
        return "not stable"
    return f"{f(r[key + '_ms'])} ms ({f(r[key + '_lo'])}–{f(r[key + '_hi'])})"


def flpsth(g):
    r = FLR[g]
    if f(r["psth_diff_onset_ms"]) == "–" or float(r["psth_diff_bootfrac"]) < 0.5:
        return "no stable onset"
    return f"{f(r['psth_diff_onset_ms'])} ms ({f(r['psth_diff_lo'])}–{f(r['psth_diff_hi'])})"


flm = S["flash_lick_session_median"]
# sensitivity to the histology-flagged sessions (thalamic groups)
sens = []
for g in ("LGd", "LP", "post_thal"):
    sens.append(f"{SHORT[g]} onset {f(LAT[g]['onset_ms'])} vs {f(LATF[g]['onset_ms'])} ms, change-signal onset "
                f"{f(LAT[g]['chg_onset_ms'])} vs {f(LATF[g]['chg_onset_ms'])} ms, hit/miss rise "
                f"{f(DEC[('hitmiss', g, '10')]['cross_rel_ms'])} vs {f(DECF[('hitmiss', g, '10')]['cross_rel_ms'])} ms")
SENS = "; ".join(sens)

BODY = f"""
<h1>When does the mouse decide to lick? Timing of visual, thalamic and midbrain signals in the VBN change-detection task</h1>
<p class="meta">Experiment <code>lick_timing</code> · Visual Behavior Neuropixels, {nT} sessions from {nM} mice · generated by <code>code/</code> on the analysis droplet</p>

<div class="summary"><p>Motor thalamus (VAL/VM) was not recorded, so the analysis compares the recorded thalamic groups with SC/MRN as the premotor
stage ({nT} sessions, {nM} mice; thalamic results from 12 sessions without histology flags).
After an image change, LGd and VISp responded first (onset {f(lg["onset_N10_ms"])} and {f(v1["onset_N10_ms"])} ms with
10 units per region), then higher visual areas ({f(vh["onset_N10_ms"])} ms), LP ({f(lp["onset_N10_ms"])} ms) and SC/MRN
({f(sc["onset_N10_ms"])} ms), and a change-specific signal followed at 43–55 ms in all visual regions.
Whether the mouse would lick (hit vs miss) was decodable from 50–60 ms in LGd and visual cortex, together with the visual
response, but grew largest in SC/MRN (accuracy {f(D10("hitmiss", "SC_MRN", "acc_at_200ms"), 2)} at 200 ms, half-rise
{f(D10("hitmiss", "SC_MRN", "half_ms"))} ms), about 250 ms before the median first lick at {f(S["beh_rt_median"][0] * 1000)} ms.
SC/MRN and posterior thalamus carried the same signal for repeated flashes that the mouse licked to without any change,
from {f(FLR["SC_MRN"]["cross_rel_ms"])}–{f(FLR["post_thal"]["cross_rel_ms"])} ms after the flash, and on hits its timing
appeared to follow the change rather than the lick: it behaves as a flash-evoked decision signal, not a slow motor ramp.
Neither the latency nor the size of the early visual response predicted reaction time (slow minus fast tertile onset within
±4 ms in LGd, LP, VISp, higher visual areas and SC/MRN; all |ρ| ≤ 0.11), while visual cortex and LGd fell slightly below
their flash-locked response 50–100 ms before the lick.</p></div>

<p class="note"><b>Motor thalamus was not recorded.</b> VAL, VM, VPM and VPL contain essentially no units in these sessions, so a
"mobility thalamus" comparison is not possible with this dataset. The analysis uses the thalamic groups that were recorded
(LGd, LP, MG, posterior thalamus, other thalamus) and the deep superior colliculus with the midbrain reticular nucleus
(SC/MRN) as the closest premotor structure.</p>

<h2>1. Behaviour: when the mouse licks</h2>
{img("fig1_behavior", "Behaviour")}
<p class="cap"><b>Figure 1.</b> (a) Hit and false-alarm rates on engaged trials; gray lines are sessions, the black line the
median. (b) Cumulative distribution of the first lick after the change flash on engaged hits (black: pooled; gray: sessions)
and after the sham-change flash on catch-trial false alarms (dashed). (c) Spontaneous licks (lick-bout onsets with no change
in the preceding 1.5 s) by time since the last image-flash onset.</p>
<p>On engaged trials the median session hit rate was {bci("beh_hit_rate_eng")}, the false-alarm rate {bci("beh_fa_rate_eng")}
and d′ {bci("beh_dprime_eng")} (median and 95% bootstrap CI across {nT} sessions; all trials: d′ {bci("beh_dprime")}).
The first lick on hits came a median {bci("beh_rt_median", 1000, 0, " ms")} after the display-corrected change flash
(median of session medians). Pooled over {S["beh_n_hits_eng_total"]} engaged hits, the 5th, 50th and 95th percentiles were
{rtp[0] * 1000:.0f}, {rtp[2] * 1000:.0f} and {rtp[4] * 1000:.0f} ms. Reward followed the first lick by about 10 ms
(median reward time {bci("beh_reward_lat_median", 1000, 0, " ms")} after the change).
Catch-trial false alarms were rare: {S["beh_n_fa_total"]} in total, 0–9 per session. Their first lick came
{S["fa_lat_pooled_median"] * 1000:.0f} ms (IQR {S["fa_lat_pooled_iqr"][0] * 1000:.0f}–{S["fa_lat_pooled_iqr"][1] * 1000:.0f})
after the sham change.
Licks without a change were far more common outside catch trials: {S["beh_n_early_total"]} spontaneous lick-bout onsets,
most of which aborted the trial. They were locked to the flash sequence, with a median of
{S["early_phase_pct"][1] * 1000:.0f} ms (IQR {S["early_phase_pct"][0] * 1000:.0f}–{S["early_phase_pct"][2] * 1000:.0f})
after the previous flash, a delay close to the hit reaction time. These licks behave like false alarms to repeated flashes,
and section 4 pools them with catch-trial false alarms as "no-change licks".</p>

<h2>2. Change-aligned responses by region</h2>
{img("fig2_psth_hit_miss", "PSTHs")}
<p class="cap"><b>Figure 2.</b> Population PSTHs (2 ms bins, Gaussian σ = 2 ms, baseline −200 to 0 ms subtracted) aligned to the
change flash on engaged hits (solid) and misses (dashed), and to the preceding repeated flash on the same trials (gray).
Mean ± SEM across sessions. Thalamic panels exclude the three histology-flagged sessions. Misses are shown for sessions
with at least 5 engaged misses.</p>
{img("fig3_latencies", "Latencies")}
<p class="cap"><b>Figure 3.</b> (a) Session-averaged difference between the change-flash and preceding-flash responses,
normalised to its peak. (b) Per-session latencies: visual onset with 10 randomly drawn units (filled circles), visual half-max
with all units (squares) and onset of the change-minus-repeat difference (open diamonds). Median and 95% bootstrap CI across
sessions.</p>
<p>LGd, VISp and the higher visual areas responded first. Per-session onsets (first 10 ms run above baseline + 3 SD) were
{ci(lg, "onset")} in LGd, {ci(v1, "onset")} in VISp and {ci(vh, "onset")} in the higher visual areas.
LP followed at {ci(lp, "onset")} and SC/MRN at {ci(sc, "onset")}. With unit counts matched at 10 per region the order was the
same: LGd {ci(lg, "onset_N10")}, VISp {ci(v1, "onset_N10")}, higher visual {ci(vh, "onset_N10")}, LP {ci(lp, "onset_N10")},
SC/MRN {ci(sc, "onset_N10")}. Posterior thalamus, MG and other thalamus responded later and weakly, and not in every
session (Table 1).
The change signal, the difference between the response to the change flash and to the preceding repeated flash, began
{ci(vh, "chg_onset")} after the change in higher visual areas, {ci(v1, "chg_onset")} in VISp, {ci(lg, "chg_onset")} in LGd
and {ci(lp, "chg_onset")} in LP. In the session-averaged traces LP reached half of its peak change signal first,
at {ci(lp, "grand_chg_half")}, compared with {ci(lg, "grand_chg_half")} for LGd and {ci(v1, "grand_chg_half")} for VISp.
LP's change signal is thus not the first to start but the first to become large, consistent with LP's weak response to
the repeated image (about half of its change response; Figure 2).
Responses on hits exceeded those on misses from the start of the response in higher visual areas
({ci(vh, "hitmiss_psth_onset")}) and from
{ci(v1, "hitmiss_psth_onset")} in VISp. The hit–miss difference was large in SC/MRN and posterior thalamus, which
responded on hits but little on misses. The mean LGd and LP responses showed no stable hit–miss difference in the first 300 ms.</p>
<p class="cap"><b>Table 1.</b> Change-aligned latencies (ms): median (95% bootstrap CI) across sessions; [n sessions with a
detected value]. "Session mean" columns are measured on the session-averaged trace with a session bootstrap. Thalamic rows
exclude histology-flagged sessions.</p>
{lat_table}

<h2>3. When each region carries change and choice information</h2>
{img("fig4_decoding", "Decoding")}
<p class="cap"><b>Figure 4.</b> Cross-validated decoding from 10 randomly drawn units per region, in causal 50 ms windows
labelled by their end. (a) Change flash vs the preceding repeated flash of the same trial. (b) Hit vs miss on the change flash
(engaged trials, classes balanced; sessions with ≥ 10 engaged misses). Mean ± SEM across sessions. Ticks: first time the
session-averaged accuracy exceeds the 99th percentile of the label-shuffle null for 3 consecutive steps; for hit vs miss
the curve is first referred to its own pre-change level.</p>
<p>Change information appeared in every region within the first 50–70 ms. With 10 units per region, the session-averaged
accuracy for change vs repeat first exceeded the shuffle threshold in windows ending at {dct("change", "LP")} in LP,
{dct("change", "VISp")} in VISp, {dct("change", "VIS_higher")} in higher visual areas, {dct("change", "LGd")} in LGd,
{dct("change", "post_thal")} in posterior thalamus and {dct("change", "SC_MRN")} in SC/MRN. LP's interval reaches 0 because
some bootstrap samples crossed the threshold by chance before the change. With a 10 ms step the visual regions cannot be
ordered. Between 100 and 150 ms LP's change accuracy ({acc_rng("change", "LP")}) was higher than LGd's
({acc_rng("change", "LGd")}) but lower than that of VISp ({acc_rng("change", "VISp")}) and the higher visual areas
({acc_rng("change", "VIS_higher")}).
Hit vs miss was decodable above chance even before the change (pre-change accuracy
{min(float(r["pre_acc"]) for k, r in DEC.items() if k[0] == "hitmiss" and k[2] == "10"):.2f}–{max(float(r["pre_acc"]) for k, r in DEC.items() if k[0] == "hitmiss" and k[2] == "10"):.2f}),
which reflects slow state differences between hit and miss trials. Referred to that pre-change level, hit vs miss information rose at
{f(D10("hitmiss", "LGd", "cross_rel_ms"))} ms in LGd
({f(D10("hitmiss", "LGd", "cross_rel_lo"))}–{f(D10("hitmiss", "LGd", "cross_rel_hi"))}),
{f(D10("hitmiss", "VISp", "cross_rel_ms"))} ms in VISp, {f(D10("hitmiss", "VIS_higher", "cross_rel_ms"))} ms in higher
visual areas, {f(D10("hitmiss", "LP", "cross_rel_ms"))} ms in LP, {f(D10("hitmiss", "post_thal", "cross_rel_ms"))} ms in
posterior thalamus and {f(D10("hitmiss", "SC_MRN", "cross_rel_ms"))} ms
({f(D10("hitmiss", "SC_MRN", "cross_rel_lo"))}–{f(D10("hitmiss", "SC_MRN", "cross_rel_hi"))}) in SC/MRN.
In LGd and visual cortex this information arrives with the visual response itself and stays near 0.6
(100–150 ms: LGd {acc_rng("hitmiss", "LGd")}, VISp {acc_rng("hitmiss", "VISp")}). In cortex it matches the larger
response on hits (Figure 2); in LGd, where the mean response barely differs, it must be carried by the pattern across
units. In SC/MRN it kept growing, reaching {f(D10("hitmiss", "SC_MRN", "acc_at_200ms"), 2)} by 200 ms,
with a half-rise at {f(D10("hitmiss", "SC_MRN", "half_ms"))} ms
({f(D10("hitmiss", "SC_MRN", "half_lo"))}–{f(D10("hitmiss", "SC_MRN", "half_hi"))}), well before the first lick
(5th percentile of hit RTs: {rtp[0] * 1000:.0f} ms). The second rise after ~350 ms in all regions coincides with licking
and reward.</p>
<p class="cap"><b>Table 3.</b> Decoding onsets (ms; window end): session-averaged curve, 95% CI from a session bootstrap,
[n sessions]. Hit-vs-miss onsets in this table use the absolute shuffle threshold; where pre-change accuracy already exceeds
it (SC/MRN), the onset is 0 and the baseline-referred onset in the text applies.</p>
{dec_table}
{img("fig5b_flash_lick", "Lick vs no-lick flashes")}
<p class="cap"><b>Figure 4b.</b> Repeated (non-change) flashes during engaged periods that were followed by a lick-bout onset
150–750 ms later ("lick follows"), compared with flashes with no lick from 1 s before to 750 ms after onset. Flashes within
1.5 s after a change are excluded. (a) Population PSTHs, mean ± SEM across sessions. (b) Decoding of the two flash classes
(10 units, classes balanced); ticks mark the rise above the pre-flash level. (c) Time of the first lick after lick-follows
flashes.</p>
<p>Licks without a change give a direct test of where the decision to lick appears. Repeated flashes followed by a lick
({S["flash_lick_n"][0]} flashes; first lick a median {flm[0] * 1000:.0f} ms later, session-median CI
{flm[1] * 1000:.0f}–{flm[2] * 1000:.0f}) were compared with {S["flash_lick_n"][1]} flashes with no lick. SC/MRN and
posterior thalamus responded more strongly to the flashes the mouse would lick to. The PSTH difference began at
{flpsth("SC_MRN")} in SC/MRN and {flpsth("post_thal")} in posterior thalamus. Decoding rose above its pre-flash level at
{flci("SC_MRN", "cross_rel")} and {flci("post_thal", "cross_rel")} and reached {flv("SC_MRN", "acc_at_150ms", 2)} and
{flv("post_thal", "acc_at_150ms", 2)} at 150 ms (SC/MRN half-rise {flci("SC_MRN", "half")}). MG showed the same pattern, rising
at {flci("MG", "cross_rel")}. Higher visual areas carried a smaller difference from {flpsth("VIS_higher")}
(accuracy {flv("VIS_higher", "acc_at_150ms", 2)} at 150 ms). LGd, LP and VISp carried little (≤ {max(float(FLR[g]["acc_at_150ms"]) for g in ("LGd", "LP", "VISp")):.2f} at 150 ms).
Pre-flash accuracy was slightly above chance in every region ({min(float(r["pre_acc"]) for r in FLR.values()):.2f}–{max(float(r["pre_acc"]) for r in FLR.values()):.2f}),
so licks were more likely in some brain states than in others.
The lick-related signal in SC/MRN and posterior thalamus therefore does not need an image change. It appears as a stronger
response to whichever flash the mouse acts on, 60–90 ms after that flash and roughly 250–300 ms before the lick.</p>
<p class="cap"><b>Table 4.</b> Lick-follows vs no-lick flashes: onset of the PSTH difference (session-averaged trace, session
bootstrap), decoding rise above the pre-flash level and half-rise (10 units), accuracy at 150 ms.</p>
{table(["Region", "Sessions", "PSTH difference onset", "Decoding rise", "Decoding half-rise", "Accuracy at 150 ms", "Pre-flash accuracy"],
        [[SHORT[g], FLR[g]["n_sessions"], flpsth(g), flci(g, "cross_rel"), flci(g, "half"), flv(g, "acc_at_150ms", 2), flv(g, "pre_acc", 2)] for g in ORDER if g in FLR])}



<h2>4. Activity aligned to the first lick</h2>
{img("fig5_lick_aligned", "Lick-aligned")}
<p class="cap"><b>Figure 5.</b> Population activity aligned to the first lick of hits (solid) and of no-change licks
(dashed; {nle["early"]} spontaneous licks plus {nle["fa"]} catch-trial false alarms), after subtracting the flash-locked
response predicted from each lick's flash history (Methods). Baseline −1000 to −700 ms. Mean ± SEM across sessions.</p>
<p>Because the flash-locked visual response was subtracted, a residual that departs from zero before the lick reflects
activity tied to the upcoming lick rather than to the average visual input. SC/MRN rose before both kinds of lick, from
{ramp("SC_MRN", "hit")} relative to hit licks and {ramp("SC_MRN", "nochange")} relative to no-change licks; in the last 100 ms the
residual was {pre100("SC_MRN", "hit")} and {pre100("SC_MRN", "nochange")}. Posterior thalamus showed the same pattern:
{ramp("post_thal", "hit")} and {ramp("post_thal", "nochange")}, with {pre100("post_thal", "nochange")} before no-change
licks. Visual cortex moved the other way: activity fell below the prediction from {ramp("VISp", "nochange")} (VISp) and
{ramp("VIS_higher", "nochange")} (higher visual areas) relative to no-change licks, with similar timing before hits. LGd also fell
before hit licks ({ramp("LGd", "hit")}; {pre100("LGd", "hit")}). LP and MG showed no consistent pre-lick change.
Before hit licks, visual cortex also carried a positive residual 200–500 ms before the lick; this is the larger change response
on hits than on misses (section 2), re-aligned to the lick, and it is absent before no-change licks.
The SC/MRN and posterior-thalamic rises are present without any image change, so they are not change signals. Their
onsets, however, sit close to the preceding flash: hit licks come a median {bci("beh_rt_median", 1000, 0, " ms")} after the
change and spontaneous licks a median {S["early_phase_pct"][1] * 1000:.0f} ms after the previous flash. Figure 4b and
section 5 show that the rise is a flash-evoked response that is larger when a lick follows, rather than a ramp locked
to the lick.</p>
<p class="cap"><b>Table 2.</b> Pre-lick departures from the flash-locked prediction: onset (ms before the lick; earliest start
of a run beyond baseline ± 3 SD that continues until 20 ms before the lick) on the session-averaged residual, with a
session-bootstrap 95% CI; ↑/↓ = increase/decrease. Mean residual 100–0 ms before the lick with 95% CI across sessions.</p>
{lick_table}

<h2>5. Trial-by-trial link to reaction time</h2>
{img("fig6_rt_link", "RT link")}
<p class="cap"><b>Figure 6.</b> (a) Change-aligned PSTHs for the fastest and slowest third of engaged hits (session-median
RTs {tm[0] * 1000:.0f} and {tm[2] * 1000:.0f} ms). (b) Per-session Spearman correlation of reaction time with the
single-trial early response magnitude (summed spike count 30–130 ms after the change; 40–140 ms for higher visual areas,
50–150 ms for SC/MRN), the median spike time of the pooled population 0–150 ms after the change, and the pre-change baseline
count, each partialled on trial time and pre-change running speed. Large markers: mean of Fisher-z across sessions,
back-transformed, with 95% bootstrap CI.</p>
{img("fig7_stim_vs_lick_locking", "Locking")}
<p class="cap"><b>Figure 7.</b> Engaged hits split into RT tertiles, aligned to the change (left; vertical gray lines mark the
tertile median RTs) and to the first lick (right). Change-aligned SC/MRN and posterior-thalamic traces are smoothed with
σ = 10 ms. Mean ± SEM across sessions.</p>
<p>The early visual response did not predict reaction time. Visual onset latency in the slow tertile minus the fast tertile was
{smf("LGd")} in LGd, {smf("LP")} in LP, {smf("VISp")} in VISp, {smf("VIS_higher")} in higher visual areas and
{smf("SC_MRN")} in SC/MRN. Single-trial correlations were small. Early response magnitude correlated weakly and positively with
RT in higher visual areas, that is, larger responses went with slower licks ({rho("VIS_higher", "mag_partial")}) and not detectably elsewhere (VISp {rho("VISp", "mag_partial")};
LGd {rho("LGd", "mag_partial")}; LP {rho("LP", "mag_partial")}). The latency index (median spike time) correlated positively
with RT in SC/MRN ({rho("SC_MRN", "lat_partial")}) and posterior thalamus
({rho("post_thal", "lat_partial")}): on fast trials more of these regions' spikes fall early, as expected if their
pre-lick rise starts earlier. With 24 tests, none of the partial correlations survives a Bonferroni correction.
Figure 7 asks whether activity before hit licks is locked to the change or to the lick. Aligned to the change, the SC/MRN
and posterior-thalamic traces of the three RT tertiles overlap from the change response onward, and none shows a clear
additional rise before its own median RT. Aligned to the lick, their rise moves earlier as RT grows. In SC/MRN the
lick-aligned half-rise came at {lockci("SC_MRN", "fast")} for the fast tertile and {lockci("SC_MRN", "slow")} for the slow
tertile, against a {(tm[2] - tm[0]) * 1000:.0f} ms difference in median RT; in posterior thalamus the values were
{lockci("post_thal", "fast")} and {lockci("post_thal", "slow")}. The shift has the size expected for a change-locked
signal, but the intervals are wide and overlap, so this comparison alone is not decisive. Together with Figure 4b it
indicates that on hits these regions respond to the change more strongly than on misses and stay elevated until the lick,
without a separate lick-locked ramp. Higher visual areas show the same change-locked pattern.
The early visual response in higher visual areas is identical across tertiles in change time (Figure 6a), so reaction-time
variability arises after the first ~100 ms of visual processing. These are correlations; they do not show that SC/MRN or
posterior thalamus cause the lick.</p>

<h2>6. The cascade from change to lick</h2>
{img("fig8_cascade", "Cascade")}
<p class="cap"><b>Figure 8.</b> Timeline of the measured events, median and 95% bootstrap CI across sessions (decoding: session
bootstrap of the averaged curve). Rows under "No change" are timed from the repeated flash that preceded a spontaneous lick,
not from a change. Open diamonds: reference latencies from Bennett et al. (image-identity decoding half-max for visual
onsets; image-change decoding latency; midbrain lick-decoding half-max; median first lick).</p>
<p>The sequence after an image change is: visual response in LGd and VISp ({ci(lg, "onset_N10")} and
{ci(v1, "onset_N10")}), then higher visual areas and LP ({ci(vh, "onset_N10")} and {ci(lp, "onset_N10")}), a change-specific
signal in all visual regions at 43–55 ms, hit/miss information in LGd and visual cortex from 50–60 ms, and SC/MRN visual
onset at {ci(sc, "onset_N10")}. Hit/miss information in SC/MRN rises from {f(D10("hitmiss", "SC_MRN", "cross_rel_ms"))} ms
and reaches half of its pre-lick maximum at {f(D10("hitmiss", "SC_MRN", "half_ms"))} ms. The first lick follows at
{bci("beh_rt_median", 1000, 0, " ms")} and the reward about 10 ms later. The decision signal therefore becomes visible in
SC/MRN about 250 ms before the lick, and its timing appears to be set by the flash rather than by the lick.</p>
<p><b>Comparison with Bennett et al.</b> Visual onsets here (31–40 ms) are earlier than their image-identity decoding
half-max latencies (LGd 38, VISp 44–46, VISpm/VISam about 53 ms). Onset marks the first deviation from baseline, while
half-max comes later; the per-session PSTH half-max values here (LGd {f(lg["half_ms"])}, VISp {f(v1["half_ms"])},
higher visual {f(vh["half_ms"])}, SC/MRN {f(sc["half_ms"])} ms) are close to theirs. Change-decoding onsets (50–70 ms window
ends) span the same range as their 51–64 ms, but LP does not lead here. Two reasons are likely. Causal 50 ms windows on
10 units and a 10 ms step leave about 10 ms of resolution, and their decoders used whole populations. In the PSTHs,
however, LP's change signal reached half-max first ({ci(lp, "grand_chg_half")} against
{ci(lg, "grand_chg_half")} in LGd), which agrees with their result. The SC/MRN hit/miss half-rise
({f(D10("hitmiss", "SC_MRN", "half_ms"))} ms, {f(D10("hitmiss", "SC_MRN", "half_lo"))}–{f(D10("hitmiss", "SC_MRN", "half_hi"))})
matches their midbrain lick-decoding half-max of 123 ms, although their decoder targeted licks rather than hit vs miss.
The median first lick ({bci("beh_rt_median", 1000, 0, " ms")}) is earlier than their 424 ms. Possible reasons are the session
selection (high thalamic coverage, one unengaged session removed), restriction to non-aborted, non-auto-rewarded trials, and
the lick clock: <code>licks.parquet</code> times lead the frame-based <code>response_time</code> by about 9 ms.</p>
<p class="note"><b>Histology-flagged sessions.</b> Including the three flagged sessions changes the thalamic results by a few
milliseconds at most (without vs with: {SENS}).</p>

<h2>Methods</h2>
<p><b>Sessions.</b> Sixteen VBN sessions selected for at least 15 good units in both LGd and LP and 20 in VISp. Session
1077711823 was excluded from all analyses: the mouse made 13 hits and 278 misses and never reached the engagement criterion.
The remaining {nT} sessions come from {nM} mice (one mouse contributed two sessions). Thalamic results exclude the three
sessions with <code>thalamus_histology_flag</code> (1062755416, 1070961372, 1101263832), leaving 12 sessions from 11 mice;
cortical and SC/MRN results use all {nT}. Units passed the standard QC (quality "good", amplitude cutoff &lt; 0.1, presence
ratio &gt; 0.9, ISI violations &lt; 0.5). SC/MRN units were present in 10 sessions (7–41 units).</p>
<p><b>Trials and timing.</b> Active block only (stimulus block 0; blocks were identical in all 16 sessions). Go and catch
trials, excluding aborted and auto-rewarded trials. Engagement followed the AllenSDK rule: rolling reward rate over ±25 trials
≥ 2 rewards/min. Change times are <code>stimulus_presentations.start_time</code> of the change (or sham-change) flash, which
sat 43.4–44.9 ms after <code>change_time_no_display_delay</code> in every session; LGd responded 23–38 ms after it, confirming
the display-corrected clock. Licks are <code>licks.parquet</code> timestamps, which lead the frame-quantised
<code>trials.response_time</code> by a median of 9 ms. Lick events are bout onsets (no lick in the preceding 1 s).
The preceding flash of a change was never omitted.</p>
<p><b>PSTHs and latencies.</b> Spike counts in 2 ms bins from −250 to +750 ms around each flash, averaged over trials, then over
units, smoothed with a Gaussian (σ = 2 ms); baseline −200 to 0 ms. Onset: first time in 0–150 ms at which the trace stays above
baseline mean + 3 SD for 10 ms. Half-max: first time the baseline-subtracted trace reaches and holds half of its 0–150 ms peak
for 10 ms (peak must exceed 3 SD). Unit-matched onset: median over 20 draws of 10 units. Change signal: change-flash minus
preceding-flash trace on the same engaged go trials, same rules over 0–200 ms. Hit–miss divergence: onset rule on the
session-averaged hit-minus-miss trace (sessions with ≥ 5 engaged misses), 20 ms sustain. Across-session statistics: median of
per-session values with a 5000-sample percentile bootstrap over sessions, or the latency of the session-averaged trace with a
2000-sample session bootstrap.</p>
<p><b>Decoding.</b> Features: square-root spike counts of each unit in causal 50 ms windows [t − 50, t), t from −150 to
750 ms in 10 ms steps. Classifier: ridge-regularised least squares on ±1 labels (λ = 1 on z-scored features; equivalent to
shrinkage LDA for two classes; results were unchanged for λ from 0.01 to 10), 5-fold cross-validation. Each of 10 repetitions
drew 10 (or 20) units at random and, for hit vs miss, subsampled the larger class to balance the classes. Change vs repeat used
the change flash and the preceding flash of the same engaged go trial, with both flashes of a trial in the same fold. Hit vs
miss required ≥ 10 engaged misses. Null: labels permuted (hit vs miss) or swapped within trials (change vs repeat), with the
whole repetition-averaged pipeline rerun 25 times. The group threshold is the 99th percentile of the session-averaged null
(3000 draws, pooled over time). Onset is the first window end t ≥ 0 where the session-averaged accuracy exceeds the threshold
for 3 consecutive steps; CI from 500 session bootstraps that recompute both curve and threshold.</p>
<p><b>Lick-aligned activity.</b> For each lick event, the flash-locked prediction at each time is the population response to the
most recent flash at that delay: the preceding-flash PSTH for repeated and sham-change flashes, and the engaged-miss
change-flash PSTH for change flashes. Bins after an omitted flash were left undefined. Residual = observed − predicted,
averaged over events (10 ms bins), baseline −1000 to −700 ms. No-change licks combine spontaneous licks (bout onsets in the
active block with no change or sham change in the preceding 1.5 s) and catch-trial false alarms, weighted by count.</p>
<p><b>Lick vs no-lick flashes.</b> Non-change, non-omitted flashes in engaged periods, at least 1.5 s after a change.
"Lick follows": a lick-bout onset 150–750 ms after the flash and no lick in the 1 s before it. "No lick": no lick from 1 s before
to 750 ms after the flash (up to 800 per session, drawn at random). PSTHs and decoding as above, classes balanced by
subsampling; onsets referred to the pre-flash accuracy. Code: <code>flash_lick.py</code>.</p>
<p><b>Reaction time.</b> Spearman correlations within session (engaged hits), and partial Spearman correlations on the ranks
of trial time and mean running speed in the 500 ms before the change; Fisher-z mean across sessions, one-sample t-test.
RT tertiles within session. Lick-aligned half-rise: last time before −50 ms at which the session-averaged trace is below half
of the way from its −1000 to −750 ms level to its −50 to 0 ms level.</p>
<p><b>Code.</b> <code>code/extract.py</code> (per-session caches), <code>analyze.py</code> (behaviour, PSTHs, lick-aligned,
RT), <code>decode.py</code>, <code>figures.py</code> (statistics, tables, figures), <code>report.py</code>,
<code>flash_lick.py</code>, <code>check_timing.py</code>, <code>common.py</code>. Tables behind every figure are in <code>results/</code>.</p>

<h2>Limitations</h2>
<ul>
<li>No motor thalamus (VAL/VM) or VPM/VPL units; SC/MRN stands in for the premotor stage and was recorded in only
10 sessions (9 mice).</li>
<li>Catch-trial false alarms were too few ({S["beh_n_fa_total"]}) for per-session estimates. The no-change lick condition is
dominated by trial-aborting spontaneous licks, which are themselves flash-locked.</li>
<li>The flash-locked subtraction assumes that each flash evokes its average response. If licks are triggered preferentially
by flashes that evoke larger responses, part of the residual is visual rather than motor.</li>
<li>The lick sensor registers tongue contact. The motor command precedes it by tens of milliseconds, so pre-lick onsets
relative to the motor command are later than stated.</li>
<li>Hits and misses differ in state (arousal, running, satiety). Restricting to engaged trials reduces but does not remove
this; above-chance pre-change hit/miss decoding is a sign of it.</li>
<li>Decoding onsets depend on window width, unit count and trial count. Causal 50 ms windows labelled by their end make
decoding onsets later than PSTH onsets, and sessions with few misses give wide intervals.</li>
<li>Region labels come from CCF registration; MG and posterior-thalamic responses could partly reflect units near
the LGd/LP borders.</li>
<li>All relations here are correlational.</li>
</ul>
"""

CSS = """
body{font-family:Georgia,'Times New Roman',serif;max-width:980px;margin:2.2em auto;padding:0 1.2em;color:#222;line-height:1.5;background:#fff}
h1{font-size:1.55em;margin-bottom:.2em} h2{font-size:1.2em;margin-top:2em;border-bottom:1px solid #ddd;padding-bottom:.2em}
h3{font-size:1.02em;margin-top:1.4em}
.meta{color:#666;font-size:.9em} .summary{background:#f6f6f4;border-left:3px solid #8a8984;padding:.8em 1.1em}
img{max-width:100%;display:block;margin:1em auto .3em} .cap{font-size:.88em;color:#444;margin:0 0 1.2em}
table{border-collapse:collapse;font-size:.84em;margin:1em 0;font-family:Helvetica,Arial,sans-serif}
th,td{border-bottom:1px solid #e3e3e0;padding:.28em .6em;text-align:left} th{background:#f3f3f1}
td:not(:first-child){font-variant-numeric:tabular-nums}
.note{font-size:.9em;color:#444} code{font-size:.9em;background:#f3f3f1;padding:0 .2em}
"""
import re  # noqa: E402

BODY = re.sub(r"(?<=[\s(;])-(?=\d)", "\u2212", BODY)
html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Lick timing in the VBN change-detection task</title><style>{CSS}</style></head><body>
{BODY}
</body></html>"""
(ROOT / "report.html").write_text(html, encoding="utf-8")
print("wrote", ROOT / "report.html", round(len(html) / 1e6, 2), "MB")
