"""Narrative of atlas.html. Every number below comes from results/probe/ or results/atlas/."""

from __future__ import annotations

from atlas_style import TYPE_COLOR, TYPE_ORDER, label

META = ("Follow-up to <code>report.html</code>. Visual Behavior Neuropixels, the same 75 sessions (one per mouse); "
        "statistics use the 62 sessions without a thalamic histology flag, with sessions as the unit of replication. "
        "Second droplet run, 1–2 December 2026.")


def _key() -> str:
    return " ".join(f'<span class="key" style="background:{TYPE_COLOR[t]}"></span>{label(t)}&nbsp;&nbsp;'
                    for t in TYPE_ORDER)


def summary() -> str:
    return """
<h2>Summary</h2>
<div class="summary"><p>The seven burst types differ in how they start, as the aligned examples and feature maps show. LTS bursts
(T5) and post-silence doublets (T2) follow 0.24–0.35 s of silence (median), while the four tonic types start 12–25 ms after
the previous spike. Around LGd LTS bursts, V1 fires 15% (12–18%) less than at stimulus-phase-matched control
times in the 300 ms before the burst and 14% (11–16%) less in the 300 ms after it. The field potential in higher visual
cortex and thalamus swings 34–37 µV positive about 70 ms before these bursts, and delta power is 0.3–0.5 SD higher in cortex,
thalamus and CA1. Burst-type counts alone predict cortical and hippocampal firing (median R² 0.46–0.49 in 10-s bins), licking
(0.39) and pupil size (0.36). For running speed, cortical synchrony and slow-wave power they predict better than thalamic
firing rate, and untyped counts predict much less. These are associations across 28–62 sessions; the types describe firing
patterns, not a demonstrated T-channel mechanism.</p></div>
"""


def part_a(img) -> str:
    return f"""
<h2>A. What the bursts look like</h2>
<p>Colour identifies burst type throughout this report; regions are always separate panels. {_key()}</p>

<h3>A.1 Examples</h3>
<p>Each row of Figure A1 shows six bursts of one type from units in LGd, LP, MG and posterior thalamus. Tick height is spike
amplitude relative to the unit's median. Figure A2 aligns all 186 examples per type (3 per type and session) on the first
burst spike and sorts them by the silence before it. For T5, more than half of the examples have no spike in the 300 ms
before the burst; the median silence is 0.24 s for T2 and 11–24 ms for the tonic types. In the 30-ms zoom, T5 and T2 spikes
fall mostly within 10–15 ms, while T3 and T4 spread over 20–30 ms.</p>
{img("atlas_gallery", "Figure A1. Six randomly drawn examples per type. Gray ticks: the unit's other spikes; coloured ticks: the burst. "
     "Labels give the region and whether the mouse was running (>5 cm/s).")}
{img("atlas_aligned", "Figure A2. All examples aligned on the first burst spike (one row per burst, top = shortest silence before). "
     "Top: −400 to +150 ms; bottom: the first 30 ms. Examples come from probe.py, 3 per type and session.")}

<h3>A.2 Anatomy of each type</h3>
<p>The maps in Figure A3 show the two features that best separate the types: silence before the burst, and the number of
spikes in the preceding second. T5 bursts start after a median 353 ms of silence and T2 after 237 ms. T3 starts after
20 ms, with a median of 25 spikes in the preceding second. The tonic types start after 12–25 ms with 14–43 spikes. In bursts
of ≥4 spikes (Figure A4), the median intraburst interval of T5 goes from 3.1 to 2.8 to 3.3 ms. T3 lengthens from 2.9 to
3.9 ms (+35%). The high-rate tonic run T4 shortens from 4.4 to 3.3 ms, as does T6. Spike amplitude falls along the burst in
every multi-spike type (Figure A5): by spike 3, T3 is at 0.93 of its first-spike amplitude, T6 at 0.93, T4 at 0.95 and T5 at
0.98 (186 examples per type; fewer at later positions).</p>
{img("atlas_type_maps", "Figure A3. Weighted density of events of each type (thinned tonic doublets reweighted). Top: silence before "
     "the burst vs spikes in the prior second; bottom: silence before vs first intraburst interval. Dashed: 100 ms. "
     "Medians in results/atlas/type_maps.csv.")}
{img("atlas_isi_ladder", "Figure A4. Median and interquartile range of the first, second and last intraburst interval in bursts with "
     "≥4 spikes (T5 n = 8,042, T3 n = 73,860, T4 n = 36,570, T6 n = 3,796 in a 3% sample of the per-burst table).")}
{img("atlas_amp_ladder", "Figure A5. Spike amplitude relative to the first burst spike, by position (median over the example bursts "
     "with ≥3 spikes; positions with ≥25 examples).")}

<h3>A.3 One continuum</h3>
<p>A t-SNE embedding of the seven clustering features places the types in contiguous regions of one continuous cloud
(Figure A6), as the first report found with silhouette ≤ 0.22. Coloured by context, the T5 region contains more bursts
that occurred at rest: 22% of T5 bursts against 16–20% for the other types. Pupils there were smaller (mean −0.16 SD against
−0.05 to +0.04 SD).</p>
{img("atlas_embedding", "Figure A6. t-SNE of 17,500 events (2,500 per type). Middle and right: share of rest and mean pupil "
     "among each point's 100 nearest neighbours.")}

<h3>A.4 Behaviour around bursts, and one session</h3>
<p>Figure A7 shows behaviour around bursts relative to each session's mean. At the moment of an LGd LTS burst, running
speed is 13.3 cm/s (9.8–16.6) below the session mean, against 2.5 cm/s below 3–5 s earlier. The lick rate is 1.3 Hz
(0.9–1.7) above the mean, and the pupil is 0.40 SD (0.30–0.49) smaller, reaching −0.51 SD 1 s after the burst. LGd T5
bursts therefore mark moments when the mouse slows down and starts licking. T2 shows the same pattern at smaller size
(−5.5 cm/s, +0.5 Hz, −0.17 SD), and LP T5 at smaller size again (−3.0 cm/s, −0.26 SD). Sparse tonic doublets (T0) come with
slightly faster running (+1.8 cm/s) and larger pupils (+0.06 SD). Saccade rate peaks sharply within 0.1 s of bursts of
every type in LGd and LP. The 0.75-s ripple in the pupil traces is the pupil following the flash cycle. Figure A8 shows
20 minutes of one session.</p>
{img("atlas_behaviour", "Figure A7. Running speed, pupil, lick rate and saccade rate around bursts (burst-triggered mean minus the "
     "session mean over valid time; mean and 95% CI over sessions: LGd 28, LP 43, MG 55).")}
{img("atlas_glance", "Figure A8. One session, the 20-minute window with the most time in rest bouts ≥20 s that still contains ≥5 min "
     "of running. Burst rates are per thalamic unit; V1 and hippocampal rates per unit; band power z-scored within the session.")}
"""


def part_b(img) -> str:
    return f"""
<h2>B. What bursts reveal about activity elsewhere</h2>
<p>Each burst is compared with a control time at the same phase of the stimulus cycle, 2–6 presentations away in the same
block. This removes stimulus-locked activity, which otherwise dominates any burst-triggered average in a task with a flash
every 750 ms. Effects are firing relative to the control (Figure B1), or changes in three windows tested across sessions
(Figure B3).</p>

<h3>B.1 Firing in other regions</h3>
<p>Before an LGd LTS burst, V1 fires 14.9% (12.0–18.1%) less than at control times in the −300 to −50 ms window. The
burst-triggered rate falls to 0.69× at −40 ms, rises to 1.19× at 13.5 ms (Figure B2), and is 13.7% (10.8–16.3%) below
control from 50 to 300 ms after. Higher visual cortex shows the same pattern (−11.9%, +3.1%, −5.8%). Hippocampal firing
is 2–4% lower in all three windows (q ≤ 1×10⁻⁴). LP LTS bursts show the same sequence at about one third of the size
(V1 −5.6% before, −3.7% after). Tonic types show the opposite: high-rate tonic doublets (T1) in LGd come with 2.5–4.6% more
V1 firing in every window, and V1 activity peaks before the burst rather than after it. Within each nucleus, the other units
fire more during bursts: +7.8% for LP T5, +8.5% for MG T5, +11.3% for posterior thalamus T5, and +3.0% (not significant) for
LGd T5. LGd units are 13.3% quieter before LGd T5 bursts and 8.1% quieter after. SC/MRN fires 3–5% more in the 50 ms after T5 bursts in
LP, MG and posterior thalamus (q ≤ 0.003). Figure B4 shows one LTS burst that coincided with 24 other thalamic bursts:
three synchronous LGd/LP volleys about 200 ms apart, each following a pause in cortex and hippocampus.</p>
{img("probe_peth", "Figure B1. Firing in five regions around bursts in four thalamic source regions, as a ratio to the mean rate at "
     "control times (10-ms bins; sessions with ≥5 QC units in source and target: LGd 28, LP 43, MG 55, posterior thalamus 59).")}
{img("probe_fine", "Figure B2. The same at 1-ms resolution, −50 to +100 ms, for LGd and LP sources (5-ms smoothing for display).")}
{img("probe_window_map", "Figure B3. Change in firing vs control (%) in three windows for every source × type × target, all blocks. "
     "Dots: Benjamini–Hochberg q < 0.05 over 5,250 tests (Wilcoxon signed-rank over sessions). For a target that is the source "
     "region, the bursting unit's own spikes are removed around both burst and control times.")}
{img("probe_snapshot", "Figure B4. All QC units in one session around a highly synchronous LTS burst (session 1070961372, active "
     "block, at rest). Units are grouped by region and sorted by depth; blue dots: the bursting unit.")}

<h3>B.2 Field potentials and ripples</h3>
<p>Each of the 62 unflagged sessions has one LFP probe through higher visual cortex, CA1 and the thalamus. The cortical
channel lies in a higher visual area (VISrl 28, VISal 23, VISpm 5, VISl 5, VISrll 1); the thalamic channel is in LGd or LP
in 40 sessions. Around LGd LTS bursts (28 sessions), the LFP in higher visual cortex rises to +33.6 µV at −78 ms and in the
thalamus to +36.6 µV at −62 ms (Figure B5). It returns to baseline by burst onset and turns
negative afterwards. T2 shows half that amplitude; the
tonic types show none. In the 300 ms before the burst, delta (1–4 Hz) power is higher in cortex (+0.46 SD, 0.33–0.60), in
the thalamus (+0.48 SD) and in CA1 (+0.32 SD), and thalamic theta (6–10 Hz) power is lower (−0.38 SD, −0.26 to −0.49). The
delta increase persists 50–300 ms after the burst (+0.20 to +0.31 SD).</p>
<p>CA1 ripple-band events were first detected over the whole session, but 63% fell during running. Awake sharp-wave ripples
occur mostly at rest, so the analysis was repeated with 9,671 events detected at rest (<2 cm/s for ±1 s; median 3.5 per
minute of rest). Relative to their rate at rest, LP LTS bursts are 1.9× (1.05–2.98, 20 sessions) as frequent 0.1–0.4 s after
a ripple. LGd T5 (1.16×, 0.54–1.95, 14 sessions) and the other regions show no clear change, and high-rate tonic doublets
are 0.72–0.92× as frequent around ripples (Figure B6). Single-channel ripple detection without a sharp-wave check makes
this result tentative.</p>
{img("probe_lfp", "Figure B5. Top: LFP around LGd bursts minus the stimulus-phase-matched control (µV). Bottom: change in band power "
     "(Hilbert envelope, z-scored per session) before and after LGd bursts, vs control.")}
{img("probe_ripples", "Figure B6. Burst rate around CA1 ripples at rest, relative to each type's rate at rest (sessions with ≥20 rest "
     "ripples and ≥20 events of the type at rest).")}

<h3>B.3 Reading brain state from burst counts</h3>
<p>In each session, ridge regression predicted each signal second by second from four sets of predictors, with 10
contiguous cross-validation folds: burst counts by type and region (B, up to 35 features), untyped burst counts per region
(U), thalamic firing rate per region (R), and R together with B (Figure B7). With 10-s bins, B alone reaches a median R² of
0.49 for higher visual cortex firing, 0.47 for hippocampus, 0.46 for V1, 0.39 for licking, 0.36 for pupil, 0.30 for SC/MRN
and 0.27 for cortical synchrony. B predicts better than R for running speed (1-s bins: 0.25 vs 0.18), cortical synchrony
(0.27 vs 0.17), cortical delta power (0.15 vs 0.03), thalamic delta power (0.10 vs −0.01), pupil (0.36 vs 0.27), SC/MRN
(0.30 vs 0.17) and licking (0.39 vs 0.30), all at 10 s unless stated. R predicts cortical and hippocampal firing rates
better than B in 1-s bins (0.31–0.39 vs 0.17–0.21). Untyped counts (U) predict far less than typed counts, for example
running speed 0.14 vs 0.25 at 1 s and cortical delta power 0.04 vs 0.15 at 10 s. Adding B to R raises R² by 0.10–0.14 for
pupil, SC/MRN, other midbrain, cortical synchrony and delta power at 10 s. Shuffled targets give R² ≤ 0. Ripple counts and
saccades are not predictable (R² ≤ 0.03).</p>
<p>Figure B8 shows which burst types carry this information. LGd T5 and T2 rates correlate negatively with running
(ρ = −0.15, −0.12), pupil (−0.15, −0.12), V1 firing (−0.19, −0.16) and hippocampal firing (−0.16, −0.15), and positively with
cortical synchrony (+0.24, +0.21), cortical delta power (+0.17, +0.15) and licking (+0.19, +0.14). Sparse tonic doublets (T0)
in LGd, LP and MG correlate the other way: with pupil (+0.14 to +0.21), V1 firing (+0.22 to +0.26) and hippocampal firing
(+0.19 to +0.25). Figure B9 shows held-out predictions in the example session from seven pooled burst-type counts:
running R² 0.45, pupil 0.27, cortical synchrony 0.13, CA1 theta 0.02.</p>
{img("probe_decoding", "Figure B7. Cross-validated R² per target and predictor set (median over sessions, bootstrap 95% CI). B: burst "
     "counts by type and region; U: untyped counts per region; R: thalamic firing rate per region; RB: R and B; shuffled: B with the "
     "target circularly shifted by half the session.")}
{img("probe_corr_map", "Figure B8. Spearman correlation between each region × type burst rate and each signal (1-s bins, mean over "
     "sessions).")}
{img("probe_decode_trace", "Figure B9. Observed signals and held-out predictions from the seven burst-type counts pooled over the "
     "thalamus (current second and preceding 10 s; ridge, 10 contiguous folds; 15-s moving average for display).")}

<h3>B.4 Bursts as a probe</h3>
<ul>
<li><b>Arousal and locomotion.</b> The balance of post-silence types (T5, T2) against sparse tonic doublets (T0) in LGd tracks
running and pupil size second by second. Burst types predict running speed better than thalamic firing rate does.</li>
<li><b>Cortical slow-wave state.</b> LGd LTS bursts follow about 300 ms of reduced V1 firing and come with a positive LFP
deflection and raised delta power in cortex, thalamus and CA1. Burst counts predict cortical delta power where firing rate
does not (R² 0.15 vs 0.03).</li>
<li><b>Thalamocortical volleys.</b> After the pre-burst pause, V1 and higher visual cortex fire 1.13–1.19× the control
rate 6–14 ms after LGd and LP LTS bursts, consistent with the burst reaching cortex. The earlier finding of stronger coupling
after bursts than after tonic spikes is compatible with this; VBN has no monosynaptic pairs to test it directly.</li>
<li><b>Behavioural transitions.</b> LGd LTS bursts mark the mouse slowing down and starting to lick.</li>
<li><b>Hippocampus.</b> CA1 firing is 2–4% lower around LGd LTS bursts, and CA1 delta power is higher. A link to ripples is
seen only for LP LTS bursts after rest ripples, and it is tentative.</li>
<li><b>Limits.</b> Burst counts carry no information about saccade or ripple counts, and less than firing rate about
second-by-second cortical firing.</li>
</ul>
"""


def methods() -> str:
    return """
<h2>Methods</h2>
<ul>
<li><b>Data.</b> The 75 sessions of the first run were re-downloaded and extracted with spikes from every region (QC as before:
quality good, amplitude cutoff < 0.1, presence ratio > 0.9, ISI violations < 0.5). Candidate bursts were re-detected with the
first run's region thresholds.</li>
<li><b>Types.</b> The first run's fitted classifier was lost with its droplet. A new one was trained on 440,430 events drawn
from the per-burst table, stratified by session × region and weighted by its thinning weight, using the same seven features
and z-scoring. A gradient-boosted tree replaced the 15-NN because the 15-NN was too slow for 52 M events on this droplet.
On a held-out 20% of the sample it agrees with the original labels for 94.5% of events (T0 96%, T1 96%, T2 94%, T3 95%,
T4 91%, T5 88%, T6 74%); the 15-NN reached 94.3%.</li>
<li><b>Burst-triggered firing.</b> For each session, source region (≥5 QC units), type and context, up to 3,000 events were
sampled. Each event has one control time: the same offset after a stimulus onset 2–6 presentations earlier or later in
the same block, or a 3–30 s shift in the spontaneous block. Target firing is the summed QC population rate per unit in 10-ms
(±1 s) and 1-ms (−50 to +100 ms) bins. Effects are burst/control ratios in −300…−50, 0…50 and 50…300 ms windows. They were
tested with Wilcoxon signed-rank across sessions, with Benjamini–Hochberg correction over all 5,250 window tests. A
first-pass bug removed the bursting unit's own spikes around bursts but not around control times; the corrected values
(<code>probe_fix.py</code>) are reported.</li>
<li><b>Behaviour.</b> Running speed (250-ms smoothing), pupil diameter (z-scored, blinks removed), lick rate and saccade rate
(pupil-minus-corneal-reflection velocity > median + 6 MAD), averaged around bursts and compared with the session mean.</li>
<li><b>LFP.</b> One probe per session, the one with the most thalamic units that also crosses visual cortex and CA1. Three
channels: mid-depth visual cortex, the CA1 channel with the most 150–250 Hz power, and mid-depth LGd/LP. Each was resampled
to 1250 Hz. Band envelopes (third-order Butterworth, zero-phase, Hilbert) were z-scored within the session. Ripples:
envelope z > 3 for ≥15 ms with peak z > 5, z-scored on rest samples, kept if running stayed < 2 cm/s for ±1 s.</li>
<li><b>Decoding.</b> 1-s and 10-s bins at valid times. Predictors were square-root normalised counts per unit, and the model
was ridge regression with α chosen by inner cross-validation. R² was computed on out-of-fold predictions from 10
contiguous folds. Null: the same model with the target circularly shifted by half the session. Cortical synchrony is the
variance-to-mean ratio of the V1 plus higher-visual population count in 20-ms bins within each bin.</li>
<li><b>Statistics.</b> Sessions are the replication unit; intervals are 95% bootstrap CIs over sessions (1,000 resamples).</li>
</ul>
"""


def limitations() -> str:
    return """
<h2>Limitations</h2>
<ul>
<li><b>Associations only.</b> Running, pupil, licking and task block covary, and the control times (1.5–4.5 s away) can differ
in state from the burst times. The quieter cortex before and after LTS bursts may therefore partly reflect state transitions
rather than the burst. The burst types describe firing patterns; extracellular data cannot establish T-channel mechanisms.</li>
<li><b>Relabelled types</b> agree with the original labels for 94.5% of events but only 74% for T6.</li>
<li><b>Few sessions for some analyses.</b> LGd analyses use the 28 sessions with ≥5 LGd units. The spontaneous gray-screen
block is short: only 9 sessions have enough LGd T5 bursts there, and the effects keep their direction there but are not
significant.</li>
<li><b>LFP.</b> One channel per region and no current-source density. The cortical channel is in higher visual areas, not
V1. The similar positive deflection in cortex and thalamus may partly be volume-conducted.</li>
<li><b>Ripples</b> were detected on one CA1 channel without a sharp-wave check; only 32 sessions have ≥20 rest ripples.</li>
<li><b>Decoding.</b> The burst model has more features than the rate model (up to 35 vs 5). Cross-validation guards against
overfitting, and the untyped model (5 features) gives a size-matched comparison.</li>
<li><b>Examples and embedding.</b> The amplitude ladder rests on 186 examples per type, fewer at later positions; t-SNE
distorts global distances.</li>
</ul>
"""


def runtimes_html(table: str, meta: dict) -> str:
    state = (f"deleted at {meta['deleted'][11:16]} UTC on 2 December after {meta['hours']:.2f} h, costing about "
             f"${meta['cost']:.2f}" if meta.get("deleted") else f"running for {meta['hours']:.2f} h so far")
    return f"""
<h2>Run times</h2>
<p>The follow-up droplet (Cactus team, s-8vcpu-16gb in sfo3, $0.14286/h) was created at 22:58 UTC on 1 December and {state}.
About 5 h of that was idle (23:55–04:33 UTC) while the orchestrating session was paused. With the first droplet
($0.72), the experiment has used about $1.99 of its $5 budget. Wall-clock time per stage:</p>
{table}
<p>The events and relabelling stages ran alongside the LFP downloads. The corrections stage re-ran the own-region firing
and behaviour analyses. The pull time includes the corrections job that ran between the two downloads.</p>
"""


def files() -> str:
    return """
<h2>Files</h2>
<ul>
<li><code>code/</code>: <code>relabel.py</code>, <code>lfp.py</code>, <code>probe.py</code>, <code>probe_fix.py</code>,
<code>ripples_rest.py</code>, <code>summarize_probe.py</code> (droplet); <code>make_label_sample.py</code>,
<code>fig_atlas_table.py</code>, <code>fig_atlas_probe.py</code>, <code>atlas_style.py</code>, <code>atlas_text.py</code>,
<code>atlas_report.py</code> (laptop); <code>droplet/pipeline_probe.sh</code>, <code>run_probe_all.sh</code>,
<code>lfp_stage.sh</code> (orchestration).</li>
<li><code>results/probe/</code>: curves, window tests, decoding, correlations, ripples, examples, LFP channel metadata.
<code>results/atlas/</code>: the table behind every figure in this report.</li>
<li><code>timings_probe.jsonl</code>: the follow-up droplet's per-stage timing records.</li>
<li><code>droplet_work/</code> (not in git): per-session snapshots, 1-s series and logs.</li>
<li><code>droplet/droplet2_log.json</code>: creation and deletion times and cost of the follow-up droplet.</li>
</ul>
"""
