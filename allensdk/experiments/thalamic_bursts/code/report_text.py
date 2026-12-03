"""Narrative of report.html. Numbers are read from results/ where practical."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"


def J(name):
    return json.loads((R / name).read_text())


def C(name, **kw):
    return pd.read_csv(R / name, **kw)


def methods(chosen):
    return f"""
<h2>Methods</h2>
<p><b>Data.</b> 75 Visual Behavior Neuropixels sessions, one per mouse (the session with the most QC thalamic
units), extracted from the NWB files to a compact cache. Units: <code>quality == good</code>, amplitude cutoff
&lt; 0.1, presence ratio &gt; 0.9, ISI violations &lt; 0.5. Thalamic groups: LGd; LP; MG (MGv, MGd, MGm);
post_thal (SGN, PIL, POL, PoT, PP); other_thal (TH, Eth, LGv, IntG, …). Motor thalamus (VAL, VM) and VPM/VPL
were not recorded. 13 sessions carry the thalamus histology flag; thalamic statistics exclude them unless stated.
Analysis window: first to last stimulus presentation; invalid times and gaps between blocks are excluded from
all rates. Sorter duplicates (ISI &lt; 0.2 ms) were removed.</p>
<p><b>Detection.</b> For each region the intraburst ISI threshold is the half-height crossing of the density (per ms)
of first ISIs after ≥100 ms of silence, above the median density at 15–40 ms, clipped to 3–8 ms; regions without a
peak ≥1.5× that floor fall back to 4 ms. Candidate events are maximal runs of ≥2 spikes whose ISIs are all at or
below the threshold. No pre-silence is required; it is a feature. <code>lts_classic</code> marks events with ≥100 ms
pre-silence and a first ISI ≤4 ms (Lu, Guido and Sherman 1992). Synchrony: onsets of events of other QC thalamic
units within ±10 ms. Amplitudes are relative to each unit's median spike amplitude outside events; the unit's
detection floor is taken as the 1st percentile of all its spike amplitudes.</p>
<p><b>Clustering.</b> Fit sample: QC units, valid times, events not censored by the window edges, up to 600 events
per session × region (148,213 events, 62 unflagged sessions, 62 mice). Features (z-scored): log spike count
(dequantised with uniform jitter of ±0.5 spikes so density methods do not collapse on integers), log first ISI,
log(last/first ISI), log pre- and post-silence, log interval since the unit's previous event, log(1 + spikes in
the previous second). Amplitude ratio and synchrony are descriptors, not clustering features (Section 2).
Methods: k-means (k = 2–10; k with the highest stability, ties within 0.01 to the smaller k); full-covariance
Gaussian mixture (1–12 components; BIC elbow: the first k after which every further step gains &lt;2% of the total
BIC improvement); Leiden (RB-configuration) on a 15-nearest-neighbour graph (resolution 0.02–1.0, chosen by
stability among solutions with ≥2 communities of ≥1%); HDBSCAN on a 30,000-event subsample (grid of
min_cluster_size × min_samples, lowest noise fraction among solutions with ≥2 clusters; other events labelled by
kNN); an autoencoder (two-layer MLP encoder and decoder, 3-d latent, masked MSE on the 8 log ISIs, 9 log
amplitudes, pre/post silence and spike count, 25 epochs) followed by a latent-space GMM with the same BIC rule.
Stability: each method refitted on 8 (k-means, GMM) or 5 random subsets of 80% of the mice, labels carried to the
full sample (k-means and GMM predict, others by 15-NN), ARI with the full-sample solution; per-cluster Jaccard
stability as in Hennig (2007). Cross-mouse kNN: mice split into random halves {chosen.get('halves', 5)} times; each half
clustered separately; a 15-NN classifier trained on half A predicts half B; ARI with B's own clustering.
Consensus: evidence accumulation (co-association averaged over each method's full and subset partitions, methods
weighted equally; methods with fewer than two clusters of ≥1% do not vote) on 12,000 events, average linkage,
cut at co-association 0.5 (majority vote; Fred and Jain 2002), clusters &lt;1% merged into the type they co-associate
with most. The longest-lived cut (2 types) is reported as the top level of the hierarchy. The final
15-NN classifier on those 12,000 events labels every valid QC event (52.1 M events, 75 sessions).</p>
<p><b>Behaviour.</b> Rates are events per unit-second from 1-s bins (behaviour sampled at the bin centre): running
= speed &gt; 5 cm/s; pupil tertiles within session and running state; stimulus blocks; engagement in the active
block (≥2 rewards in the previous 2 min = engaged); trial outcome of the bin. Stimulus-trigger rates use a 10-ms
grid: 15–120 ms after image onset, after image offset, after a change image, 15–750 ms after an omitted flash,
versus the remaining time of the same block. Peri-event rates: 50-ms bins ±1 s around saccades (pupil–corneal
reflection velocity &gt; median + 6 MAD, 100-ms refractory) and lick-bout onsets (first lick after ≥1 s without
licks), as a ratio to −1 to −0.5 s. Sessions are the unit of replication: per-session rates, means with 2,000-sample
bootstrap 95% CIs over sessions, Wilcoxon signed-rank tests on per-session log rate ratios (sessions with ≥60 s in
both states), Benjamini–Hochberg FDR within each family of tests.</p>
"""


def limitations():
    return """
<h2>Limitations</h2>
<ul>
<li>Spike sorting limits burst detection: late burst spikes are smaller and nearer the detection floor, so some are
lost and bursts look shorter; units failing QC are burstier, and the ISI-violation criterion, which counts short
ISIs, is the QC metric most tied to burstiness. Burst rates here are therefore conservative, and the burstiest
units are under-represented.</li>
<li>The thresholds differ by region (3.7–6.3 ms), so raw event counts are not strictly comparable across regions;
the <code>lts_classic</code> label uses the same 4 ms / 100 ms criterion everywhere.</li>
<li>The burst population is mostly a continuum (silhouette ≤ 0.22; HDBSCAN finds one dense mode). The consensus
types are reproducible partitions of that continuum, not discrete cell-intrinsic classes, and the number of types
depends on the consensus rule (2 at the longest-lived cut, 7 by majority vote).</li>
<li>The fit sample gives each session × region the same weight, so type shares in it differ from shares among all
52 M events (there, T1 34%, T0 33%, T3 11%, T2 10%, T4 8%, T5 2.4%, T6 1.9%). All events were typed by a kNN classifier
that matches the consensus on 92% of held-out events.</li>
<li>Extracellular data cannot show the mechanism. "LTS-like" means the spike pattern expected from T-type calcium
bursts (long silence, short decelerating ISIs); intracellular data would be needed to confirm it.
VBN has no monosynaptic pairs, so nothing here concerns monosynaptic transmission.</li>
<li>All behaviour results are associations. Running, pupil, engagement and stimulus blocks covary, and blocks
are always in the same order within a session.</li>
<li>Behaviour is sampled at the 1-s bin centre; brief state changes within a bin are not resolved.</li>
</ul>
"""


def detection(img, table):
    thr = C("thresholds_check.csv").set_index("group")
    cnt = C("counts_per_region.csv").set_index("group")
    qc = C("qc_vs_fail_stats.csv")
    crit = C("qc_criterion_correlation.csv").set_index("metric")
    amp = C("amp_by_position.csv")
    a5 = amp[(amp.nclass == 5) & amp.lts]
    qa = qc[(qc.group == "all")].set_index("measure")
    fails = J("qc_fail_fractions.json")

    def q(g, m):
        r = qc[(qc.group == g) & (qc.measure == m)].iloc[0]
        return f"{r.ratio_fail_over_qc:.2f} ({r.lo:.2f}–{r.hi:.2f})"

    t = thr.reset_index()[["group", "threshold_ms", "method", "boot_lo", "boot_hi", "n_sessions",
                           "n_sessions_own_peak", "per_session_median_ms", "threshold_ms_no_flagged"]]
    t.loc[t.method != "half_height", ["boot_lo", "boot_hi"]] = np.nan  # no pooled peak: CI undefined
    t.columns = ["region", "threshold (ms)", "rule", "95% CI lo", "95% CI hi", "sessions", "sessions with own peak",
                 "per-session median (ms)", "without flagged (ms)"]
    c = cnt.reset_index()
    ct = pd.DataFrame({
        "region": c.group, "sessions": c.n_sessions, "QC units": c.n_units,
        "rate (spk/s)": [f"{r.rate_hz:.1f} ({r.rate_hz_lo:.1f}–{r.rate_hz_hi:.1f})" for r in c.itertuples()],
        "events /unit/s": [f"{r.event_rate_hz:.2f} ({r.event_rate_hz_lo:.2f}–{r.event_rate_hz_hi:.2f})" for r in c.itertuples()],
        "LTS events /unit/s": [f"{r.lts_rate_hz:.3f} ({r.lts_rate_hz_lo:.3f}–{r.lts_rate_hz_hi:.3f})" for r in c.itertuples()],
        "LTS spike fraction (%)": [f"{100 * r.lts_spike_fraction:.1f} ({100 * r.lts_spike_fraction_lo:.1f}–{100 * r.lts_spike_fraction_hi:.1f})" for r in c.itertuples()],
    })
    lo2 = a5[a5.pos.isin([2, 3])].amp.min()
    hi2 = a5[a5.pos.isin([2, 3])].amp.max()
    return f"""
<h2>1. Burst detection</h2>
<h3>1.1 Intraburst thresholds</h3>
<p>The first ISI after ≥100 ms of silence has a sharp mode at 2.5–3.5 ms in every region (Fig. 2). The half-height rule
puts the intraburst threshold at {thr.loc['LGd', 'threshold_ms']:.1f} ms in LGd and {thr.loc['LP', 'threshold_ms']:.1f} ms in LP, with tight bootstrap
intervals over sessions, and at {thr.loc['post_thal', 'threshold_ms']:.1f} and {thr.loc['other_thal', 'threshold_ms']:.1f} ms in posterior and other thalamus, where the
peak is broader and the intervals wider. In MG the peak rises only 1.4× above the tonic floor, below the 1.5× criterion,
so MG uses the default 4 ms; MG sessions that have their own peak give a median of
{thr.loc['MG', 'per_session_median_ms']:.1f} ms. Dropping the 13 histology-flagged sessions changes the thresholds by at most
{np.nanmax(np.abs(thr.threshold_ms_no_flagged - thr.threshold_ms)):.1f} ms (post_thal). The return maps (Fig. 1) show the expected
LTS structure: a band of 2–5 ms ISIs after long silences, continuing along a short-ISI diagonal.</p>
{img("fig01_return_maps", "Figure 1. ISI return maps of QC units, pooled over 75 sessions, normalised within each preceding-ISI column. Solid line: region threshold; dotted: 100 ms.")}
{img("fig02_isi_density", "Figure 2. Density of the first ISI after ≥100 ms of silence. Dotted: tonic floor (median at 15–40 ms); dashed: half-height level; vertical: threshold. CI: 200 bootstrap resamples of sessions.")}
{table(t, "{:.2f}")}
<h3>1.2 Counts and quality control</h3>
<p>Across 62 unflagged sessions, 10,480 QC thalamic units produced 0.32–0.65 candidate events per unit-second and
0.04–0.08 classic LTS events per unit-second (Fig. 3); 1.4–2.1% of spikes fall in LTS events. Most candidate events
are doublets (74% of valid QC events). Units that fail QC fire about half as fast as passing units in the same session
and region (ratio {qa.loc['rate_hz', 'ratio_fail_over_qc']:.2f}, 95% CI {qa.loc['rate_hz', 'lo']:.2f}–{qa.loc['rate_hz', 'hi']:.2f}, n = {int(qa.loc['rate_hz', 'n_pairs'])} session × region pairs),
but place {qa.loc['lts_spike_fraction', 'ratio_fail_over_qc']:.1f}× ({qa.loc['lts_spike_fraction', 'lo']:.1f}–{qa.loc['lts_spike_fraction', 'hi']:.1f}) as large a fraction of their spikes
in LTS bursts (q &lt; 10<sup>−20</sup>; Fig. 4). The effect is largest in posterior thalamus ({q('post_thal', 'lts_spike_fraction')}) and
absent in LGd ({q('LGd', 'lts_spike_fraction')}). Among sorter-good units, the LTS spike fraction correlates with the ISI-violation
metric (Spearman ρ = {crit.loc['isi_violations', 'mean_rho']:.2f}, {crit.loc['isi_violations', 'lo']:.2f}–{crit.loc['isi_violations', 'hi']:.2f}) far more than with amplitude cutoff
(ρ = {crit.loc['amplitude_cutoff', 'mean_rho']:.2f}) or presence ratio (ρ = {crit.loc['presence_ratio', 'mean_rho']:.2f}). QC therefore removes some of the burstiest
units, through the ISI-violation criterion in particular. A high violation rate can also mean contamination by a second
neuron, so the excess burstiness of failing units is an upper bound on what QC removes.
Of sorter-good units, {100 * fails['amplitude_cutoff']:.0f}% fail the amplitude cutoff and {100 * fails['isi_violations']:.0f}% the ISI-violation criterion.</p>
{img("fig03_counts", "Figure 3. Firing and event rates per QC unit; dots are sessions, black is the mean over sessions with bootstrap 95% CI.")}
{table(ct)}
{img("fig04_qc_vs_fail", "Figure 4. Left and middle: failing / passing unit medians in the same session and region (geometric mean over sessions, 95% CI). Right: rank correlation of the LTS spike fraction with each QC metric among sorter-good units.")}
<h3>1.3 Amplitude across burst spikes</h3>
<p>In 5-spike LTS bursts the first spike has the unit's usual amplitude, and spikes 2–3 are {100 * (1 - hi2):.0f}–{100 * (1 - lo2):.0f}% smaller
(Fig. 5; n = 27–53 sessions per region). Tonic doublets without pre-silence show a similar drop at the second spike, so part of
the decrement reflects the short ISI itself. The share of spikes within 10% of the unit's amplitude floor rises from 4–7% at
the first spike to 8–14% at spikes 2–4. Late burst spikes therefore sit closer to the detection threshold, and some are
probably lost; burst lengths are likely underestimated, most in LGd and LP.</p>
{img("fig05_amplitude_decrement", "Figure 5. Amplitude (relative to the unit's median outside events) and share of spikes near the unit's floor (1st percentile of all its amplitudes), by position in 5-spike LTS bursts. Mean over sessions, 95% CI.")}
"""


TYPE_DESC = {
    0: "two spikes out of ongoing moderate firing; isolated from other events",
    1: "two spikes in high-rate tonic firing, recurring every ~50 ms",
    2: "two spikes after a long silence, followed by another long silence",
    3: "3–4 spikes with the shortest first ISI and clear deceleration, after only a short silence; recur every ~0.3 s",
    4: "three spikes near the ISI threshold, slightly accelerating, in high-rate firing",
    5: "the classic LTS pattern: ≥3 spikes after ~0.4 s of silence and a low prior rate",
    6: "three spikes out of moderate firing, isolated from other events",
}


def type_table_html(table, names):
    t = C("type_profiles.csv")

    def f(r, m, d=1, scale=1.0):
        return f"{r[m] * scale:.{d}f} ({r[m + '_lo'] * scale:.{d}f}–{r[m + '_hi'] * scale:.{d}f})"
    rows = []
    for _, r in t.iterrows():
        k = int(r.type)
        rows.append({
            "type": f"T{k} {names[k]}", "share (%)": f(r, "share", 1, 100), "spikes": f(r, "n_spikes", 1),
            "first ISI (ms)": f(r, "isi_1", 2), "last/first ISI": f"{10 ** r.isi_prog:.2f}" if r.frac_n3 > 0.5 else "–",
            "pre-silence (ms)": f(r, "pre_silence_ms", 0), "post-silence (ms)": f(r, "post_silence_ms", 0),
            "since previous event (ms)": f(r, "prev_event_ms", 0), "prior rate (spk/s)": f(r, "rate_before_hz", 1),
            "amplitude last/first": f"{10 ** r.amp_dec:.3f}", "relative synchrony": f"{r.sync_rel:+.2f}",
            "LTS criterion (%)": f(r, "lts_classic", 0, 100), "share of all LTS events (%)": f"{100 * r.share_of_lts_events:.0f}",
        })
    return table(pd.DataFrame(rows))


def categorisation(img, table):
    names = {int(k): v for k, v in J("type_names.json").items()}
    ch = J("chosen_params.json")
    cs = J("consensus_summary.json")
    cv = J("consensus_knn_cv.json")
    ms = C("model_selection.csv")
    cm = C("cross_mouse_knn.csv").groupby("method").ari.agg(["mean", "min", "max"])
    ag = C("cross_method_agreement.csv")
    jac = C("cluster_jaccard_stability.csv")
    fs = C("feature_set_stability.csv")
    syn = C("synthetic_methods.csv")
    sdet = C("synthetic_detection.csv").set_index("kind")
    srt = pd.read_csv(R / "synthetic_real_types.csv", index_col=0)
    hier = C("consensus_hierarchy.csv")
    la = C("label_agreement_all_events.csv") if (R / "label_agreement_all_events.csv").exists() else None
    km = ms[ms.method == "kmeans"].set_index("value")

    def a(x, y):
        return ag[(ag.a == x) & (ag.b == y)].ari.iloc[0]
    meths = ["kmeans", "gmm", "leiden", "hdbscan", "ae"]
    off = [a(x, y) for i, x in enumerate(meths) for y in meths[i + 1:]]
    stab = {m: ms[(ms.method == m) & ms.stability.notna()] for m in meths}
    fs7 = fs[fs.feature_set == "timing7"].set_index("k")
    fs9 = fs[fs.feature_set == "all9"].set_index("k")
    jmin = jac.groupby("method").jaccard_mean.min()
    best = syn.groupby("method").ari_truth.max()
    chosen_syn = syn[syn.chosen].set_index("method").ari_truth
    return f"""
<h2>2. Burst types</h2>
<h3>2.1 Five methods, partial agreement</h3>
<p>Clustering used seven timing features. Amplitude ratio and synchrony are nearly independent of every timing feature
(|r| ≤ 0.08) and add mostly measurement noise: with all nine features, k-means reproducibility over mouse subsets fell
from {fs7.loc[4, 'stability']:.2f} to {fs9.loc[4, 'stability']:.2f} at k = 4 (mean over k = 3–8: {fs7.loc[3:8, 'stability'].mean():.2f} vs {fs9.loc[3:8, 'stability'].mean():.2f}), while the k = 4
partition itself barely changed (ARI {fs7.loc[4, 'ari_timing7_vs_all9_same_k']:.2f}). They are used as descriptors instead.
Cluster structure is weak: the silhouette never exceeds {km.silhouette.max():.2f}, and HDBSCAN finds one dense mode holding
83% of events, with the rest noise ({ms[(ms.method == 'hdbscan') & (ms.value == '100|5')].noise_frac.iloc[0] * 100:.0f}%) or a 0.8% sliver of isolated events after
seconds of silence; at every larger setting it labels ≥98% as noise. The other methods' own selection rules gave
k-means k = {ch['kmeans_k']} (stability ARI {km.stability.iloc[2]:.2f}), a {ch['gmm_k']}-component GMM (BIC elbow), Leiden with
2 communities (resolution {ch['leiden_resolution']:g}; higher resolutions were less stable) and an autoencoder whose 3-d latent space
held {ch['ae_k']} GMM components (Fig. 6). Pairwise agreement between methods is modest (ARI {min(off):.2f}–{max(off):.2f}; Fig. 7). Across
independent halves of the mice (5 random splits), a kNN classifier trained on one half reproduced the other half's own
clustering with mean ARI {cm.loc['kmeans', 'mean']:.2f} (range {cm.loc['kmeans', 'min']:.2f}–{cm.loc['kmeans', 'max']:.2f}) for k-means, {cm.loc['gmm', 'mean']:.2f} for the GMM and
{cm.loc['ae', 'mean']:.2f} for the autoencoder. Leiden ({cm.loc['leiden', 'min']:.2f}–{cm.loc['leiden', 'max']:.2f}) and HDBSCAN ({cm.loc['hdbscan', 'min']:.2f}–{cm.loc['hdbscan', 'max']:.2f}) are
bimodal: their two-group split replicated in three splits and failed in two. Per-cluster Jaccard stability over mouse
subsets is ≥{jac[jac.method == 'kmeans'].jaccard_mean.min():.2f} for every k-means cluster, {jac[jac.method == 'gmm'].jaccard_mean.min():.2f}–{jac[jac.method == 'gmm'].jaccard_mean.max():.2f} for GMM components and
{jac[jac.method == 'ae'].jaccard_mean.min():.2f}–{jac[jac.method == 'ae'].jaccard_mean.max():.2f} for autoencoder clusters. Leiden's two communities are essentially "≥3 spikes" versus doublets
(ARI {a('leiden', 'n_spikes>=3'):.2f}); no method reproduces the classic LTS criterion (ARI ≤ {max(a(m, 'lts_classic') for m in meths):.2f}).</p>
{img("fig06_model_selection", "Figure 6. Model selection. k-means: silhouette and stability (ARI between the full-sample solution and refits on 8 random 80% subsets of mice). GMM and autoencoder: BIC. Leiden: stability over 5 subsets; labels give the number of communities with ≥1% of events. Dotted: chosen.")}
{img("fig07_agreement", "Figure 7. Left: adjusted Rand index between methods and two reference partitions (classic LTS criterion; ≥3 spikes) on the 148,213-event fit sample. Right: cross-mouse reproducibility, one dot per random split of the mice into halves.")}
<h3>2.2 Consensus taxonomy</h3>
<p>The evidence-accumulation consensus over k-means, GMM, Leiden and the autoencoder (HDBSCAN had fewer than two clusters of
≥1% and did not vote) yields {cs['k']} types by majority vote (Table; Figs. 8–9). The tree has two upper levels. The first,
longest-lived split separates multi-spike events in ongoing firing (T3, T4, T6) from the rest; the second separates events that start
after a long silence (T2, T5) from doublets in ongoing firing (T0, T1). A 15-nearest-neighbour classifier reproduces the
consensus labels with {100 * cv['mean_random']:.1f}% accuracy (5-fold) and {100 * cv['mean_by_mouse']:.1f}% when whole mice are held out, so the type boundaries
transfer across mice. The consensus agrees most with k-means (ARI {cs['ari_with_methods']['kmeans']:.2f}) and less with the GMM ({cs['ari_with_methods']['gmm']:.2f}),
the autoencoder ({cs['ari_with_methods']['ae']:.2f}) and Leiden ({cs['ari_with_methods']['leiden']:.2f}).</p>
<p>Mechanistically, the types fall into three groups. <b>Tonic events</b> (T0, T1, T4, T6; together about 77% of events) start
out of ongoing firing after 11–24 ms of silence and rarely meet the LTS criterion (0–10%); T1 and T4 occur at prior rates near
40 spikes/s and recur every 50–65 ms, as expected of chance short ISIs in high-rate firing. <b>Post-silence events</b> (T2, T5;
about 15%) start after 0.2–0.4 s of silence, at prior rates near 5 spikes/s, and are followed by ~0.1 s of silence; 58% and
73% of them meet the LTS criterion, and together they hold 62% of all classic LTS events. T5 is the textbook LTS burst; T2
is its two-spike counterpart. <b>T3</b> (8%) has the LTS intraburst signature, the shortest first ISI (2.7 ms) and clear
deceleration (last/first ISI 1.38), but follows only ~24 ms of silence and recurs every ~0.3 s; it is a candidate for
low-threshold bursts triggered after brief hyperpolarisation, or for bursts whose preceding silence was broken by a stray
spike. Amplitude falls more within multi-spike types (last/first 0.92–0.95) than within doublets (0.96–0.98). Synchrony differs
little between types; T5 is the most synchronous, but only by about 0.1 log units (≈10%).</p>
{type_table_html(table, names)}
{img("fig08_type_features", "Figure 8. Feature distributions per consensus type in the fit sample (violins; dots: medians). T0 sparse tonic doublet, T1 high-rate tonic doublet, T2 post-silence doublet, T3 decelerating burst after short silence, T4 high-rate tonic run, T5 post-silence LTS burst, T6 sparse multi-spike event.")}
{img("fig09_type_sequences", "Figure 9. Left and middle: median ISI and amplitude by position for events with ≥4 spikes. ISIs cannot exceed the region threshold (3.7–6.3 ms), which caps visible deceleration. Right: share of each type by region (mean over sessions).")}
<h3>2.3 Synthetic check</h3>
<p>On synthetic trains with four planted kinds of event (Fig. 10), the detector found the first spike of every planted burst;
{100 * (1 - sdet.loc['lts_burst', 'exact_n']):.0f}% of planted LTS bursts were truncated where their decelerating ISIs crossed the threshold. The classic
LTS criterion also labelled {100 * sdet.loc['tonic_burst', 'lts_label']:.0f}% of planted tonic bursts and {100 * sdet.loc['tonic_chance', 'lts_label']:.0f}% of chance doublets as LTS, because
low-rate tonic firing often provides 100 ms of silence by chance. Refitted on synthetic events, the methods recovered the planted
kinds only partly: best ARI over each parameter grid was {best['gmm']:.2f} (GMM), {best['ae']:.2f} (autoencoder), {best['leiden']:.2f} (Leiden),
{best['kmeans']:.2f} (k-means) and {best['hdbscan']:.2f} (HDBSCAN), and the parameters chosen by each selection rule did worse
({chosen_syn['gmm']:.2f}, {chosen_syn['ae']:.2f}, {chosen_syn['leiden']:.2f}, {chosen_syn['kmeans']:.2f}, {chosen_syn['hdbscan']:.2f}). Stability-based rules favour coarse
splits. The real-data classifier assigned {100 * srt.loc['lts_doublet', '2']:.0f}% of planted LTS doublets to T2 and {100 * srt.loc['lts_burst', '5']:.0f}% of planted LTS bursts to T5
(most of the rest to T3), but also called {100 * srt.loc['tonic_burst', '5']:.0f}% of planted tonic bursts T5 when they followed a long gap. The types
therefore encode firing context and intraburst pattern; they do not by themselves prove the mechanism.</p>
{img("fig10_synthetic", "Figure 10. Synthetic validation. Left: detector recall per planted kind. Middle: ARI between each method's clusters and the planted kinds (gray: every parameter tried; diamond: the parameter the selection rule picks). Right: real-data types assigned to synthetic events (rows sum to 1).")}
"""


def runtimes_html(table, rt, meta):
    return f"""
<h2>Run times</h2>
<p>Wall-clock time per stage from <code>timings.jsonl</code>. Parallel per-session records are merged, so the wall-clock column is
the time the stage occupied; the worker column sums the records. The droplet (s-8vcpu-16gb, $0.14286/h) was created at
17:38 UTC on 1 December 2026 {"and deleted at " + meta['now'][11:16] + " UTC on " + str(int(meta['now'][8:10])) + " December, after" if meta.get('deleted') else "; at the time of this report it had run"} {meta['elapsed_h']:.2f} h, costing about
${meta['cost_usd']:.2f}. Time between stages went to writing and checking code. The detection events stage ran twice
(the first run was killed by the agent's memory limit), the synthetic check ran twice (a selection-rule fix), and the
consensus ran twice (the cut rule changed from longest lifetime to majority vote, Section 2.2).</p>
{table(rt)}
"""


def build(img, table, rt, meta):
    import report_sections as S
    ch = J("chosen_params.json")
    parts = [
        "<h1>Thalamic burst types in Visual Behavior Neuropixels</h1>",
        f"<p class='meta'>75 sessions (one per mouse), 62 without the thalamus histology flag · report generated "
        f"{meta['now'][:16].replace('T', ' ')} UTC on the thalamic-bursts droplet</p>",
        S.summary(),
        detection(img, table),
        categorisation(img, table),
        S.behaviour(img, table),
        methods(dict(halves=5, **ch)),
        limitations(),
        runtimes_html(table, rt, meta),
        S.files(),
    ]
    return "\n".join(parts)
