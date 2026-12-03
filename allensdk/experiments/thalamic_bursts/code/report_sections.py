"""Summary, behaviour section and file list of report.html (numbers read from results/)."""

from __future__ import annotations

from report_text import C, J, R, pd, np  # noqa: F401


def files():
    return """
<h2>Files</h2>
<ul>
<li><code>code/</code>: <code>detect.py</code> (return maps, thresholds, events), <code>detect_checks.py</code> (counts, QC, amplitude),
<code>features.py</code>, <code>cluster.py</code> (sample, fit, stability, consensus, featureset stages), <code>synthetic.py</code>,
<code>label_events.py</code> (types for all events, behaviour tables, per-burst table), <code>behaviour.py</code>, <code>summaries.py</code>,
<code>fig_detect.py</code>, <code>fig_cluster.py</code>, <code>fig_behaviour.py</code>, <code>runtimes.py</code>, <code>report.py</code>,
<code>report_text.py</code>, <code>report_sections.py</code>.</li>
<li><code>figs/</code>: every figure in this report as PNG.</li>
<li><code>results/</code>: the tables behind each figure (CSV/JSON), <code>units_all.parquet</code> (per-unit counts, all thalamic
units) and <code>peri_event_rates.parquet</code>.</li>
<li><code>droplet_work/bursts_table.parquet</code> (1.28 GB, not in git): the per-burst table with behaviour described in Section 3.</li>
<li><code>timings.jsonl</code>: one timing record per stage and session; <code>droplet/</code>: droplet setup scripts and
<code>droplet_log.json</code> (creation and deletion times).</li>
</ul>
"""


def _t(fam, group="all_thal", type_=None, **kw):
    t = C("behaviour_tests.csv")
    t["type"] = t.type.astype(str)
    t = t[(t.family == fam) & (t.group == group)]
    if type_ is not None:
        t = t[t.type == str(type_)]
    for k, v in kw.items():
        t = t[t[k] == v]
    return t.iloc[0]


def _r(row, d=2):
    return f"{row.ratio_b_over_a:.{d}f} ({row.ratio_lo:.{d}f}–{row.ratio_hi:.{d}f})"


def _inv(row, d=2):
    """The inverse ratio (a / b) with its CI."""
    return f"{1 / row.ratio_b_over_a:.{d}f} ({1 / row.ratio_hi:.{d}f}–{1 / row.ratio_lo:.{d}f})"


def summary():
    cs = J("consensus_summary.json")
    cv = J("consensus_knn_cv.json")
    qa = C("qc_vs_fail_stats.csv")
    qa = qa[(qa.group == "all") & (qa.measure == "lts_spike_fraction")].iloc[0]
    lgd5 = _t("running", "LGd", 5)
    pr5 = _t("pupil", type_=5, running=True)
    ps5 = _t("pupil", type_=5, running=False)
    pk = C("peri_event_tests.csv")
    pk["type"] = pk.type.astype(str)
    lk = pk[(pk.group == "LGd") & (pk.type == "5") & (pk.trigger == "lick_bout") & (pk.window == "post_0_200ms")]
    return f"""
<h2>Summary</h2>
<div class="summary"><p>Candidate bursts, runs of ≥2 spikes with every ISI below a region threshold (3.7–6.3 ms), were
detected in all 75 sessions: 52.1 million events at valid times from QC thalamic units. Classic low-threshold (LTS) bursts occur at
0.04–0.08 per unit-second, and units that fail QC put {qa.ratio_fail_over_qc:.1f}× more of their spikes into them, mainly through the
ISI-violation criterion. Five clustering methods agree only partly because the events form a continuum (silhouette ≤ 0.22). A
majority-vote consensus gives {cs['k']} types: four tonic types that arise out of ongoing firing (77% of events), two post-silence
LTS-like types (15% of events, 62% of classic LTS events) and a decelerating burst after short silence (8%); a kNN classifier
reproduces them in held-out mice with {100 * cv['mean_by_mouse']:.0f}% accuracy. Post-silence LTS bursts (T5) fall with arousal: in LGd they are
{lgd5.ratio_b_over_a:.1f}× ({lgd5.ratio_lo:.1f}–{lgd5.ratio_hi:.1f}) more frequent at rest than during running, and across the thalamus the large-pupil
tertile has {pr5.ratio_b_over_a:.2f}× (running) and {ps5.ratio_b_over_a:.2f}× (stationary) the small-pupil rate, while tonic doublets rise 13–23%.
T5 bursts are also more frequent in the active block, during engaged periods, on hits and after lick-bout onsets
(LGd {lk.ratio.min():.1f}–{lk.ratio.max():.1f}×). These are associations across 62 sessions, and the types describe firing context and intraburst
pattern; they do not by themselves establish the T-type calcium mechanism.</p></div>
"""


def behaviour(img, table):
    rf = C("running_fraction.csv")
    rf = rf[~rf.flagged]
    t = C("behaviour_tests.csv")
    t["type"] = t.type.astype(str)
    tf = C("behaviour_tests_with_flagged.csv")
    tf["type"] = tf.type.astype(str)
    keys = ["family", "group", "type", "a", "b", "running", "block"]
    m = t.merge(tf, on=[k for k in keys if k in t.columns and k in tf.columns], suffixes=("", "_f"))
    lost = int(((m.q < 0.05) & ((m.q_f >= 0.05) | ((m.ratio_b_over_a > 1) != (m.ratio_b_over_a_f > 1)))).sum())
    gained = int(((m.q >= 0.05) & (m.q_f < 0.05)).sum())
    nsig = int((m.q < 0.05).sum())
    ap = C("active_vs_passive_within_running.csv")
    ap5 = ap[(ap.type == 5)].set_index(["group", "running"])
    sh = C("type_share_flagged_vs_not.csv")
    lg = sh[(sh.group == "LGd") & (sh.type == 5)].set_index("flagged").share
    pk = C("peri_event_tests.csv")
    pk["type"] = pk.type.astype(str)

    def peri(trig, run, g, k):
        r = pk[(pk.trigger == trig) & (pk.running == run) & (pk.group == g) & (pk.type == str(k))
               & (pk.window == "post_0_200ms")].iloc[0]
        return f"{r.ratio:.2f} ({r.ratio_lo:.2f}–{r.ratio_hi:.2f})"
    kept = 22849922
    tot = 52121974
    plain = (tot - kept) / 0.9
    # per-region running table for the two post-silence types and all events
    rows = []
    for g in ["LGd", "LP", "MG", "post_thal", "other_thal", "all_thal"]:
        r = {"region": g}
        for k, lab in (("5", "T5 stationary/running"), ("2", "T2 stationary/running"), ("all", "all events stationary/running")):
            x = _t("running", g, k)
            r[lab] = _r(x) + ("*" if x.q < 0.05 else "")
        x = _t("pupil", g, 5, running=True)
        r["T5 large/small pupil (running)"] = _r(x) + ("*" if x.q < 0.05 else "")
        r["sessions"] = int(x.n_sessions)
        rows.append(r)
    tab = pd.DataFrame(rows)
    return f"""
<h2>3. Behaviour during bursts</h2>
<p>Every valid QC event was assigned its consensus type by the 15-NN classifier (52.1 M events; the consensus agrees with
per-event k-means labels at ARI 0.73), and rates were computed per unit-second in each behavioural state. Mice ran (&gt;5 cm/s)
during {100 * rf.running_frac.mean():.0f}% of valid time on average (median {100 * rf.running_frac.median():.0f}%; 62 sessions).</p>
<h3>3.1 Running and pupil</h3>
<p>Running barely changes the total event rate (stationary/running {_r(_t('running', type_='all'))}, all thalamus), but it separates the
types (Fig. 11, table). The post-silence types are more frequent at rest: T5 {_r(_t('running', type_=5))} and T2 {_r(_t('running', type_=2))}
across the thalamus, and far more in LGd (T5 {_r(_t('running', 'LGd', 5), 1)}, T2 {_r(_t('running', 'LGd', 2))}; 29 sessions) and LP (T5
{_r(_t('running', 'LP', 5))}). MG, posterior and other thalamus show no running effect on these types. This matches the earlier
observation that LGd burst-spike fractions halve during running. Pupil size, within running and within stationary periods,
has a larger and more uniform association: from the smallest to the largest pupil tertile, T5 falls to {_r(_t('pupil', type_=5, running=True))}
(running) and {_r(_t('pupil', type_=5, running=False))} (stationary), T2 to {_r(_t('pupil', type_=2, running=True))}, while the tonic doublets T0 and T1 rise
by 13–23%. In LGd and LP, T5 roughly halves from small to large pupil.</p>
{img("fig11_running_pupil", "Figure 11. Left: stationary/running rate ratio per type and region (geometric mean over sessions of per-session ratios, 95% bootstrap CI; filled markers: FDR q < 0.05). Middle and right: rate in each pupil tertile relative to the smallest, all thalamus (mean over sessions; band: 95% CI of the mean rate, scaled).")}
{table(tab)}
<p style="font-size:13px;color:#5f5e5a">Ratios with 95% CI; * FDR q &lt; 0.05 (Wilcoxon signed-rank on per-session log ratios).</p>
<h3>3.2 Task, stimuli, saccades and licks</h3>
<p><b>Blocks.</b> T5 is most frequent in the active change-detection block: the passive replay of the same images has
{_r(_t('block', type_=5, b='passive'))} times its rate, the gray-screen block {_r(_t('block', type_=5, b='spontaneous'))} (Fig. 12). The difference holds within
running (LGd {ap5.loc[('LGd', True), 'ratio_passive_over_active']:.2f}, LP {ap5.loc[('LP', True), 'ratio_passive_over_active']:.2f}) and within stationary periods, but pupils were much smaller in the active block
(mean z {ap5.loc[('LGd', True), 'pupil_active']:+.2f} vs {ap5.loc[('LGd', True), 'pupil_passive']:+.2f} in the replay, LGd sessions, running), and blocks always come in the same order, so arousal and
time in session are plausible explanations. <b>Engagement and outcome.</b> Within the active block, T5 is {_r(_t('engagement', type_=5))} times as
frequent when the mouse is engaged (≥2 rewards in the previous 2 min) and {_r(_t('outcome', type_=5, b='hit'))} times as frequent in hit as in miss
trials; false alarms and correct rejections do not differ (17 sessions with enough of both). <b>Stimulus triggers.</b> 15–120 ms
after an image change, every type is 1.4–2.2 times as frequent as in the rest of the block (T5 {_r(_t('trigger', type_=5, b='change_onset', block='active'))},
T6 {_r(_t('trigger', type_=6, b='change_onset', block='active'))}); ordinary image onsets raise rates by 16–37%, offsets by at most 15%, and after omitted
images the post-silence types dip slightly (T5 {_r(_t('trigger', type_=5, b='omission', block='active'))}).</p>
<p><b>Saccades and licks.</b> All types rise briefly 50–100 ms after saccades, by at most 14% across the thalamus (Fig. 13), as expected
from the visual transient of an eye movement. Around lick-bout onsets every type rises from about 0.5 s before the first lick,
which follows the image change; T5 then peaks 0.1–0.25 s after the first lick (0–200 ms ratio {peri('lick_bout', True, 'all_thal', 5)} running,
{peri('lick_bout', False, 'all_thal', 5)} stationary). The rise is concentrated in LGd ({peri('lick_bout', True, 'LGd', 5)} running). The first lick of a
hit also triggers the reward, and licking moves the jaw and head, so this association cannot be assigned to licking itself.</p>
{img("fig12_task", "Figure 12. Left: rates by stimulus block relative to the active block. Middle: rates 15–120 ms after image onset, offset and change, and 15–750 ms after an omitted image, relative to the rest of the active block. Right: engaged/disengaged and hit/miss and false-alarm/correct-reject rate ratios. All thalamus; mean or geometric mean over sessions, 95% CI.")}
{img("fig13_peri_saccade_lick", "Figure 13. Event rates around saccades and lick-bout onsets (first lick after ≥1 s without licks), relative to −1 to −0.5 s, all thalamus, in 50-ms bins. Mean over sessions, 95% CI.")}
<h3>3.3 Robustness and the per-burst table</h3>
<p>Adding the 13 histology-flagged sessions leaves the behavioural results largely unchanged: of {nsig} comparisons with FDR q &lt; 0.05,
{lost} lose significance or change sign, and {gained} further comparisons become significant with the extra sessions. The flagged sessions do
differ in composition: their "LGd" units fire more post-silence bursts (T5 {100 * lg[True]:.1f}% vs {100 * lg[False]:.1f}% of LGd events), consistent
with mislocalised units, which supports leaving them out. The per-burst table (<code>droplet_work/bursts_table.parquet</code>, 1.28 GB zstd, not in git) holds
{kept / 1e6:.1f} M of the {tot / 1e6:.1f} M valid QC events: every event except plain tonic doublets (2 spikes, &lt;100 ms pre-silence; about
{plain / 1e6:.0f} M), of which a 10% random sample is kept with <code>weight = 10</code>. The full table would have been about 3.6 GB. Each row has the
session, mouse, unit, region, time, consensus type, intrinsic features and behaviour at event onset (block, running speed, pupil,
stimulus trigger, time since saccade, lick and reward, rewards in the last 2 min, trial outcome).</p>
"""
