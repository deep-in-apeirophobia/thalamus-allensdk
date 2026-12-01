# Study notes: three thalamus experiments in Visual Behavior Neuropixels

These notes accompany `thalamus_experiments.pptx`. The slides carry speaker notes; this file explains how each analysis works, where each number comes from, and which questions to expect. Every number below is taken from the experiment reports (`<experiment>/report.html`) or their `results/` tables.

Deck: 25 main slides (about 25 minutes) and 2 backup slides.

## 1. Shared background

### Dataset

- **Visual Behavior Neuropixels (VBN)**, Allen Institute; reference paper Bennett et al., Cell 2026 (preprint bioRxiv 10.1101/2025.10.17.683190).
- **Task.** Head-fixed mice on a wheel see natural images for 250 ms, separated by 500 ms of gray. A lick within the response window after an image change earns water (hit). No lick is a miss. Catch trials contain a sham change, where a lick is a false alarm. About 3–5% of repeated flashes are omitted.
- **Session order.** Active task (about 60 min), 10 s gray, Gabor mapping, about 5 min gray, full-field flashes, passive replay of the active images with the lick spout retracted. The block structure was identical in all 16 sessions.
- **Sessions.** 16 sessions from 15 mice, selected for at least 15 good units in both LGd and LP and at least 20 in VISp. Three sessions (1062755416, 1070961372, 1101263832) carry thalamic histology flags; thalamic results exclude them. Including them changes the results by a few milliseconds or a few hundredths of r.
- **Missing regions.** Motor thalamus (VAL, VM) and VPM/VPL contain essentially no units in VBN. SC/MRN (deep superior colliculus and midbrain reticular nucleus) serves as the premotor comparison. It is present in only 8–10 sessions.

### Region groups and colours

| Group | Content | Colour |
|---|---|---|
| LGd | first-order visual thalamus | blue |
| LP | higher-order visual thalamus (mouse pulvinar) | orange |
| MG | auditory thalamus (MGv, MGd, MGm) | pink |
| post_thal | SGN, PIL, POL, PoT, PP | purple |
| VISp | primary visual cortex | green |
| VIS_higher | higher visual areas | yellow |
| SC_MRN | deep SC + MRN | dark green |

### Pipeline

1. The 16 NWB files (about 2.7 GB each) were downloaded to a DigitalOcean droplet in sfo3, next to the Allen S3 bucket, and checked against the manifest's blake2b hashes.
2. Each file was converted to a compact cache: spike times, pupil, running, licks, trials, stimulus table.
3. The three analyses ran in parallel, each writing `report.html`, `code/` and `results/`.
4. The droplet was deleted afterwards. Total cost was about US$0.43.

### Terms used in the slides

- **PSTH.** Peri-stimulus time histogram: firing rate averaged over trials, aligned to an event.
- **Onset latency.** First time the baseline-subtracted PSTH stays above baseline mean + 3 SD for 10 ms. **Half-max latency** is the first time it reaches half of its peak. Onset is always earlier than half-max, which matters when comparing with Bennett et al., who report half-max values.
- **Unit-matched onset.** Onset depends on how many units are averaged (more units, less noise, earlier crossing). Drawing exactly 10 units per region removes that bias.
- **Decoding.** A linear classifier predicts a label (change or repeat; hit or miss) from the spike counts of 10 units. Cross-validated accuracy of 0.5 is chance.
- **Circular-shift null.** The behavioural trace is rotated in time relative to the spikes. This keeps the autocorrelation of both signals and destroys only their alignment, which is the right null for slow signals such as pupil and speed.
- **BH FDR.** Benjamini–Hochberg false-discovery-rate correction across units.
- **Bootstrap CI.** Sessions (or mice) are resampled with replacement; the 2.5th and 97.5th percentiles of the statistic form the interval. Units are never treated as independent replicates.
- **Modulation index.** (rate running − rate stationary) / (rate running + rate stationary). Ranges from −1 to +1.
- **Partial correlation.** Correlation between two signals after a covariate (running, or pupil) has been regressed out of both.
- **Burst / tonic.** Thalamic relay cells fire bursts when hyperpolarised, because T-type calcium channels de-inactivate. Operational rule (Lu et al. 1992): at least 100 ms of silence, then spikes no more than 4 ms apart.
- **Display delay.** `stimulus_presentations.start_time` is the corrected flash onset, about 45 ms after `trials.change_time_no_display_delay`. LGd responding 23–38 ms after `start_time` confirms the correct clock.

## 2. Experiment 1: lick timing

**Folder:** `allensdk/experiments/lick_timing/`

**Question.** When does the decision to lick appear, relative to the image change, the visual responses and thalamic activity?

### Method

| Step | What it does | Code |
|---|---|---|
| Extraction | Spike counts in 2 ms bins around every flash; engagement flag (reward rate ≥ 2/min over ±25 trials) | `code/extract.py` |
| PSTHs and latencies | Population PSTH per region for hits, misses and the preceding repeated flash; onset and half-max | `code/analyze.py`, `code/common.py` (`onset_latency`, `halfmax_latency`) |
| Change signal | Change-flash PSTH minus preceding-flash PSTH, same trials | `code/analyze.py` |
| Decoding | Ridge least squares (equivalent to shrinkage LDA), 10 or 20 random units, causal 50 ms windows in 10 ms steps, 5-fold CV; shuffle null rerun 25 times; onset = 3 consecutive steps above the 99th percentile | `code/decode.py` |
| Lick-aligned residual | For each lick, subtract the PSTH predicted from its flash history; what remains is lick-related | `code/analyze.py` (`predicted_visual`) |
| No-change licks | Repeated flashes followed by a lick 150–750 ms later vs flashes with no lick | `code/flash_lick.py` |
| Reaction time | Partial Spearman correlations within session; RT tertiles | `code/analyze.py` (`partial_spearman`) |

Session 1077711823 was excluded because the mouse never engaged (13 hits, 278 misses). That leaves 15 sessions from 14 mice; thalamic results use 12 sessions from 11 mice.

### Results

- **Behaviour (engaged trials).** Hit rate 0.83 (0.81–0.88), false-alarm rate 0.12 (0.10–0.24), d′ 2.03 (1.60–2.38). Median first lick 387 ms (342–416) after the change. Reward follows about 10 ms after the first lick.
- **Visual onsets, 10 units.** LGd 31 ms (28–36), VISp 34 (33–37), higher visual 37 (35–39), LP 40 (35–54), SC/MRN 62 (39–93).
- **Change signal onset.** Higher visual 43 ms, VISp 45, LGd 53, LP 55. LP reaches half of its peak change signal first (45 ms, against 51 in LGd and 55 in VISp), because its response to the repeated image is only about half of its change response.
- **Hit vs miss in PSTHs.** Larger on hits in cortex. Nearly all-or-none in SC/MRN and posterior thalamus. No stable difference in the mean LGd and LP responses.
- **Decoding.** Change vs repeat is decodable in every region by 50–70 ms. Hit vs miss rises at 50–60 ms in LGd and cortex and stays near 0.6. In SC/MRN it reaches 0.74 at 200 ms, half-rise 130 ms (100–170), which matches the 123 ms midbrain lick-decoding latency in Bennett et al.
- **No-change licks.** 3,650 repeated flashes followed by a lick vs 11,824 without. SC/MRN decoding rises at 60 ms and reaches 0.68 at 150 ms; posterior thalamus 0.59; LGd, LP and VISp ≤ 0.56. The decision signal therefore does not require an image change.
- **Lick-aligned.** SC/MRN and posterior thalamus rise above the flash-locked prediction about 300–450 ms before the lick. Visual cortex falls below it in the last 100 ms.
- **Reaction time.** Visual onset does not predict RT (slow − fast tertile within ±4 ms in every region). None of 24 partial correlations survives Bonferroni correction.

### How to read the figures

- **Fig 2 (PSTHs):** solid = hit, dashed = miss, gray = preceding repeated flash. The gap between solid and gray is the change signal; between solid and dashed is the hit–miss difference.
- **Fig 4 (decoding):** ticks under the curves mark decoding onset. The left panel cannot order the visual regions, because they all cross within one or two 10 ms steps.
- **Fig 4b (no-change licks):** the key figure. Without any image change, SC/MRN still separates flashes that will be licked from those that will not.
- **Fig 8 (cascade):** all latencies on one axis; open diamonds are Bennett et al. values.

### Caveats

- LP does not lead change decoding here, unlike Bennett et al. (LP about 51 ms first). With 10 units and 50 ms windows the resolution is about 10 ms; their decoders used whole populations. The PSTH half-max result agrees with theirs.
- Whether the SC/MRN signal is locked to the change or to the lick rests on RT-tertile curves with overlapping intervals; it is supporting evidence only.
- Hits and misses differ in state; pre-change hit/miss decoding of 0.51–0.55 shows this.
- The lick sensor registers tongue contact, which follows the motor command by tens of milliseconds.

### Likely questions

- *Why compare with the preceding flash rather than with misses?* The preceding flash is the same trial, same state, same image history except for the change. Misses differ in engagement.
- *Why 10 units?* Decoding accuracy and onset both depend on population size; a fixed count makes regions comparable. Results with 20 units are in Table 3 of the report.
- *Is the SC/MRN signal motor?* It appears 60–70 ms after a flash and is larger when a lick follows, with or without a change. That pattern fits a visually triggered decision signal better than a slow ramp locked to movement.
- *Why is the median lick earlier than Bennett et al. (387 vs 424 ms)?* Session selection, exclusion of aborted and auto-rewarded trials, and the lick sensor leading the frame clock by about 9 ms.

## 3. Experiment 2: pupil and thalamus

**Folder:** `allensdk/experiments/pupil_thalamus/`

**Question.** Does thalamic activity track pupil size, and how does that compare with visual cortex?

### Method

| Step | What it does | Code (`code/analyze.py`) |
|---|---|---|
| Pupil cleaning | Remove blink frames and values beyond 6 robust SD; interpolate gaps ≤ 0.5 s on a 30 Hz grid; 1 Hz zero-phase Butterworth within runs > 3 s; z-score per session; numerical derivative | `preprocess_pupil` |
| Binning | 1-s bins; a bin needs ≥ 70% valid pupil samples; invalid recording intervals removed | `bin_means`, `binned_speed` |
| Coupling | Pearson r per unit with pupil and with its derivative, in active, spontaneous and passive blocks and pooled | `unit_coupling` |
| Significance | 199 circular shifts per unit, within block; BH FDR per session, context, mode and signal | `circular_shift`, `bh_qvalues` |
| Controls | Stationary bins only (< 2 cm/s); partial r after regressing out speed, speed² and block indicators | `unit_coupling` (`partial`) |
| Timing | Population correlation at lags of ±10 s; peak lag per session | `lag_curve` |
| Bursts | Lu 1992 rule; burst-spike fraction by pupil-size third and by phase (constriction, stable, dilation); LGd and LP | `burst_spikes`, `burst_rows` |
| Flash gain | Baseline-subtracted flash responses regressed on image, pupil, speed; additive vs multiplicative models, 5-fold CV | `flash_rows` |

Primary sample: 13 sessions, 12 mice.

### Results

- **Pooled coupling (all blocks together).** Mean session-median r: LGd 0.199 (0.148–0.246), LP 0.182 (0.151–0.214), MG 0.168, VISp 0.132 (0.083–0.186), higher visual 0.077, SC/MRN −0.097 (CI includes 0). LGd − VISp = 0.067 (0.001–0.127). About 40% of LGd units are significantly positive.
- **Within single blocks** (computed from `results/session_coupling_summary.csv`):

  | Mean session-median r | Pooled | Active | Passive | Gray |
  |---|---|---|---|---|
  | LGd | 0.20 | 0.14 | 0.12 | 0.03 |
  | LP | 0.18 | 0.07 | 0.08 | 0.05 |
  | VISp | 0.13 | 0.08 | 0.05 | 0.00 |
  | LGd, running-adjusted | 0.08 | 0.12 | 0.04 | 0.00 |
  | LP, running-adjusted | 0.07 | 0.08 | 0.04 | 0.01 |

- **Timing.** Peak lags: LP 1.31 s (1.00–1.69), higher visual 1.54 s (1.15–2.00), LGd 1.08 s (−0.38 to 2.77), VISp 0.69 s (−0.08 to 1.15). In the active and passive blocks all four regions peak at the first positive 1-s bin.
- **Bursts.** Large − small pupil burst fraction: LGd −1.52 percentage points (−1.97 to −1.14), from 3.4% to 1.9%; LP −1.24 (−1.72 to −0.79). Constriction − dilation: LGd +0.90 (0.45–1.45), LP +0.20 (0.04–0.44). Same direction as Crombie et al. 2024.
- **Flash gain.** All pupil slopes include zero (LGd 0.08, −0.50 to 0.59 spikes/s per z). No region favours multiplicative over additive gain.

### How to read the figures

- **Fig 01:** each small dot is a session, the large marker the mean with bootstrap CI. Panels: median r, fraction significantly positive, fraction significantly negative, peak lag.
- **Fig 04:** per block, three markers per region: raw (circle), stationary (square), running-adjusted (triangle).
- **Fig 05:** positive lag means firing now predicts pupil later.
- **Fig 06:** burst-spike percentage by pupil size (left) and pupil phase (right).

### Caveats

- **Pooling.** The headline values pool blocks. Pupil size and firing both differ between blocks, so part of the pooled r is between-block covariation. Within the active block, LGd still exceeds VISp; LP does not.
- **Running.** The pooled running-adjusted drop (0.20 → 0.08) also removes block indicators. Within the active block running barely matters for LGd (0.14 → 0.12); in passive replay it matters more (0.12 → 0.04).
- **Timing.** 1-s bins and a 1 Hz filter. A peak at +1 s is a coarse lead, consistent with the pupil being a slow readout of arousal; it does not establish causation or order the regions.
- **Bursts.** Spike sorting can miss late burst spikes, and `isi_violations < 0.5` may drop the burstiest units. The analysis keeps only burst-spike fractions, not individual bursts.
- Pupil area is image-derived, not a calibrated diameter.

### Likely questions

- *Is LGd's pupil coupling just running?* Not within the active task: removing running changes LGd from 0.14 to 0.12. In passive replay running accounts for more.
- *Why does SC/MRN not couple positively?* Its units have mixed signs and the group has only 9 sessions; its interval includes zero.
- *Does LP lead the pupil?* All visual regions peak at the first positive bin. LP's interval is the tightest, but the data cannot say LP leads more than the others.
- *How do the bursts relate to the classic tonic/burst story?* Small pupil (low arousal) gives more bursts, as expected from hyperpolarisation and T-channel de-inactivation. Burst type and mechanism are not analysed yet.

## 4. Experiment 3: running and thalamus

**Folder:** `allensdk/experiments/running_thalamus/`

**Question.** Is running speed recorded, and does it map onto thalamic firing?

### Method

| Step | What it does | Code |
|---|---|---|
| Speed | Forward wheel speed (negative values set to 0), 59.95 Hz, 1-s bins needing ≥ 45 samples. Running ≥ 5 cm/s, stationary < 1 cm/s | `code/analyze.py` (`avg`) |
| Coupling | Per-unit Pearson r with speed; modulation index (≥ 20 s in each state) | `session` |
| Significance | 999 circular shifts within block, ≥ 30 s displacement; BH FDR per session and block | `shift_test` |
| Pupil control | Pupil area and intercept regressed from speed and rate; partial r; residual speed shifted for the null | `session` |
| Transitions | Onset: ≥ 2 s below 1 cm/s, then ≥ 1 s above 5 cm/s, ≤ 3 s to accelerate; events ≥ 10 s apart; 100 ms traces; first 300 ms interval with ≥ 10% population change | `events`, `mean_aligned`, `code/transition_speed.py` |
| Visual gain | Running vs stationary flash responses per unit and image; response_running = a × response_stationary + b; additive (a = 1) vs multiplicative (b = 0), units held out | `session` |
| Statistics | Mouse-cluster bootstrap, 2,000 resamples, equal session weights | `code/report.py` |

Behaviour uses all 16 sessions; neural results use the 13-session primary sample.

### Results

- **Behaviour.** Running fraction: active 80.2% (64.6–91.4), passive 69.6%, gray 76.2%. Speed in seconds with a lick is 16.7 cm/s lower (−22.9 to −10.7). Engaged minus disengaged running fraction +5.6 percentage points (0.9–11.4).
- **Coupling (active task).**

  | Region | Modulation index | Positive % | Negative % | Pupil-adjusted r |
  |---|---|---|---|---|
  | LGd | +0.13 (0.08–0.19) | 57.0 | 9.1 | +0.086 (0.053–0.115) |
  | LP | −0.00 (−0.04–0.03) | 27.2 | 34.7 | −0.024 (−0.055–0.013) |
  | VISp | +0.10 (0.04–0.16) | 40.8 | 14.9 | +0.031 |
  | post_thal | −0.01 | 26.1 | 43.8 | −0.064 |
  | SC/MRN | +0.10 (0.05–0.15) | 34.6 | 43.1 | −0.082 |

- **Pupil control.** Absolute coupling retained after removing pupil: LGd 87%, LP 105%, VISp 90%, SC/MRN 96%. SC/MRN has the largest median |r| (0.31).
- **Run onset.** First 10% population change relative to the 5 cm/s crossing (985 onsets, 12 sessions): VISp −0.75 s, higher visual −0.75, LGd −0.55, LP −0.55, SC/MRN −0.55 (−1.95 to −0.35), posterior thalamus −0.35, hippocampus −0.15.
- **Gain.** Active LGd favours additive gain (MSE difference −2.95); passive LP favours multiplicative (+3.81). Most comparisons do not separate the models.
- **Context.** Speed coupling is slightly stronger in passive replay than in the task (LGd Δr −0.056, −0.118 to −0.004).

### How to read the figures

- **main_summary:** left, modulation index per region; middle, right-pointing triangles = % significantly positive units, left-pointing = negative; right, heat map of population change around run onset.
- **pupil_adjustment:** circles raw, squares pupil-adjusted, on identical pupil-valid bins.
- **onset_traces:** solid = active, dashed = passive; the bottom-right panel is wheel speed on the same bouts.

### Caveats

- The wheel already accelerates before the 5 cm/s crossing, so negative crossing times are not leads over movement onset.
- Running, licking, reward and pupil covary. Pupil adjustment is linear.
- Some mice run almost continuously, so stationary samples and clean onsets are scarce.
- The active/passive comparison is confounded by block order and different speed distributions.

### Likely questions

- *Is LP unaffected by running?* No. Its mean is near zero because 27% of units increase and 35% decrease. Its absolute coupling is as strong as LGd's.
- *Does SC/MRN start firing before running?* Its active-block trace rises from about −1.5 s, but that trace has 4 sessions and the interval for the 10% crossing runs from −1.95 to −0.35 s. Treat it as a hint.
- *Is LGd's running effect arousal?* Most of it survives pupil adjustment (87% retained), but a linear pupil covariate cannot remove all arousal.

## 5. Corrections to the earlier chat summaries

The first summaries of these experiments, written when the reports came back on 2026-11-02, contain four statements that the reports and tables do not support as phrased. The slides use the corrected versions.

1. **Pupil, "LGd 0.20 vs VISp 0.13".** These values pool all blocks. Within the active block the values are LGd 0.14, LP 0.07, VISp 0.08. LGd > VISp holds within blocks; LP > VISp does not.
2. **Pupil, "much of the coupling runs through running".** The drop from 0.20 to 0.08 comes mostly from the block terms in the regression. Within the active block, removing running changes LGd from 0.14 to 0.12.
3. **Running, "after accounting for pupil, LP's coupling goes to zero".** LP's mean r was near zero before adjustment as well (−0.014 raw, −0.024 adjusted). Its absolute coupling is fully retained (105%).
4. **Running, "SC/MRN ramps 1–1.5 s before onset; LGd and visual cortex rise right at onset".** The report's table gives LGd −0.55 s and VISp −0.75 s, so they also change before the threshold crossing. SC/MRN crosses at −0.55 s (−1.95 to −0.35); the earlier rise is visible only in the 4-session active-block trace.

## 6. Code change in `pupil_thalamus`

On 2026-11-11 the four scripts in `pupil_thalamus/code/` were rewritten from a compressed one-line style into readable Python with named functions, docstrings and named constants (`BURST_SILENCE_S = 0.1`, `BURST_ISI_S = 0.004`, `N_SHIFTS = 199`). The rewrite was verified to produce byte-identical outputs on synthetic sessions (`analyze.py`, `validate.py`) and on the real results (`report.py`, `check_outputs.py`). The only deliberate change is that result files are now read in sorted order, which moved the jittered dots in figures 1 and 7 and the row order of two CSVs; no number in the report changed. These changes are uncommitted. The running-speed code is still in the compressed style.

## 7. General questions to prepare for

- *Why these 16 sessions?* They have the most LGd and LP units together with VISp; thalamic populations are small (median 23 LGd and 15 LP units per VBN session).
- *Why no motor thalamus?* It was not targeted in VBN. Answering the motor-thalamus question needs a different dataset.
- *Is any of this causal?* No. All three experiments are observational.
- *What is new relative to Bennett et al.?* Candidate contributions, not yet checked against the wider literature: the no-change lick test showing that the SC/MRN choice signal does not need an image change; the pupil and running comparisons across thalamic nuclei; the burst-fraction replication of Crombie et al. 2024 in a separate dataset.
- *What comes next?* Burst types (per-burst events and features, region-specific thresholds from ISI return maps), finer timing for state signals, LP subdivisions, and more SC/MRN sessions.
