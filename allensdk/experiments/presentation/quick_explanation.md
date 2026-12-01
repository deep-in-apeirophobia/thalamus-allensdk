# Quick explanation: three thalamus experiments

**Data.** Allen Visual Behavior Neuropixels: 16 sessions (15 mice) with the best LGd and LP coverage. Mice watch flashed natural images and lick for water when the image changes. Pupil and wheel speed are recorded at 60 Hz. Motor thalamus (VAL/VM) was not recorded, so SC/MRN (deep superior colliculus + midbrain reticular nucleus) stands in as the premotor region. Statistics treat sessions or mice as replicates, with 95% bootstrap CIs. Everything is correlational.

## 1. Lick timing: when does the decision appear?

- **Method.** Align spikes to the image change; compare hits, misses and the preceding repeated flash; decode change vs repeat and hit vs miss from 10 units; test repeated flashes that were or were not followed by a spontaneous lick.
- **Answer.** Visual onset LGd 31 ms, VISp 34, higher visual 37, LP 40, SC/MRN 62. Change signal 43–55 ms. Hit/miss information appears at 50–60 ms in LGd and cortex but grows largest in SC/MRN (0.74 at 200 ms, half-rise 130 ms), about 250 ms before the first lick (387 ms).
- **Key test.** Without any image change, SC/MRN and posterior thalamus still respond more to the flash the mouse will lick to (SC/MRN 0.68 at 150 ms). The choice signal is flash-evoked, not a change detector and not a slow motor ramp.
- **Caveat.** LP does not lead change decoding here, unlike the dataset paper; the resolution is about 10 ms.

## 2. Pupil: does thalamus track arousal?

- **Method.** Clean pupil, 1-s bins, per-unit correlation with pupil and its derivative, circular-shift nulls, running controls, ±10 s lags, burst detection (≥ 100 ms silence, ISI ≤ 4 ms).
- **Answer.** LGd couples more strongly than VISp: within the active block r = 0.14 vs 0.08 (0.20 vs 0.13 when blocks are pooled). LP is 0.07 within the active block. Firing leads pupil by about one 1-s bin (LP 1.3 s). LGd burst spikes fall from 3.4% with a small pupil to 1.9% with a large one. Pupil does not scale flash responses.
- **Caveat.** Pooled values include differences between blocks. 1-s bins cannot resolve delays.

## 3. Running: does thalamus follow locomotion?

- **Method.** Forward wheel speed in 1-s bins, per-unit correlation and modulation index, circular-shift nulls, pupil-adjusted partial correlation, alignment to run onsets.
- **Answer.** Mice run 80% of task time and slow by 17 cm/s when licking. LGd firing rises with running (57% of units up, 9% down; index +0.13) and keeps 87% of its coupling after pupil adjustment. LP splits: 27% up, 35% down, net zero, with full absolute coupling. Most regions change about 0.5–0.75 s before speed crosses 5 cm/s, but the wheel is already accelerating then.

## Together

LGd and visual cortex follow the stimulus and the animal's state (pupil, running). SC/MRN and posterior thalamus carry the choice to lick. LP is mixed. The proposed next step is burst *types*: per-burst features (pre-burst silence, trigger, spikes per burst, ISI progression, post-burst silence) instead of a burst fraction.

**Files.** Slides: `thalamus_experiments.pptx` (speaker notes inside) and `.pdf`. Details, corrections and likely questions: `notes.md`. Full reports: `../lick_timing/report.html`, `../pupil_thalamus/report.html`, `../running_thalamus/report.html`.
