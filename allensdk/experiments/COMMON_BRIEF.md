# Shared brief for the Visual Behavior Neuropixels experiments

Three experiments run in parallel on the same data, for a student (Atrin) whose main
interest is mathematical neuroscience. Each experiment has its own question and its
own output folder. This file holds what they share. Read it fully before starting.

## Compute

- Analysis runs on a DigitalOcean droplet: `ssh root@164.92.77.74`. SSH key auth from
  this machine already works. 8 vCPU, 16 GB RAM, Ubuntu 24.04.
- The droplet is shared by all three experiments at once. Use at most 2 CPU-heavy
  processes and about 4 GB RAM at a time. Load one session at a time and set
  `OMP_NUM_THREADS=2`.
- Python: `/root/allen/.venv/bin/python` (Python 3.11, allensdk 2.16.2, numpy 1.23.5,
  pandas 1.5.3, scipy, scikit-learn, statsmodels, matplotlib, seaborn, pyarrow).
  Do not upgrade numpy or pandas in that environment. If you need another package,
  make a separate venv with `/root/.local/bin/uv`.
- Put your remote working files in `/root/work/<exp_name>/`.
- Run long jobs detached and read their logs:
  `setsid -f bash -c 'cmd' > log 2>&1 < /dev/null`. A plain `nohup cmd &` over ssh
  keeps the ssh call hanging.
- Never run `doctl`, and never reboot, resize or destroy the droplet. Do not delete or
  modify anything under `/data/vbn`. The droplet is deleted automatically at
  10:32 UTC on 2026-11-02, and earlier if the work finishes, so aim to finish within
  about 3 hours and copy everything you need back to this machine.

## Data on the droplet

16 Visual Behavior Neuropixels (VBN) sessions, selected for thalamic coverage: at least
15 good units in both LGd and LP and at least 20 in VISp. Each was hash-verified
against the Allen manifest.

- Per-session cache: `/data/vbn/compact/<session_id>/`
  - `units.parquet`: all in-brain units, with quality metrics, `structure_acronym`,
    CCF coordinates and probe position
  - `spikes.npz`: spike times (s) for every unit in `units.parquet`
  - `stimulus_presentations.parquet`, `trials.parquet`, `licks.parquet`,
    `rewards.parquet`
  - `running_speed.parquet`: `timestamps`, `speed` in cm/s, about 60 Hz
  - `eye_tracking.parquet`: `timestamps`, `pupil_area`, `likely_blink`,
    `pupil_area_raw`, pupil/eye/corneal-reflection ellipse fits, about 60 Hz
  - `invalid_times.parquet` (if any), `meta.json`
- Session table: `/data/vbn/sessions_selected.csv`. It has mouse, genotype,
  novel/familiar, histology flags and per-region unit counts. Three sessions have
  `thalamus_histology_flag == True`. Report thalamic results without them, and say
  whether including them changes anything.
- Loader: `/root/allen/vbn_cache.py`. A local copy is at
  `/home/atrin/Documents/University/Research/allensdk/scripts/vbn_cache.py`. Read it.

  ```python
  import sys; sys.path.insert(0, "/root/allen")
  from vbn_cache import load_session, SESSIONS, REGION_GROUPS, THALAMUS_GROUPS, bin_counts, aligned_counts
  s = load_session(1064639378)   # QC on by default
  s.units.group                  # region group per unit
  s.spikes(unit_id)              # spike times
  ```

  QC: `quality == "good"`, `amplitude_cutoff < 0.1`, `presence_ratio > 0.9`,
  `isi_violations < 0.5`. The `group` column holds one of these values:

  | Group | Contents |
  |---|---|
  | `LGd` | first-order visual thalamus |
  | `LP` | higher-order visual thalamus, mouse pulvinar |
  | `MG` | auditory thalamus: MGv, MGd, MGm |
  | `post_thal` | posterior and multisensory thalamus: SGN, PIL, POL, PoT, PP |
  | `other_thal` | `TH` (thalamus with no finer label), Eth, LGv, ... |
  | `VISp` | primary visual cortex |
  | `VIS_higher` | higher visual areas |
  | `SC_MRN` | deep superior colliculus and midbrain reticular nucleus, premotor |
  | `other_midbrain` | other midbrain structures |
  | `hippocampus` | hippocampal formation |

## Dataset facts

- Stimulus blocks: `stimulus_presentations` has `stimulus_block`, `stimulus_name` and
  `active` columns. In a checked session (1053718935) the blocks were:

  | Block | Content |
  |---|---|
  | 0 | active change detection, about 60 min (`active == True`) |
  | 1 | spontaneous gray screen, 10 s |
  | 2 | Gabor receptive-field mapping |
  | 3 | spontaneous gray screen, about 5 min |
  | 4 | full-field flashes |
  | 5 | passive replay of block 0 with the lick spout retracted (`active == False`) |

  Confirm the blocks in each session you use.
- Task:
  - Natural images flash for 250 ms, then 500 ms of gray screen.
  - The mouse is rewarded with water for licking within the response window after the
    image identity changes (`is_change`).
  - About 3 to 5% of non-change flashes are omitted (`omitted == True`).
- `trials.parquet` columns:
  - outcomes: `go`, `catch`, `hit`, `miss`, `false_alarm`, `correct_reject`, `aborted`
  - timing: `change_time_no_display_delay`, `response_time`, `lick_times`, `reward_time`
- Timing: `stimulus_presentations.start_time` should be the display-corrected flash
  onset. Use it for change flashes (`is_change & active`).
  - In session 1053718935 it sits a constant **≈45 ms** after
    `trials.change_time_no_display_delay`.
  - Measure all latencies from `start_time`.
  - Sanity check: LGd should respond about 30 to 40 ms after `start_time`. If it
    responds about 80 ms after, you are on the uncorrected clock.
- Motor thalamus (VAL, VM) and VPM/VPL were not recorded in these sessions, and
  essentially nowhere in this dataset. Say so in the report. `SC_MRN` is the closest
  movement-related structure available.
- Reference numbers from the dataset paper (Bennett et al., Cell 2026; preprint
  bioRxiv 10.1101/2025.10.17.683190). Use them as sanity checks.
  - Image-identity decoding latency (time to half-max): LGd 38 ms, VISp and lateral
    areas 44 to 46 ms, VISpm and VISam about 53 ms, SC/MRN 64 ms.
  - Image-change decoding latency: LP earliest at about 51 to 53 ms, then
    LGd/VISp/VISl/VISal about 60 ms, then VISpm/VISam/SC/MRN about 64 ms.
  - Behavior timing: lick decoding from midbrain units reaches half-max at about
    123 ms, lick decoding from face video at 201 ms, and the median first lick comes
    about 424 ms after the change.
  - Task engagement modulates responses more strongly going up the thalamocortical
    hierarchy, most of all in SC/MRN. Novelty barely changes LGd responses.

## Output (on this machine)

Write only to
`/home/atrin/Documents/University/Research/allensdk/experiments/<exp_name>/`:

- `report.html`: one self-contained file. No external assets; figures are inline SVG
  or base64 PNG; under 8 MB total.
- `code/`: the scripts you ran. They should reproduce the figures on the droplet.
- `results/`: small CSV or JSON tables behind every figure.

Do not write anywhere else. In particular, leave `allensdk/scripts/`, `app.py`,
`explorer/`, `data/` and the other experiment folders alone.

## Report style

- Reader: a student who knows basic neuroscience.
- Structure:
  1. A summary of 3 to 6 sentences that answers the question directly, with the key
     numbers.
  2. One section per question. Each section has one or two figures and a short
     paragraph on what the figure shows and what it means.
  3. A brief Methods section with enough to reproduce: sessions, QC, binning,
     statistics.
  4. Limitations.
- Register: formal, compact and plain. No hype and no filler.
- Every quantitative claim gives n (sessions, mice, units) and uncertainty: a bootstrap
  CI, or SEM across sessions. Treat sessions or mice as the unit of replication, not
  pooled units.
- Correlation is not causation. Say so where it matters. Report null results plainly.

## Figures

- Label every axis with units. Titles state the finding. Mark time zero.
- Use the same region colors in every figure and in all three experiments:

  | Region | Color |
  |---|---|
  | LGd | `#2a78d6` |
  | LP | `#eb6834` |
  | VISp | `#1baf7a` |
  | VIS_higher | `#eda100` |
  | MG | `#e87ba4` |
  | SC_MRN | `#008300` |
  | other_thal and post_thal | `#6250d6` |
  | hippocampus | `#e34948` |
  | baselines and references | neutral gray `#8a8984` |

- One y-axis per plot, never two. If two measures differ in scale, make two panels.
- Lines about 1.5 to 2 px. Light, recessive grid. Light background. No 3D.
- No rainbow colormaps. Use a single-hue sequential map (Blues), or a blue–gray–red
  diverging map centred on zero.
- With 2 or more series, include a legend, and label lines directly where possible so
  color is not the only cue.
- Render every figure and look at it before embedding. Check for overlapping labels
  and clipped text.

## Done means

- `report.html` exists and opens in a browser.
- Every figure in it was generated from the data by the code in `code/`.
- Your final message summarises the main findings with numbers, lists the files, and
  flags caveats and anything you could not do.
