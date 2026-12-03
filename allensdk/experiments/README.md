# Visual Behavior Neuropixels thalamus experiments

Each folder answers one question about the thalamus using the Allen Visual Behavior Neuropixels (VBN) dataset. In VBN, head-fixed mice watch flashed natural images and lick for water when the image changes. Pupil size and wheel speed are recorded throughout.

## Experiments

| Folder | Question | Sessions | Start with |
|---|---|---|---|
| [`thalamic_bursts/`](thalamic_bursts) | How can thalamic bursts be detected, what types are there, and what does the mouse do during each type? The follow-up asks what bursts reveal about activity elsewhere in the brain. | 75 (one per mouse) | [`README.md`](thalamic_bursts/README.md), `report.html`, `atlas.html` |
| [`pupil_pathways/`](pupil_pathways) | Does pupil size change millisecond-scale coupling between visual thalamus and cortex? | 16 (15 mice) | [`README.md`](pupil_pathways/README.md), `report.html` |
| [`pupil_thalamus/`](pupil_thalamus) | Does thalamic firing track pupil size? | 16 | `report.html`, [`code/README.md`](pupil_thalamus/code/README.md) |
| [`running_thalamus/`](running_thalamus) | Does thalamic firing follow running speed? | 16 | `report.html`, [`code/README.md`](running_thalamus/code/README.md) |
| [`lick_timing/`](lick_timing) | After an image change, when does the decision to lick appear in thalamus, cortex and midbrain? | 15 (14 mice) | `report.html` |
| [`presentation/`](presentation) | Slides and notes covering lick timing, pupil and running. | n/a | [`quick_explanation.md`](presentation/quick_explanation.md) |

Every experiment folder follows the same layout:

- **`report.html`**: the full write-up, self-contained with figures inlined.
- **`code/`**: the analysis.
- **`results/` (and `figs/`)**: the tables behind every figure.

GitHub displays HTML as source, so download a report or clone the repository and open it in a browser. The PNG figures display directly on GitHub.

## Conventions shared by all experiments

- **Unit QC.** `quality == "good"`, `amplitude_cutoff < 0.1`, `presence_ratio > 0.9` and `isi_violations < 0.5`.
- **Region groups.** LGd, LP, MG, posterior thalamus, other thalamus, VISp, higher visual areas, SC/MRN and hippocampus. [`../scripts/vbn_cache.py`](../scripts/vbn_cache.py) defines them. VBN did not record motor thalamus (VAL/VM), so SC/MRN serves as the movement-related comparison.
- **Histology flags.** Sessions with a thalamic flag in `abnormal_histology` are left out of the thalamic statistics. Each report says whether including them changes anything.
- **Statistics.** Sessions or mice are the unit of replication, and intervals are 95% bootstrap intervals. All results are associations. VBN contains no monosynaptic pairs: sharp 1–4 ms cross-correlogram peaks are almost absent.

## Data

None of the raw data is in git. All of it is public in the Allen S3 bucket `visual-behavior-neuropixels-data` (region us-west-2), and each experiment lists the exact files it needs.

| Session set | Used by | Files | Size | List |
|---|---|---|---|---|
| 16 sessions with the best LGd and LP coverage | `lick_timing`, `pupil_thalamus`, `running_thalamus`, `pupil_pathways` | session NWBs | 48 GB | [`_droplet_setup/vbn_aria_droplet.txt`](_droplet_setup/vbn_aria_droplet.txt), [`_droplet_setup/sessions_selected.csv`](_droplet_setup/sessions_selected.csv) |
| 75 sessions, one per mouse | `thalamic_bursts` | session NWBs | 220 GB | [`thalamic_bursts/droplet/download.txt`](thalamic_bursts/droplet/download.txt), [`thalamic_bursts/results/sessions_selected.csv`](thalamic_bursts/results/sessions_selected.csv) |
| 62 of those sessions, one probe each | `thalamic_bursts` follow-up (LFP) | probe LFP NWBs | 274 GB | [`thalamic_bursts/droplet/lfp_probes.json`](thalamic_bursts/droplet/lfp_probes.json) |

The analyses never read the NWB files directly. An extraction step checks each file against the Allen manifest hash and writes a compact per-session cache to `<cache>/<session_id>/`:

- units with quality metrics and brain structure
- spike times
- stimulus presentations, trials, licks and rewards
- running speed and eye tracking
- invalid times and session metadata

[`../scripts/vbn_extract.py`](../scripts/vbn_extract.py) writes the cache for the 16-session set. [`thalamic_bursts/code/extract.py`](thalamic_bursts/code/extract.py) writes it for the 75-session set and deletes each NWB after extraction, so those 220 GB never have to fit on disk at once. To browse the dataset or fetch single sessions through the AllenSDK cache instead, see [`../DATASETS.md`](../DATASETS.md).

Each experiment's per-session intermediate files go to an ignored `droplet_work/` folder and are not committed.

## Compute

Every experiment ran on a temporary DigitalOcean droplet (8 vCPU, 16 GB RAM) and was summarised on a laptop.

- **Shared setup.** [`_droplet_setup/`](_droplet_setup) has the shared environment (Python 3.11, allensdk 2.16.2, pinned by `uv.lock`) and the download and extraction pipeline for the 16-session set.
- **Thalamic bursts.** `thalamic_bursts/droplet/` has its own setup scripts.
- **House style.** [`COMMON_BRIEF.md`](COMMON_BRIEF.md) is the brief the analysis agents worked from: report structure, statistics and figure rules. Its paths refer to the droplet.
