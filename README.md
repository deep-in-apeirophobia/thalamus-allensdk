# Thalamus in the Allen Neuropixels data

This repository analyses thalamic activity in the Allen Brain Observatory Visual Behavior Neuropixels (VBN) dataset. It also contains a local app for browsing Allen recordings.

## Start here

- **[`allensdk/experiments/`](allensdk/experiments)**: the experiment index, with each experiment's question, sessions, required data and report.
  - **[Thalamic burst types](allensdk/experiments/thalamic_bursts).** Detects bursts in 75 sessions and sorts them into seven types with k-means, GMM, kNN-graph Leiden, HDBSCAN, an autoencoder and kNN classification. It records the mouse's behaviour around each burst, then uses the burst types to read out activity in cortex, hippocampus and midbrain.
  - **[Pupil and thalamocortical pathways](allensdk/experiments/pupil_pathways).** Measures how pupil size and running change millisecond-scale coupling between visual thalamus and cortex.
  - Earlier experiments on the same data: lick timing, pupil and thalamus, running and thalamus.
- **[`allensdk/DATASETS.md`](allensdk/DATASETS.md)**: practical notes on the Allen Neuropixels releases. It covers the cache classes, session tables, gotchas and real download sizes.
- **[`allensdk/README.md`](allensdk/README.md)**: the Streamlit explorer app and the Python environment.

Reports are self-contained HTML files. GitHub shows HTML as source, so download a report or clone the repository and open it in a browser.

## Data

No raw data is committed. All of it is public in the Allen S3 bucket `visual-behavior-neuropixels-data`. Each experiment lists the exact NWB files it needs together with their manifest hashes. The total download is 48 GB for the 16-session experiments and 220 GB for the burst experiment; the burst experiment's LFP follow-up adds 274 GB. Intermediate per-session files stay in ignored `droplet_work/` folders. The committed `results/` folders hold every table behind the figures.

## Layout

| Path | Contents |
|---|---|
| `allensdk/experiments/` | One folder per experiment, plus the shared droplet setup and brief |
| `allensdk/scripts/` | `vbn_extract.py` and `vbn_cache.py` (compact VBN cache writer and loader) and `dg_direction.py` (Visual Coding direction tuning) |
| `allensdk/app.py`, `allensdk/explorer/`, `allensdk/tests/` | Explorer app and its tests |
| `allensdk/notebooks/` | AllenSDK access notebooks |
| `allensdk/reports/`, `allensdk/research_notes/` | Literature survey of how the Allen visual datasets are used |
| `allensdk/results/` | Outputs of the Visual Coding direction analysis |
