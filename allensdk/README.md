# AllenSDK workspace

This folder holds the thalamus experiments on Visual Behavior Neuropixels, notes on the Allen datasets, and a local explorer app.

- [`experiments/`](experiments): the experiment index, with the data each experiment needs. Start with [thalamic burst types](experiments/thalamic_bursts) and [pupil and thalamocortical pathways](experiments/pupil_pathways).
- [`DATASETS.md`](DATASETS.md): how to load the Allen Neuropixels releases, their gotchas and real download sizes.
- [`scripts/`](scripts): `vbn_extract.py` and `vbn_cache.py` build and load the compact per-session VBN cache that the experiments use.

## Explorer app

A local Streamlit UI for the AllenSDK notebooks in this directory. It supports Visual Coding Neuropixels, Visual Behavior Neuropixels, and Visual Behavior Ophys.

### Run

From this directory, enter the existing Nix environment and start the app:

```bash
nix develop
uv sync
uv run streamlit run app.py
```

Open http://localhost:8501. If direnv already activated the flake, skip `nix develop`. On other systems, use Python 3.11 and run the last two commands. Plotly uses the project's December 2023 dependency cutoff. Streamlit has a documented cutoff exception so it can share the packaging dependency required by CAVEclient.

The app starts with a small, deterministic synthetic demo. Click **Load experiment** to try the controls without downloading Allen data.

### Explore a recording

1. Choose a dataset and its cache directory, then click **Browse experiments**. Existing metadata is reused. A new cache may need a metadata download.
2. Filter the experiment table, choose an ID, and click **Load experiment**. The `cached` column identifies locally available recording files. Enable **Download missing recording files** to fetch a new recording, which can be several GB.
3. Select brain regions and samples, then set the time window. Samples are individual units for Neuropixels or cells for calcium imaging.
4. Choose a heatmap, population activity, spike raster, calcium traces, imaging plane, or sample summary. Download the selected sample summary as CSV.

The existing Visual Coding cache includes session `715093703`. Its default directory is `data/visual-coding-neuropixels`. The calcium imaging notebook uses a directory named `visual-behavior-neuropixels`; choose the directory containing the Ophys release if you downloaded imaging data there. Keep new Ophys downloads in `data/visual-behavior-ophys`.

If the recording flags invalid time intervals, the interface lists them. Exploratory plots do not automatically exclude those intervals.

Spike rates count all spikes in the half-open selected interval and divide by elapsed seconds. Raster display is capped at 2,000 spikes per unit. Population plots average the selected samples; they do not represent the entire recorded brain. Calcium traces are limited to 5,000 displayed frames, while sample summaries use all frames in the window. Selection is capped at 200 samples to keep the browser responsive.

### 3D brain

Neuropixels units with valid Allen CCF coordinates can be displayed in a rotatable 3D view, colored by firing rate over the chosen time window. Use the time controls to compare activity across windows. These positions come from each unit's peak channel, not a reconstructed cell body.

Click **Download Allen brain outline** to fetch the Allen CCF 2017 root structure mesh, or supply a local OBJ mesh with AP, DV, LR axes in Allen CCF micrometers. Without a mesh, the view shows located samples alone. The download is optional and explicit, with a 100 MiB limit. Units without coordinates are omitted and counted in the interface. Imaging ROI pixels are not atlas coordinates, so Ophys recordings without registered positions do not get a 3D brain placement. The demo uses clearly labeled simulated positions generated independently of the region names. Their placement is not anatomically meaningful.

Allen's [reference-space API](https://allensdk.readthedocs.io/en/stable/allensdk.api.queries.reference_space_api.html) documents the structure mesh, and the [reference-space example](https://allensdk.readthedocs.io/en/v2.16.1/_static/examples/nb/reference_space.html) describes atlas axes.

### Validation

```bash
nix develop --command python -m unittest discover -s tests -v
```

Recording objects stay in the current browser session to avoid reloading NWB files on every control change. This is a local research app; the server binds to localhost by default.
