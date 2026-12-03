# Pupil and thalamocortical pathways

This experiment asks whether spikes pass between visual thalamus and cortex differently when the pupil is large. It measures millisecond-scale spike coupling along five pathways between LGd, LP, VISp, higher visual areas and SC/MRN, and tests how pupil size and running change that coupling. It is the fourth experiment in the Visual Behavior Neuropixels series and uses the same 16 sessions (15 mice) as `pupil_thalamus/` and `running_thalamus/`.

## Read the results

| File | Contents |
|---|---|
| [`report.html`](report.html) | Full write-up: what the cross-correlograms detect, coupling by state, pupil contrasts, burst versus tonic spikes, validation, methods and limitations. |
| [`results/`](results) | Six figures (`01_*.png` to `06_*.png`) and every table behind them; `summary.json` and `validation.json` hold the headline numbers and the synthetic checks. |
| [`code/README.md`](code/README.md) | What each script does and how to run it. |

The HTML file is self-contained. GitHub shows its source, so download the file or clone the repository and open it in a browser.

![LGd to VISp cross-correlograms](results/01_lgd_visp_ccg.png)

## Main findings

The main results use the 13 sessions without thalamic histology flags: 409 LGd, 441 LP, 778 VISp, 3,373 higher visual and 116 SC/MRN units.

- **No monosynaptic peaks.** Sharp cross-correlogram peaks 1–4 ms after a spike, the usual sign of a direct connection, were almost absent. Only 40 of 504,471 unit pairs showed one, including 4 of 25,927 LGd→VISp pairs. The analysis therefore measures fast coupling: extra target spikes 1–10 ms after a source spike, beyond what a 25-ms jitter correction and a one-flash-cycle (750 ms) shift predictor remove.
- **Running.** Running weakened forward coupling in most pathways. The largest drop was VISp→higher visual (−0.73 percentage points, 95% CI −0.94 to −0.50); LGd→VISp fell by 0.36 pp (0.10 to 0.70).
- **Pupil, at rest.** A larger pupil weakened coupling by 0.19–0.38 pp (q ≤ 0.014) in five pathways:
  - LGd→higher visual and LP→higher visual
  - VISp→higher visual and higher visual→VISp
  - VISp→LP

  The LGd→VISp change was not distinguishable from zero. Only 7 sessions had at least 5 minutes in each pupil tertile at rest, because the mice ran a median 86% of the time.
- **Pupil, while running.** Pupil size changed coupling little. The largest effect was a small drop in LGd→VISp coupling (−0.09 pp, q = 0.10).
- **Bursts.** LGd and LP burst spikes were followed by five to ten times more cortical coupling than tonic spikes. Bursts are only 1–5% of thalamic spikes, so they explain little of the pupil effects. [`../thalamic_bursts/`](../thalamic_bursts) follows this up.

## Data

| Data | Size | Where it is listed |
|---|---|---|
| 16 VBN session NWB files | 48 GB | [`../_droplet_setup/vbn_aria_droplet.txt`](../_droplet_setup/vbn_aria_droplet.txt); the session table is [`../_droplet_setup/sessions_selected.csv`](../_droplet_setup/sessions_selected.csv) |

The files are public in the Allen S3 bucket `visual-behavior-neuropixels-data` (region us-west-2).

The sessions were selected for thalamic coverage: at least 15 good units in both LGd and LP and at least 20 in VISp. Three sessions have `thalamus_histology_flag` set and are left out of the main results.

[`../../scripts/vbn_extract.py`](../../scripts/vbn_extract.py) turns each NWB into a compact cache, and [`../../scripts/vbn_cache.py`](../../scripts/vbn_cache.py) loads it.

The per-session outputs of `pathways.py` (about 3.5 MB per session) are not in git. `summarize.py` reduces them to the tables in `results/`.

## Reproduce

[`../_droplet_setup/`](../_droplet_setup) builds the environment on a droplet:

- `pyproject.toml` and `uv.lock` define the environment: Python 3.11, allensdk 2.16.2, numpy 1.23.5.
- `pipeline.sh` runs the steps in order. `finalize.py` checks each download against the Allen manifest hashes. `vbn_extract.py` writes the cache to `/data/vbn/compact/<sid>/`. `build_table.py` writes the session table.

Then follow [`code/README.md`](code/README.md): run `validate.py` and `pathways.py --workers 5` on the droplet (about 75 min on 8 vCPU, about 2.5 GB per worker), then `summarize.py` and `report.py` locally.

Keep this folder next to `../pupil_thalamus/`: `pupil_helpers.py` imports that experiment's pupil cleaning and session binning.
