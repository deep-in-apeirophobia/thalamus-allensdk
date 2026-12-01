# Pupil and thalamocortical pathways

Measures millisecond-scale spike coupling between LGd, LP, VISp, higher visual areas and SC/MRN in the 16 VBN sessions, and how it changes with pupil size and running.

| File | Does |
|---|---|
| `ccg.py` | Cross-correlograms, the closed-form 25-ms and 5-ms jitter corrections, the shift predictor, the pair screens and the thalamic spike types. No I/O. |
| `pupil_helpers.py` | Loads the pupil cleaning and session binning from `../../pupil_thalamus/code/analyze.py`, so both experiments use the same preprocessing. |
| `pathways.py` | Per-session analysis on the droplet. Writes `../droplet_work/sessions/<sid>/`. |
| `validate.py` | Synthetic checks of `ccg.py` against brute force, jitter surrogates, an injected connection and a periodic stimulus. Writes `../results/validation.json`. |
| `summarize.py` | Group statistics: mouse bootstrap intervals, the circular-shift null, unit-level checks, spike-type tables. Writes `../results/*.csv` and `summary.json`. |
| `figures.py`, `report.py` | Figures and the self-contained `../report.html`. |

## Running

`pathways.py` needs the compact VBN cache (`/data/vbn/compact`) and the loader `/root/allen/vbn_cache.py`, as set up by `../../_droplet_setup/`. Keep this folder next to `pupil_thalamus/` (it imports that experiment's `analyze.py`).

```bash
# on the droplet, in /root/work/experiments/pupil_pathways/code
/root/allen/.venv/bin/python validate.py
/root/allen/.venv/bin/python pathways.py --workers 5   # about 75 min on 8 vCPU; ~2.5 GB per worker

# locally, after copying droplet_work/ back
python summarize.py
python report.py
```

`pathways.py` skips sessions that already have an `audit.json`; `--force` redoes them. The per-session outputs in `droplet_work/` (about 3.5 MB per session) are not committed; `summarize.py` reduces them to the small tables in `results/`. Every random step uses a fixed seed, and the bootstrap draws do not depend on call order.
