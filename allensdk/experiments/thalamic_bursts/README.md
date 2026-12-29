# Thalamic burst types in Visual Behavior Neuropixels

This experiment detects bursts in every QC-passing thalamic unit of 75 Visual Behavior Neuropixels (VBN) sessions, one session per mouse. It sorts the bursts into types with six methods and records the mouse's behaviour around each burst. A follow-up then uses the burst types as a probe of activity elsewhere in the brain.

## Read the results

| File | Contents |
|---|---|
| [`report.html`](report.html) | Run 1: detection thresholds, the seven burst types, agreement between clustering methods, behaviour around bursts, methods, limitations and run times. |
| [`atlas.html`](atlas.html) | Follow-up: what each type looks like and what bursts reveal about cortex, hippocampus, midbrain, field potentials and behaviour. |
| [`figs/`](figs) | Every figure as PNG: `fig01`–`fig13` belong to the report; `atlas_*` and `probe_*` belong to the atlas. |
| [`results/`](results) | The table behind every figure. `results/probe/` and `results/atlas/` belong to the atlas. |

Both HTML files are self-contained, with the figures inlined. GitHub shows their source, so download the file or clone the repository and open it in a browser.

![Bursts of each type aligned on their first spike](figs/atlas_aligned.png)

## Main findings

Statistics use the 62 sessions without thalamic histology flags, with sessions as the unit of replication. All results are associations: running, pupil, engagement and task block covary, and VBN contains no monosynaptic pairs.

- **Detection.** Each region's intraburst ISI threshold comes from the density of first ISIs after at least 100 ms of silence:

  | Region | Threshold |
  |---|---|
  | LGd | 3.7 ms |
  | LP | 4.5 ms |
  | Posterior thalamus | 6.3 ms |
  | Other thalamus | 5.2 ms |
  | MG | 4 ms (fallback, no clear peak) |

  QC units give 52.1 M candidate events at valid times, 74% of them doublets. Classic LTS bursts (Lu et al. 1992) contain 1.4–2.1% of spikes.
- **Types.** The events form a continuum (silhouette ≤ 0.22). Five methods cluster them: k-means, GMM, Leiden on a kNN graph, HDBSCAN and an autoencoder. A majority-vote consensus across these methods gives seven types. A 15-NN classifier reproduces the types on held-out mice with 92.7% accuracy.
- **QC bias.** Units that fail QC put twice as large a share of their spikes into LTS bursts, so QC filtering under-represents the burstiest units.
- **Behaviour.**
  - Post-silence types are 1.5–3.7× more frequent at rest.
  - LGd LTS bursts halve from the small to the large pupil tertile.
  - Image changes raise every type 1.4–2.2× within 120 ms.
- **Bursts as a probe** (atlas).
  - **V1 firing.** Around LGd LTS bursts, V1 fires 15% below phase-matched control in the 300 ms before and 14% below in the 300 ms after. It peaks at 1.19× control 13.5 ms after burst onset.
  - **Field potentials.** The field potential swings 34–37 µV positive about 70 ms before the burst, and delta power is 0.3–0.5 SD higher.
  - **Decoding.**
    - Burst-type counts alone predict cortical and hippocampal firing (R² 0.46–0.49, 10-s bins), licking (0.39) and pupil (0.36).
    - They predict running, cortical synchrony and delta power better than the thalamic firing rate does.

### The seven types

The profile columns are session means over the fit sample. The share column covers all labelled events.

| Type | Name | Spikes | First ISI | Silence before | Meets classic LTS criterion | Share of events |
|---|---|---|---|---|---|---|
| T0 | sparse tonic doublet | 2 | 3.3 ms | 24 ms | 9% | 33% |
| T1 | high-rate tonic doublet | 2 | 3.7 ms | 12 ms | 0.1% | 34% |
| T2 | post-silence doublet | 2 | 3.4 ms | 235 ms | 58% | 9.5% |
| T3 | decelerating burst, short silence | ≥3 | 2.7 ms | 24 ms | 20% | 11% |
| T4 | high-rate tonic run | ≥3 | 4.0 ms | 11 ms | 1% | 8.3% |
| T5 | post-silence LTS burst | ≥3 | 3.1 ms | 389 ms | 73% | 2.4% |
| T6 | sparse multi-spike event | ≥3 | 3.6 ms | 21 ms | 10% | 1.9% |

## Data

Git holds everything needed to read the results and redraw most figures. Rerunning the analysis needs the raw VBN files:

| Data | Size | Needed for | Where it is listed |
|---|---|---|---|
| VBN project metadata (`units.csv`, `ecephys_sessions.csv`, manifest v0.5.0) | 0.7 GB | session selection | fetched by `VisualBehaviorNeuropixelsProjectCache`; see [`../../DATASETS.md`](../../DATASETS.md) |
| 75 session NWB files | 220 GB | both runs | [`droplet/download.txt`](droplet/download.txt), with BLAKE2b hashes in [`droplet/hashes.json`](droplet/hashes.json) |
| 62 probe LFP NWB files, one per unflagged session | 274 GB | follow-up LFP and ripple analyses only | [`droplet/lfp_probes.json`](droplet/lfp_probes.json) |

All files are public in the Allen S3 bucket `visual-behavior-neuropixels-data` (region us-west-2). No account is needed.

[`results/sessions_selected.csv`](results/sessions_selected.csv) lists the 75 sessions: for each mouse, the session with the most QC thalamic units. Its column `thalamus_histology_flag` marks the 13 sessions left out of the statistics.

Peak disk use stays far below these totals:

- `code/extract.py` checks each NWB against its hash and writes a compact per-session cache, then deletes the NWB. The cache holds units, spike times and amplitudes, stimuli, trials, licks, rewards, running and eye tracking. Its default location is `/data/vbn/compact`; set `VBN_COMPACT` to change it.
- `droplet/lfp_stage.sh` downloads LFP files 12 at a time and keeps three channels per session.

Some outputs are not in git. They stay in the local, ignored `droplet_work/` folder (1.3 GB):

- `bursts_table.parquet`: 22.8 M bursts with type, features and behaviour. Plain tonic doublets are thinned to 10%, with `weight = 10`. `fig_atlas_table.py` and `make_label_sample.py` need this table.
- Per-session probe outputs. `fig_atlas_probe.py` uses them to choose the example session for the snapshot and at-a-glance figures.

## Reproduce

Both runs used one DigitalOcean droplet with 8 vCPU, 16 GB RAM, 16 GB swap and a 309 GB disk. `droplet/setup_envs.sh` builds two Python environments:

- **allensdk** (Python 3.11, allensdk 2.16.2, lock in `droplet/allensdk_env/`): NWB extraction only.
- **analysis** (Python 3.12 with numpy, scipy, pandas, scikit-learn, statsmodels, CPU torch, igraph, leidenalg and h5py): everything else.

Scripts read these environment variables:

| Variable | Sets | Default |
|---|---|---|
| `VBN_COMPACT` | compact cache | `/data/vbn/compact` |
| `BURST_WORK` | intermediate files | `work/` in this folder |
| `BURST_RESULTS` | outputs | `results/` |
| `N_PROC` | worker processes | varies by script |
| `TIMING_LOG` | timing records | `timings.jsonl` |

Every stage appends a timing record to the log. Run commands from this folder.

**Run 1: detection, types, behaviour.** `droplet/pipeline.sh` chains the first stages. The droplet agent ran the rest in this order:

```bash
python code/select_sessions.py <vbn_metadata_dir> <manifest.json>    # laptop, metadata only
aria2c -i droplet/download.txt -j 6 -x 8                             # target dirs are /data/vbn/nwb/<sid>
python code/extract_pool.py /data/vbn/nwb $VBN_COMPACT droplet/hashes.json 2   # allensdk env
python code/extract_pool.py /data/vbn/nwb $VBN_COMPACT droplet/hashes.json 1   # sessions too large to share memory
python code/detect.py --all            # return maps, thresholds, events
python code/detect_checks.py           # counts, QC vs fail, amplitude decrement
python code/cluster.py                 # sample, fit, stability, consensus
python code/synthetic.py && python code/synthetic.py real
python code/label_events.py            # type for every event, then the per-burst table
python code/behaviour.py && python code/summaries.py
python code/figures.py && python code/runtimes.py && python code/report.py
```

**Follow-up: bursts as a probe.** The first droplet's fitted labeller was deleted with that droplet. `make_label_sample.py` and `relabel.py` rebuild it from the per-burst table.

```bash
python code/make_label_sample.py droplet_work/bursts_table.parquet input/label_sample.parquet   # laptop
STAGES="setup download_extract" bash droplet/pipeline_probe.sh   # all regions (ALL_SPIKE_GROUPS=1)
bash droplet/run_probe_all.sh          # events + relabel alongside LFP, then probe.py and summarize_probe.py
python code/probe_fix.py && python code/summarize_probe.py && python code/ripples_rest.py
python code/fig_atlas_table.py droplet_work/bursts_table.parquet   # laptop
python code/fig_atlas_probe.py && python code/atlas_report.py
```

The `droplet/*.sh` scripts expect this folder at `/root/work/thalamic_bursts` for run 1 and `/root/work/probe` for the follow-up. With 16 GB of RAM, use at most 3 workers (`N_PROC=3`): detection with 5 workers ran out of memory.

## Layout

| Path | Contents |
|---|---|
| `code/` | Pipeline scripts, as listed above. `session.py`, `regions.py`, `features.py`, `style.py`, `atlas_style.py` and `timing.py` are shared modules. `report_text.py`, `report_sections.py` and `atlas_text.py` hold the narrative of the two reports. |
| `droplet/` | Cloud-init, environment setup, pipeline scripts, download lists and hashes, and the LFP probe and channel tables. `droplet_log.json` and `droplet2_log.json` record each droplet's creation, deletion and cost. `agent_brief.md` is the brief the run-1 agent worked from. |
| `timings.jsonl`, `timings_probe.jsonl` | Per-stage timing records for run 1 and the follow-up. |

## Run time and cost

- **Run 1.** The droplet ran 5.04 h, for $0.72. The analysis took 2 h 40 min of wall-clock time; the longest stages were Leiden clustering (58 min), download and extraction (47 min) and labelling 52 M events (38 min).
- **Follow-up.** The droplet ran 8.92 h, for $1.27, of which about 5 h was idle. The main stages were download and extraction (53 min), LFP (34 min) and the probe analyses (73 min).

Both reports have a per-stage table under "Run times".

## Limitations

- The seven types are reproducible partitions of a continuum, not discrete classes. The consensus gives 2 types at its longest-lived cut and 7 by majority vote.
- Thresholds differ between regions, so raw counts are not strictly comparable across regions.
- Spike sorting and QC under-represent the burstiest units and the late, smaller spikes of bursts.
- The follow-up labeller agrees with the original labels on 94.5% of events, but only 74% for T6.
- The cortical LFP channel lies in higher visual areas, not V1.
- Ripple results, which use rest periods only, are tentative.
