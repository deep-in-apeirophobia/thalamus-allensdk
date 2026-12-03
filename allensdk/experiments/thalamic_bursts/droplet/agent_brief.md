# Thalamic burst types in Visual Behavior Neuropixels: brief for the droplet agent

> Kept for provenance: this is the brief the autonomous agent on the first droplet worked from (run 1, 2026-12-01).
> Paths such as `/root/work/...` and `/data/vbn/...` are on that droplet. For how to use this experiment, see `../README.md`.

You run on a temporary DigitalOcean droplet (`thalamic-bursts`, 8 vCPU, 16 GB RAM, 309 GB disk).
The droplet bills by the hour against a $5 budget and is deleted from Atrin's laptop when the work is done. Work autonomously. Nobody will answer
questions; make sensible choices, record them in the report, and keep going.

## Research objective (Atrin's words, condensed)

1. Detect bursts in the thalamus in the Allen data. This is the first step.
2. Categorise the bursts with several methods (KNN, k-means, neural-network based, and others).
3. Record the mouse's behaviour during the bursts.
4. Record the running time of every stage of the experiment.

Atrin is a student in mathematical neuroscience. An earlier note says detection alone is not
enough: they want burst *types*. That means how a burst starts and ends (the likely mechanism),
how many spikes it has, its intraburst ISIs and how they progress, pre- and post-burst silence,
inter-burst intervals, and synchrony across units. Earlier work (pupil_pathways) found that LGd and
LP bursts are followed by 5 to 10 times more cortical coupling than tonic spikes, and that bursts
are rarer during running (LGd burst-spike fraction is about 2% running and 4% stationary). The mice
run about 86% of the time. VBN has no monosynaptic pairs, so make no monosynaptic claims.

## Memory and long jobs (read first)

- Your agent process runs inside T3's agent cgroup, which is capped at 12.6 GB. A previous run of
  this task was killed when `detect.py` ran with 5 workers inside that cgroup. Run every heavy
  computation as its own system unit, outside the agent cgroup:

  ```bash
  systemd-run --unit=<name> --collect -p MemoryMax=10G --working-directory=/root/work/thalamic_bursts \
    --setenv=TIMING_LOG=/root/work/thalamic_bursts/timings.jsonl --setenv=OMP_NUM_THREADS=2 \
    /bin/bash -c "/root/envs/analysis/bin/python code/<script>.py > logs/<name>.log 2>&1"
  ```

  - Follow it with `systemctl is-active <name>`, `systemctl status <name>` and the log file.
  - Keep Python commands run directly in your shell under about 2 GB.
- 16 GB of swap is now enabled. Still, never load all events at once: there are about 50 M rows.
  Read each session with selected columns, sample it, then concatenate.
- **State when this run starts:**
  - Return maps and thresholds are done. `results/thresholds.json` gives LGd 3.7 ms, LP 4.5 ms,
    MG 4 ms (fallback: no clear peak), post_thal 6.3 ms and other_thal 5.2 ms.
  - Events are done for 48 sessions.
  - The other 27 run in unit `burst-detect`, with `SKIP_EXISTING=1` and the log in
    `logs/detect_events.log`. Wait until all 75 `work/occupancy/*.parquet` exist.
  - The killed run left `code/detect_checks.py` and `code/style.py` uncommitted, and fixed an
    empty-window bug in `detect.py`. Review them and reuse what is sound.

## What is already done

- `../../COMMON_BRIEF.md` (copied to `reference/` on the droplet) is the house style for these experiments: report structure,
  statistics, figure rules and region colours. Read it fully before writing figures or the report.
  Ignore its compute section; this droplet is yours alone.
- Data: 75 VBN sessions, one per mouse (the session with the most QC thalamic units), are in
  `/data/vbn/compact/<sid>/`. Two large sessions were OOM-killed in the first pass and re-extracted
  one at a time; check that all 75 have `meta.json`. Session table:
  `results/sessions_selected.csv`, with 13 sessions where `thalamus_histology_flag` is set.
  Report thalamic results without them, and say whether including them changes anything.
  Never modify `/data/vbn`.
- Envs:
  - `/root/envs/analysis/bin/python`: Python 3.12, numpy, pandas, scikit-learn 1.9, torch CPU,
    igraph and leidenalg, statsmodels, matplotlib.
  - `/root/envs/allensdk/.venv/bin/python`: extraction only.
- Code in `code/`, all piloted on 2 sessions:
  - `session.py`: loader. It also builds behaviour covariates at arbitrary times: running speed,
    pupil z and its derivative, saccades, licks, rewards, block, stimulus trigger and trial outcome.
  - `detect.py`: return maps, then per-region thresholds, then candidate events and occupancy.
    - The intraburst ISI threshold per region uses the half-height rule on the per-ms density of
      ISIs that follow ≥100 ms of silence. On the pilot this gave LGd 5.7 ms, LP 6.0 ms and MG
      4.5 ms; post_thal and other_thal had no clear peak and fell back to 4 ms.
    - Candidate events are runs of ≥2 spikes with every ISI ≤ the threshold. Pre-silence is not
      required; it is a feature. `lts_classic` marks the Lu et al. 1992 criterion (≥100 ms silence,
      first ISI ≤4 ms).
    - Each event carries intrinsic features (n_spikes, isi_1..8, isi_log_slope, pre/post silence,
      relative amplitudes amp_1..9, rate before/after, prev/next event interval), synchrony
      (sync_group, sync_group_frac, sync_thal) and behaviour columns.
    - The pilot found about 0.4 to 1 M QC events per session, mostly doublets. Each events parquet
      is about 150 to 220 MB.
  - `timing.py` has `log_timing(stage, **extra)`, which appends to `timings.jsonl`.
    `droplet/pipeline.sh` runs the stages and times them.
- `pilot/` holds the two-session pilot outputs. You may delete it.

## Your tasks

1. **Detection on all 75 sessions.** Run
   `TIMING_LOG=$PWD/timings.jsonl N_PROC=5 /root/envs/analysis/bin/python code/detect.py --all`.
   Watch memory (`free -g`) and lower N_PROC if workers die.
   - Check `results/thresholds.json` against the return maps. Make a return-map figure per region
     and an ISI-density figure that marks the threshold.
   - Sanity-check the counts per region.
   - Compare burst rates and LTS fractions between QC-passing and failing units, to test whether QC
     removes the burstiest units.
   - Look at amplitude decrement across burst spikes. A late-spike amplitude near the unit's
     detection floor suggests sorting losses late in bursts.
2. **Categorisation (`code/cluster.py`).**
   - **Features.** Cluster on *intrinsic* spike-train features only: log n_spikes, log ISI_1,
     log mean ISI, ISI progression (log last/first, log slope), log pre-silence, log post-silence,
     amplitude decrement, log inter-event interval, prior rate and synchrony. Choose and justify the
     set. Keep behaviour and stimulus columns out of the clustering; use them afterwards for
     association, so the categories are not circular.
   - **Sample.** Use QC units, valid times (`invalid == False`, block not `between`) and uncensored
     events. Fit on a sample stratified by session × region so that no mouse dominates.
   - **Methods.** Run at least:
     - k-means: choose k by silhouette, inertia and stability;
     - Gaussian mixture: BIC;
     - kNN-graph community detection (Leiden; this is the "KNN" method);
     - HDBSCAN;
     - a neural-network method: an autoencoder on the masked ISI and amplitude sequence plus
       silences, then clustering in the latent space (DEC-style refinement is optional).
   - **kNN classifier, two uses.** (a) Propagate labels from the fit sample to all events.
     (b) Test reproducibility across mice: cluster two disjoint halves of the mice separately,
     train kNN on half A, predict half B, and compare with B's own clustering (ARI).
   - **Evaluation.** Bootstrap stability over mice, a cross-method ARI/NMI matrix, and the
     relation of each cluster to `lts_classic`.
   - **Synthetic check.** Run a synthetic-train validation with known burst types (LTS-like
     post-silence decelerating bursts, tonic high-rate doublets, and so on). It should show whether
     the detector and each method recover known types.
   - **Taxonomy.** Settle on a final taxonomy by agreement across methods, not by one method.
     Describe each type mechanistically: start (after silence or out of tonic firing),
     ISI progression, end, spike count, synchrony and amplitude decrement.
3. **Behaviour during bursts.**
   - **Per-burst table.** Save a per-burst table with behaviour for QC units. If the full table is
     too large to bring back (over about 1.5 GB as zstd parquet), keep every event that is not a
     plain tonic doublet plus a 10% random sample of the rest, and say so.
   - **Rates per state.** For each type × region, compute rates per unit-second in each state from
     the occupancy bins:
     - running vs stationary;
     - pupil tertiles, within stationary and within running;
     - block: active, passive, spontaneous, gabor, flashes;
     - stimulus trigger: onset, offset, change, omission, spontaneous;
     - engagement (`rewards_last_2min`);
     - peri-saccade and peri-lick rates;
     - trial outcome where meaningful.
   - **Statistics.** Sessions or mice are the replication unit. Give bootstrap CIs, and use paired
     tests with FDR. Correlation is not causation.
4. **Figures, report and results.**
   - Put `report.html` (self-contained, under 8 MB, inline PNG or SVG) at the top of this folder.
   - Put the scripts in `code/`, figures in `figs/`, and the small tables behind every figure in
     `results/`.
   - Follow COMMON_BRIEF's structure: summary, one section per question, Methods, Limitations.
   - Add a **Run times** section with a table of wall-clock times per stage, built from
     `timings.jsonl`: setup, download and extract, detection, clustering per method, figures. The
     droplet was created at 2026-12-01T17:38:24Z, an s-8vcpu-16gb at $0.14286/h. Give elapsed
     droplet time and cost so far.
   - Register: formal, compact, plain. No hype, no second person. A summary of 3 to 6 sentences.
     Aim for half the length you would naturally write.
   - Render every figure and look at it before embedding.
5. **Finish.** Write `DONE.md` with:
   - the main findings, with numbers;
   - the file list;
   - caveats;
   - anything you could not do;
   - total wall-clock time.

   Then stop. Do not delete or power off the droplet, and do not run `doctl`; the laptop pulls
   the results and deletes it.

## Budget and time

Aim to finish within about 6 hours of starting. If something is slow, subsample and say so,
rather than letting the droplet run for a day. Use `nice` and leave 1 to 2 GB of RAM free. Keep
the T3 server (`t3code` user service) running; it is how Atrin watches this work.
