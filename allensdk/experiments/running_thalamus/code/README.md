# Running speed and thalamic firing

The analysis reads the compact VBN cache without modifying it. Run on the specified droplet with its existing Python environment. Numerical libraries use two threads, and only one session is loaded at a time. No outputs from the pupil or lick experiments are used.

From a fresh working directory containing `code/`:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /root/allen/.venv/bin/python code/analyze.py --out raw_results
/root/allen/.venv/bin/python code/transition_speed.py --out raw_results/transition_speed.csv
/root/allen/.venv/bin/python code/report.py --raw raw_results --out deliverables
```

The full analysis requires `/data/vbn/pipeline.done` and binds the final 16-session selection. For development, `analyze.py --session SESSION_ID --out raw_results` can run before readiness. A full fresh run provides the exact seeded null draws; resuming after some sessions have completed changes the remaining pseudorandom sequence. `analyze.py` skips sessions with a done marker, so remove only those generated markers if intentionally recomputing. Keep raw results outside `/data/vbn`.

`vbn_cache.py` is a preserved copy of the supplied loader. The scripts prefer the installed `/root/allen/vbn_cache.py`; the bundled copy is also importable if that directory is absent. No Allen SDK dataset download is required for analysis when the compact cache exists.

The local `results/` folder contains compact session-level data and summary tables, rather than raw spikes or all unit-image observations. Figure PNGs are inspection copies of the images embedded in the self-contained report. The report is below 8 MB. `validate_report.py` checks the delivered HTML, figures and sample tables using the Python standard library.

Important choices:

- Primary neural comparisons use the same 13 sessions after excluding the three thalamic histology flags, across every region. Running descriptions use all 16 sessions.
- Speed means forward wheel speed, with negative samples set to zero. The sample audit retains the original negative-value fractions and extrema.
- Active and passive are the natural-image blocks. Gabor mapping and full-field flashes are excluded. Both gray blocks enter behavioral summaries, weighted by valid seconds; only the longer gray block supports neural coupling.
- Nulls use 999 circular shifts within retained seconds of each block, at least 30 s from zero. FDR is within session/block, across the nine analyzed groups. Missing-data gaps are compressed.
- Bootstrap CIs resample mice, retaining their sessions, and compute equal-session means. Units are not independent replicates.
- Onset latency is a descriptive 10% population-change threshold sustained for 300 ms. It is relative to the wheel threshold, not the beginning of all movement. Some offset latencies cannot be estimated reliably.
- Visual gain compares baseline-subtracted 30–250 ms natural-image responses across matched unit-image identities. Cross-validation holds out units. Slopes remain vulnerable to errors in the stationary response estimates and different behavioral histories.
