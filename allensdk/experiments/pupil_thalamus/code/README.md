# Pupil and thalamus analysis

Run in the Python environment specified in `../COMMON_BRIEF.md` on the droplet, with the supplied `/root/allen/vbn_cache.py` loader and read-only `/data/vbn` cache. Put this experiment at `/root/work/pupil_thalamus/`.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
/root/allen/.venv/bin/python code/analyze.py
cp /data/vbn/sessions_selected.csv results/
/root/allen/.venv/bin/python code/validate.py
/root/allen/.venv/bin/python code/report.py
```

`analyze.py` skips sessions with a completed audit JSON. Use `--force` to replace their analysis tables. `--flash-only` recalculates only flash models, using baseline-subtracted evoked rates, without altering coupling or burst tables. Run these modes sequentially to avoid concurrent writes. A fresh complete run needs only the four commands above.

The fixed random seeds control circular shifts and bootstrap CIs. Session-level estimates receive equal weight. Histology sensitivity and mouse-averaged sensitivity are separate tables. `validate.py` compares batched partial-correlation calculations with explicit least-squares residuals and checks display-corrected LGd response timing. `report.py` regenerates all seven PNG figures and embeds them into the self-contained report.

The report and all CSV/JSON/PNG results were copied back to the local experiment folder. No other experiment's outputs are used. Per-unit coupling files contain empirical two-sided p-values, BH q-values, sample sizes and raw/partial/stationary correlations for every context. Burst files contain both numerator and denominator counts. Lag files contain the complete ±10 s curves. Flash files contain pupil-tertile responses, running summaries and cross-validated gain-model errors.
