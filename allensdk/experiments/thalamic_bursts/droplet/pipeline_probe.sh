#!/bin/bash
# Follow-up droplet pipeline (bursts as a probe). Every stage is timed into $TIMING_LOG.
#   STAGES="setup download_extract" bash pipeline_probe.sh
set -uo pipefail
W=/root/work/probe
export TIMING_LOG=$W/timings.jsonl OMP_NUM_THREADS=2 PATH=/root/.local/bin:$PATH
export VBN_COMPACT=/data/vbn/compact BURST_WORK=$W/work BURST_RESULTS=$W/results ALL_SPIKE_GROUPS=1
ALLEN=/root/envs/allensdk/.venv/bin/python
PY=/root/envs/analysis/bin/python
run_stage() {
  local name=$1; shift
  local start=$(date -u +%FT%TZ) t0=$(date +%s)
  echo "=== $name start $start"
  "$@"; local rc=$?
  printf '{"stage": "%s", "start": "%s", "end": "%s", "seconds": %d, "host": "%s", "status": "%s", "level": "pipeline", "run": "probe"}\n' \
    "$name" "$start" "$(date -u +%FT%TZ)" $(( $(date +%s) - t0 )) "$(hostname)" "$([ $rc = 0 ] && echo ok || echo error)" >> $TIMING_LOG
  echo "=== $name end rc=$rc"; return $rc
}
setup() {
  [ -f /swapfile ] || { fallocate -l 16G /swapfile && chmod 600 /swapfile && mkswap -q /swapfile && swapon /swapfile; }
  bash $W/droplet/setup_envs.sh
}
download_extract() {
  aria2c -i $W/droplet/download.txt -j 6 -x 8 -s 8 --auto-file-renaming=false --allow-overwrite=false \
    --summary-interval=60 --console-log-level=warn > $W/logs/aria2c.log 2>&1 &
  local dl=$!; sleep 60
  while kill -0 $dl 2>/dev/null; do
    $ALLEN $W/code/extract_pool.py /data/vbn/nwb /data/vbn/compact $W/droplet/hashes.json 2 >> $W/logs/extract.log 2>&1
    sleep 20
  done
  $ALLEN $W/code/extract_pool.py /data/vbn/nwb /data/vbn/compact $W/droplet/hashes.json 2 >> $W/logs/extract.log 2>&1
  $ALLEN $W/code/extract_pool.py /data/vbn/nwb /data/vbn/compact $W/droplet/hashes.json 1 >> $W/logs/extract.log 2>&1  # OOM retries
}
mkdir -p $W/logs
for s in ${STAGES:-setup download_extract}; do
  case $s in
    setup) run_stage setup setup > $W/logs/setup.log 2>&1 || exit 1 ;;
    download_extract) run_stage download_extract download_extract || exit 1 ;;
    events) run_stage events env SKIP_EXISTING=1 N_PROC=3 $PY $W/code/detect.py --events > $W/logs/events.log 2>&1 || exit 1 ;;
    relabel) run_stage relabel env SKIP_EXISTING=1 $PY $W/code/relabel.py > $W/logs/relabel.log 2>&1 || exit 1 ;;
    lfp) run_stage lfp bash $W/droplet/lfp_stage.sh > $W/logs/lfp.log 2>&1 || exit 1 ;;
    probe) run_stage probe env N_PROC=3 SKIP_EXISTING=1 $PY $W/code/probe.py > $W/logs/probe.log 2>&1 || exit 1 ;;
    summarize) run_stage summarize $PY $W/code/summarize_probe.py > $W/logs/summarize.log 2>&1 || exit 1 ;;
  esac
done
echo "DONE ${STAGES:-}" $(date -u +%FT%TZ) >> $W/stages.done
