#!/bin/bash
# Full droplet pipeline. Every stage is timed into $TIMING_LOG (JSON lines).
# Run detached:  setsid -f bash pipeline.sh > /root/work/thalamic_bursts/pipeline.log 2>&1 < /dev/null
set -uo pipefail
W=/root/work/thalamic_bursts
export TIMING_LOG=$W/timings.jsonl OMP_NUM_THREADS=2 PATH=/root/.local/bin:$PATH
ALLEN=/root/envs/allensdk/.venv/bin/python
PY=/root/envs/analysis/bin/python
STAGES=${STAGES:-"setup download_extract detect cluster figures"}

run_stage() {  # run_stage <name> <command...>
  local name=$1; shift
  local start=$(date -u +%FT%TZ) t0=$(date +%s)
  echo "=== $name start $start"
  "$@"; local rc=$?
  local end=$(date -u +%FT%TZ) t1=$(date +%s)
  printf '{"stage": "%s", "start": "%s", "end": "%s", "seconds": %d, "host": "%s", "status": "%s", "level": "pipeline"}\n' \
    "$name" "$start" "$end" $((t1 - t0)) "$(hostname)" "$([ $rc = 0 ] && echo ok || echo error)" >> $TIMING_LOG
  echo "=== $name end $end rc=$rc"
  return $rc
}

download() {
  aria2c -i $W/droplet/download.txt -j 6 -x 8 -s 8 --auto-file-renaming=false --allow-overwrite=false \
    --summary-interval=60 --console-log-level=warn > $W/logs/aria2c.log 2>&1
}

extract_loop() {  # extract each session as soon as its download finishes, 3 workers
  local n=$(jq length $W/droplet/hashes.json)
  while true; do
    $ALLEN $W/code/extract_pool.py /data/vbn/nwb /data/vbn/compact $W/droplet/hashes.json 3 >> $W/logs/extract.log 2>&1
    local done=$(ls /data/vbn/compact/*/meta.json 2>/dev/null | wc -l)
    if ! pgrep -x aria2c > /dev/null; then
      $ALLEN $W/code/extract_pool.py /data/vbn/nwb /data/vbn/compact $W/droplet/hashes.json 3 >> $W/logs/extract.log 2>&1
      break
    fi
    sleep 30
  done
}

download_extract() { download & local dl=$!; sleep 60; extract_loop; wait $dl; }

mkdir -p $W/logs
for s in $STAGES; do
  case $s in
    setup) run_stage setup bash $W/droplet/setup_envs.sh > $W/logs/setup.log 2>&1 || exit 1 ;;
    download_extract) run_stage download_extract download_extract || exit 1 ;;
    detect) run_stage detect $PY $W/code/detect.py --all > $W/logs/detect.log 2>&1 || exit 1 ;;
    cluster) run_stage cluster $PY $W/code/cluster.py > $W/logs/cluster.log 2>&1 || exit 1 ;;
    figures) run_stage figures $PY $W/code/figures.py > $W/logs/figures.log 2>&1 || exit 1 ;;
  esac
done
echo PIPELINE_DONE $(date -u +%FT%TZ) > $W/pipeline.done
