#!/bin/bash
# Download, extract and delete the 62 LFP files in batches of 12 (disk stays under ~60 GB).
set -uo pipefail
W=/root/work/probe; D=/data/vbn/lfp; PY=/root/envs/analysis/bin/python
mkdir -p $D
$PY - > $W/droplet/lfp_batches.txt <<PYEOF
import json
p=json.load(open("$W/droplet/lfp_probes.json"))
for i in range(0,len(p),12):
    print(" ".join(f"{q['session']}|{q['probe']}|{q['url']}" for q in p[i:i+12]))
PYEOF
while read -r line; do
  : > $W/droplet/lfp_batch.aria
  sids=()
  for item in $line; do
    IFS='|' read -r sid probe url <<< "$item"
    [ -f $W/work/lfp/$sid.npz ] && continue
    sids+=($sid)
    printf '%s\n  dir=%s\n  out=%s_%s.nwb\n' "$url" "$D" "$sid" "$probe" >> $W/droplet/lfp_batch.aria
  done
  [ ${#sids[@]} = 0 ] && continue
  aria2c -i $W/droplet/lfp_batch.aria -j 6 -x 8 -s 8 --auto-file-renaming=false --console-log-level=warn --summary-interval=0
  $PY $W/code/lfp.py $D 3 "${sids[@]}"
done < $W/droplet/lfp_batches.txt
