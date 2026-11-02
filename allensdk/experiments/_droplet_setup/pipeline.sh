#!/bin/bash
while pgrep -x aria2c >/dev/null; do sleep 10; done
cd /root/allen
.venv/bin/python /root/allen/finalize.py > /data/vbn/verify.log 2>&1
rm -rf /data/vbn/compact/1043752325
ids=($(ls /data/vbn/sessions))
a=(); b=()
for k in "${!ids[@]}"; do if (( k % 2 )); then b+=(${ids[$k]}); else a+=(${ids[$k]}); fi; done
.venv/bin/python vbn_extract.py /data/vbn/sessions /data/vbn/compact "${a[@]}" > /data/vbn/extract_a.log 2>&1 &
.venv/bin/python vbn_extract.py /data/vbn/sessions /data/vbn/compact "${b[@]}" > /data/vbn/extract_b.log 2>&1 &
wait
.venv/bin/python /root/allen/build_table.py > /data/vbn/table.log 2>&1
echo PIPELINE_DONE > /data/vbn/pipeline.done
