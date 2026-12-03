#!/bin/bash
# Remaining follow-up stages. Detection + relabelling (CPU) run alongside the LFP downloads (network),
# then the probe analyses and the summary. Launched as one systemd unit:
#   systemd-run --unit=probe-all --collect -p MemoryMax=14G /bin/bash /root/work/probe/droplet/run_probe_all.sh
W=/root/work/probe
cd $W
STAGES="events relabel" bash droplet/pipeline_probe.sh > $W/run_a.log 2>&1 &
A=$!
STAGES="lfp" bash droplet/pipeline_probe.sh > $W/run_b.log 2>&1 &
B=$!
wait $A; wait $B
STAGES="probe summarize" bash droplet/pipeline_probe.sh > $W/run_c.log 2>&1
echo ALL_DONE $(date -u +%FT%TZ) >> $W/stages.done
