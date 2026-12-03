#!/bin/bash
# cloud-init user data for the thalamic burst droplet
exec > /var/log/thalamic_bursts_init.log 2>&1
set -x
date -u +%FT%TZ > /root/cloud_init_started
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y aria2 python3-venv git build-essential jq htop tmux unzip
curl -LsSf https://astral.sh/uv/install.sh | env HOME=/root sh
curl -fsSL https://tailscale.com/install.sh | sh
curl -fsSL https://deb.nodesource.com/setup_22.x | bash -
apt-get install -y nodejs
mkdir -p /data/vbn/nwb /data/vbn/compact /root/work
date -u +%FT%TZ > /root/cloud_init_done
