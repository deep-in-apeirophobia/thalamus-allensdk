#!/bin/bash
# Build the two Python environments on the droplet. Logged by run_stage in pipeline.sh.
set -euo pipefail
export PATH=/root/.local/bin:$PATH
mkdir -p /root/envs
# 1. allensdk 2.16.2 (Python 3.11, numpy 1.23) for NWB extraction; same lock as the earlier VBN runs
cp -r "$(dirname "$(readlink -f "$0")")/allensdk_env" /root/envs/allensdk
cd /root/envs/allensdk && uv sync --python 3.11
# 2. analysis environment: current numpy/scipy/sklearn, CPU torch, igraph/leiden for kNN graphs
cd /root/envs && uv venv --python 3.12 analysis
uv pip install --python /root/envs/analysis/bin/python numpy scipy pandas pyarrow scikit-learn \
    statsmodels matplotlib python-igraph leidenalg h5py
uv pip install --python /root/envs/analysis/bin/python torch --index-url https://download.pytorch.org/whl/cpu
/root/envs/analysis/bin/python -c "import torch, sklearn, igraph, leidenalg; print('analysis env ok', torch.__version__, sklearn.__version__)"
/root/envs/allensdk/.venv/bin/python -c "import allensdk, h5py; print('allensdk env ok', allensdk.__version__)"
