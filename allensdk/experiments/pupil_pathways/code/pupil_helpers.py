"""Pupil and timeline helpers borrowed from the pupil_thalamus experiment.

Both experiments must clean the pupil trace and bin the session the same way, so this module
loads pupil_thalamus/code/analyze.py and re-exports what pupil_pathways uses instead of
keeping a second copy.
"""

import importlib.util
import os
import sys
import types
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[2]

# vbn_cache lives in /root/allen on the droplet and in allensdk/scripts locally. os.path.isdir is
# False for a directory this user cannot read.
for path in ["/root/allen", str(EXPERIMENTS.parent / "scripts")]:
    if os.path.isdir(path) and path not in sys.path:
        sys.path.append(path)
try:
    import vbn_cache  # noqa: F401
except (FileNotFoundError, ImportError):
    # No VBN cache on this machine (local tests): only the pure functions below are needed.
    stub = types.ModuleType("vbn_cache")
    stub.load_session = None
    sys.modules["vbn_cache"] = stub

_spec = importlib.util.spec_from_file_location(
    "pupil_thalamus_analyze", EXPERIMENTS / "pupil_thalamus" / "code" / "analyze.py"
)
_pupil_thalamus = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pupil_thalamus)

preprocess_pupil = _pupil_thalamus.preprocess_pupil
bin_means = _pupil_thalamus.bin_means
binned_speed = _pupil_thalamus.binned_speed
overlaps_invalid = _pupil_thalamus.overlaps_invalid
block_table = _pupil_thalamus.block_table
block_of_bin = _pupil_thalamus.block_of_bin
burst_spikes = _pupil_thalamus.burst_spikes
STATIONARY_SPEED = _pupil_thalamus.STATIONARY_SPEED  # cm/s
MIN_SHIFT_BINS = _pupil_thalamus.MIN_SHIFT_BINS  # s
