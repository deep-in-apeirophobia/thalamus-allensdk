"""Redraw every figure from the saved tables (timed as the 'figures' stage).

    python figures.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_behaviour  # noqa: E402
import fig_cluster  # noqa: E402
import fig_detect  # noqa: E402
from timing import log_timing  # noqa: E402

if __name__ == "__main__":
    with log_timing("figures"):
        fig_detect.main()
        fig_cluster.main()
        fig_behaviour.main()
