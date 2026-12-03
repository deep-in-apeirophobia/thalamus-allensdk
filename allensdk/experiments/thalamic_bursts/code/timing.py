"""Wall-clock timing log for every pipeline stage.

Each record is one JSON line in $TIMING_LOG (default: timings.jsonl in the experiment folder):
{"stage": ..., "start": ISO-8601 UTC, "end": ..., "seconds": ..., "host": ..., **extra}
The shell pipeline writes records for whole stages; Python code writes per-session records.
"""

import json
import os
import socket
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

LOG = Path(os.environ.get("TIMING_LOG", Path(__file__).resolve().parent.parent / "timings.jsonl"))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def log_timing(stage: str, **extra):
    start, t0 = _now(), time.time()
    status = "ok"
    try:
        yield
    except BaseException:
        status = "error"
        raise
    finally:
        record = dict(stage=stage, start=start, end=_now(), seconds=round(time.time() - t0, 2),
                      host=socket.gethostname(), status=status, **extra)
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a") as f:
            f.write(json.dumps(record) + "\n")
