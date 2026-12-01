"""Check the finished outputs, then print report.html with its images replaced by file paths.

Asserts that report.html is under 8 MB, embeds exactly seven PNG figures and links no external
image, and that every session has its audit file and four result tables. The printed HTML
swaps each embedded PNG for the path of the identical file in results/, which keeps it small
enough to load in a browser tool that inlines local images itself.
"""

import base64
import hashlib
import re
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"
N_SESSIONS = 16
N_FIGURES = 7
EMBEDDED_PNG = r"data:image/png;base64,([A-Za-z0-9+/=]+)"

html = (EXPERIMENT / "report.html").read_text()
assert len(html.encode()) < 8_000_000
assert len(list(RESULTS.glob("audit_*.json"))) == N_SESSIONS
for prefix in ["coupling", "lags", "bursts", "flashes"]:
    assert len(list(RESULTS.glob(f"{prefix}_*.csv"))) == N_SESSIONS, prefix
assert len(re.findall("data:image/png;base64,", html)) == N_FIGURES
assert not re.findall(r'<img[^>]+src="(?!data:)', html), "report links an external image"

figures = {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in RESULTS.glob("0*.png")}


def file_path(match):
    png = base64.b64decode(match.group(1))
    return str(figures[hashlib.sha256(png).hexdigest()])


print(re.sub(EMBEDDED_PNG, file_path, html))
