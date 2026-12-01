"""Inline figures into html_src/deck.html and write ../thalamus_experiments.html.

Figure references in the source look like src="@lick_timing/figs/fig2.png" and are
resolved relative to allensdk/experiments/.
"""
import base64
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent.parent
OUT = HERE.parent / "thalamus_experiments.html"


def inline(match):
    path = EXPERIMENTS / match.group(1)
    data = base64.b64encode(path.read_bytes()).decode()
    return f'src="data:image/png;base64,{data}"'


source = (HERE / "deck.html").read_text()
html = re.sub(r'src="@([^"]+)"', inline, source)
OUT.write_text(html)
print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
