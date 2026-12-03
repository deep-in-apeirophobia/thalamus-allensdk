"""Build report.html (self-contained: inline PNG figures, small tables) from figs/ and results/.

    python report.py

The narrative lives in report_text.py so that numbers can be checked against results/ before the
page is rebuilt.
"""

from __future__ import annotations

import base64
import html
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runtimes  # noqa: E402
from timing import log_timing  # noqa: E402

ROOT = HERE.parent
FIGS, RESULTS = ROOT / "figs", ROOT / "results"

CSS = """
:root { --fg:#1d1d1b; --muted:#5f5e5a; --rule:#dddcd6; --bg:#ffffff; --accent:#2a78d6; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.55 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
main { max-width: 1060px; margin: 0 auto; padding: 28px 16px 64px; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 20px; margin: 36px 0 8px; padding-top: 10px; border-top: 1px solid var(--rule); }
h3 { font-size: 16px; margin: 22px 0 6px; }
p, li { max-width: 860px; }
.meta { color: var(--muted); font-size: 13px; margin-bottom: 18px; }
.summary { background: #f5f7fa; border-left: 3px solid var(--accent); padding: 10px 16px; }
figure { margin: 14px 0 18px; }
figure img { max-width: 100%; height: auto; display: block; border: 1px solid #eeeeea; }
figcaption { color: var(--muted); font-size: 13px; margin-top: 4px; max-width: 900px; }
table { border-collapse: collapse; font-size: 13px; margin: 8px 0 16px; }
th, td { border-bottom: 1px solid var(--rule); padding: 3px 9px; text-align: right; }
th:first-child, td:first-child { text-align: left; }
th { background: #f6f6f3; font-weight: 600; }
.tablewrap { overflow-x: auto; max-width: 100%; }
code { font-size: 13px; background: #f3f3ef; padding: 0 3px; }
"""


def img(name: str, caption: str) -> str:
    p = FIGS / f"{name}.png"
    if not p.exists():
        return f"<p><em>Missing figure {name}.</em></p>"
    b64 = base64.b64encode(p.read_bytes()).decode()
    return (f'<figure><img alt="{html.escape(name)}" src="data:image/png;base64,{b64}">'
            f"<figcaption>{caption.replace(' < ', ' &lt; ')}</figcaption></figure>")


def table(df: pd.DataFrame, floatfmt="{:.3g}") -> str:
    def fmt(v):
        if isinstance(v, float):
            return floatfmt.format(v) if pd.notna(v) else ""
        return html.escape(str(v))
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = "".join("<tr>" + "".join(f"<td>{fmt(v)}</td>" for v in r) + "</tr>" for r in df.itertuples(index=False))
    return f'<div class="tablewrap"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'


def run_time_section() -> str:
    t, meta = runtimes.table()
    t = t.assign(wall=lambda d: (d.wall_s / 60).map(lambda x: f"{x:.1f}"),
                 worker=lambda d: (d.worker_s / 60).map(lambda x: f"{x:.1f}"))
    show = t[["stage", "wall", "worker", "records", "errors", "first_start", "last_end"]].rename(columns={
        "wall": "wall-clock (min)", "worker": "summed worker time (min)", "first_start": "start (UTC)",
        "last_end": "end (UTC)"})
    return show, meta


def main():
    import report_text as T
    with log_timing("report"):
        rt, meta = run_time_section()
        body = T.build(img=img, table=table, rt=rt, meta=meta)
        page = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
                f"<meta name='viewport' content='width=device-width, initial-scale=1'>"
                f"<title>Thalamic burst types</title><style>{CSS}</style></head><body><main>{body}</main></body></html>")
        out = ROOT / "report.html"
        out.write_text(page)
        print(f"report.html {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
