"""Build atlas.html: the burst atlas and bursts as a probe of other brain activity (runs locally).

    python atlas_report.py

Self-contained (inline PNG). The narrative lives in atlas_text.py; run times come from
timings_probe.jsonl (the follow-up droplet's timing log) and droplet/droplet2_log.json.
"""

from __future__ import annotations

import base64
import html
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import atlas_text as T  # noqa: E402

ROOT = HERE.parent
FIGS = ROOT / "figs"

CSS = """
:root { --fg:#0b0b0b; --muted:#52514e; --rule:#e1e0d9; --bg:#ffffff; --accent:#2a78d6; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.55 system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
main { max-width: 1080px; margin: 0 auto; padding: 28px 16px 64px; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 20px; margin: 38px 0 8px; padding-top: 10px; border-top: 1px solid var(--rule); }
h3 { font-size: 16px; margin: 24px 0 6px; }
p, li { max-width: 880px; }
.meta { color: var(--muted); font-size: 13px; margin-bottom: 18px; }
.summary { background: #f5f7fa; border-left: 3px solid var(--accent); padding: 10px 16px; }
figure { margin: 14px 0 20px; }
figure img { max-width: 100%; height: auto; display: block; border: 1px solid #eeeeea; }
figcaption { color: var(--muted); font-size: 13px; margin-top: 4px; max-width: 920px; }
table { border-collapse: collapse; font-size: 13px; margin: 8px 0 16px; }
th, td { border-bottom: 1px solid var(--rule); padding: 4px 10px; text-align: left; font-variant-numeric: tabular-nums; }
th { color: var(--muted); font-weight: 600; }
code { font-size: 12.5px; background: #f3f3f0; padding: 1px 4px; border-radius: 3px; }
.key { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:4px; vertical-align:baseline; }
"""


def img(name: str, caption: str) -> str:
    p = FIGS / f"{name}.png"
    if not p.exists():
        return f"<p><em>Figure {html.escape(name)} missing.</em></p>"
    b64 = base64.b64encode(p.read_bytes()).decode()
    return (f'<figure><img alt="{html.escape(caption[:120])}" src="data:image/png;base64,{b64}">'
            f"<figcaption>{caption}</figcaption></figure>")


def table(df: pd.DataFrame) -> str:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r) + "</tr>"
                   for r in df.itertuples(index=False))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


STAGES = [("setup", "Setup (environments, swap)"), ("download_extract", "Download and extract 75 NWB files (all regions)"),
          ("events", "Burst detection (75 sessions)"), ("relabel", "Re-label 52 M events with the 7 types"),
          ("lfp", "Download and extract 62 LFP files"), ("probe", "Probe analyses (75 sessions)"),
          ("summarize", "Summary over sessions"),
          ("probe_fix", "Corrections: own-region firing, behaviour baseline (+ re-summary)"),
          ("ripples_rest", "Ripples at rest")]


def runtimes() -> tuple[pd.DataFrame, dict]:
    recs = [json.loads(x) for x in (ROOT / "timings_probe.jsonl").read_text().splitlines() if x.strip()]
    df = pd.DataFrame(recs)
    pipe = df[(df.get("level") == "pipeline")]
    rows = []
    for st, name in STAGES:
        g = pipe[pipe.stage == st]
        if len(g):
            r = g.iloc[-1]
            rows.append({"stage": name, "start (UTC)": r.start[11:16], "end (UTC)": r.end[11:16],
                         "wall-clock (min)": f"{r.seconds / 60:.1f}", "status": r.status})
    loc = df[df.host != df[df.get("level") == "pipeline"].host.iloc[0]] if len(pipe) else df.iloc[0:0]
    for _, r in loc.iterrows():
        rows.append({"stage": {"figures": "Figures (laptop)", "report": "Report (laptop)",
                               "pull_results": "Pull results to the laptop",
                               "teardown": "Teardown: droplet deleted"}.get(r.stage, r.stage),
                     "start (UTC)": str(r.start)[11:16], "end (UTC)": str(r.end)[11:16],
                     "wall-clock (min)": f"{float(r.seconds) / 60:.1f}", "status": r.status})
    log = json.loads((ROOT / "droplet" / "droplet2_log.json").read_text())
    c = datetime.fromisoformat(log["created_at"].replace("Z", "+00:00"))
    d = log.get("deleted_at")
    end = datetime.fromisoformat(d.replace("Z", "+00:00")) if d else datetime.now(c.tzinfo)
    hours = (end - c).total_seconds() / 3600
    meta = dict(created=log["created_at"], deleted=d, hours=hours, cost=hours * log["price_hourly_usd"])
    return pd.DataFrame(rows), meta


def main() -> None:
    rt, meta = runtimes()
    parts = [
        "<h1>Thalamic burst atlas, and bursts as a probe of other brain activity</h1>",
        f'<div class="meta">{T.META}</div>',
        T.summary(),
        T.part_a(img),
        T.part_b(img),
        T.methods(),
        T.limitations(),
        T.runtimes_html(table(rt), meta),
        T.files(),
    ]
    page = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width, initial-scale=1'><title>Thalamic burst atlas</title><style>{CSS}</style>"
            f"</head><body><main>{''.join(parts)}</main></body></html>")
    out = ROOT / "atlas.html"
    out.write_text(page)
    print(f"atlas.html {len(page) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
