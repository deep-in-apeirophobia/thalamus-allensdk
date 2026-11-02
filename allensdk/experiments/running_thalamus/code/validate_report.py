#!/usr/bin/env python3
"""Standard-library delivery checks; run from any directory."""
import base64,csv,json,re
from pathlib import Path
root=Path(__file__).resolve().parents[1]
p=root/'report.html';text=p.read_text();assert p.stat().st_size<8_000_000
assert text.startswith('<!doctype html>') and '</html>' in text
images=re.findall(r'<img[^>]+src="([^"]+)"',text)
assert len(images)==8
for src in images:
 assert src.startswith('data:image/png;base64,')
 assert base64.b64decode(src.split(',',1)[1]).startswith(b'\x89PNG\r\n\x1a\n')
assert not re.search(r'(?:src|href)=["\']https?://',text)
s=json.loads((root/'results/analysis_summary.json').read_text())
assert s['n_sessions']==16 and s['n_mice']==15
assert s['primary_sessions']==13 and s['primary_mice']==12
assert s['all_sessions_completed']
with (root/'results/report_region_table.csv').open() as f:regions=list(csv.DictReader(f))
assert len(regions)==9 and sum(int(r['Units']) for r in regions)==s['qc_target_units_primary']
assert 'VAL/VM' in text and 'VPM/VPL' in text
print(f'PASS: self-contained HTML, {p.stat().st_size:,} bytes, 8 embedded PNGs, 16 sessions, 13 primary sessions, 9 regions.')
