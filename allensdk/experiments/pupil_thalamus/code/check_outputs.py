"""Validate saved artifacts and emit an equivalent HTML for browser inspection."""
import re,base64,hashlib,json
from pathlib import Path
P=Path(__file__).resolve().parents[1];R=P/'results';s=(P/'report.html').read_text()
assert len(s.encode())<8_000_000
assert len(list(R.glob('audit_*.json')))==16
for prefix in ['coupling','lags','bursts','flashes']:assert len(list(R.glob(prefix+'_*.csv')))==16
assert len(re.findall('data:image/png;base64,',s))==7
assert not re.findall(r'<img[^>]+src="(?!data:)',s)
files={hashlib.sha256(p.read_bytes()).hexdigest():p for p in R.glob('0*.png')}
def equivalent(m):
 raw=base64.b64decode(m.group(1));p=files[hashlib.sha256(raw).hexdigest()];return str(p)
s=re.sub(r'data:image/png;base64,([A-Za-z0-9+/=]+)',equivalent,s)
# The compact browser tool embeds these exact local PNGs before loading the page.
print(s)
