#!/usr/bin/env python3
"""Open the delivered report in headless Firefox and capture its first viewport."""
from pathlib import Path
import subprocess,tempfile
root=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='firefox-check.',dir=root/'code') as profile:
 subprocess.run(['firefox','--headless','--no-remote','--profile',profile,'--screenshot',str(root/'results/browser_check.png'),'--window-size','1400,1200',(root/'report.html').as_uri()],check=True)
print('PASS: Firefox opened the self-contained report and wrote browser_check.png')
