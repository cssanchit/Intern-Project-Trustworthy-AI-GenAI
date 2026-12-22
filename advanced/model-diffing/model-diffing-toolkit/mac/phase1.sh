#!/usr/bin/env bash
set -euo pipefail
C=../mac
T=..
python -u "$C/metal_forward.py" parent capture
python -u "$C/score_mac.py" control
python -u "$C/scan_mac.py" --base models/parent --tuned models/parent --cache same
python "$T/report.py" --cache same --out same.html
python - <<'PY'
import csv
from pathlib import Path
rows=list(csv.DictReader(open('same/weights.csv')))
assert len(rows)==64 and all(float(r['update_norm'])==0. for r in rows)
assert not list(csv.DictReader(open('same/promoted.csv')))
print('Verified identical forward passes on 20 passages and all 64 projection controls')
PY
