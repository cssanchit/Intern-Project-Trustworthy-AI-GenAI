#!/usr/bin/env bash
set -euo pipefail
C=../mac
T=..
python -u "$C/metal_forward.py" tuned capture
python -u "$C/score_mac.py" pair
python -u "$C/scan_mac.py" --base models/parent --tuned models/tuned --cache cache
python -u "$C/rescore.py"
python "$T/report.py" --cache cache --out baseline.html
