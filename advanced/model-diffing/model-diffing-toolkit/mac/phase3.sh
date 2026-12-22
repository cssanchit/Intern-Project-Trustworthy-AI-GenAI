#!/usr/bin/env bash
set -euo pipefail
C=../mac
python -u "$C/metal_forward.py" parent generate
python -u "$C/metal_forward.py" tuned generate
python -u "$C/score_mac.py" trace
