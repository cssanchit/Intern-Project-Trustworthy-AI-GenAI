#!/usr/bin/env bash
set -euo pipefail
C=../mac
# Confirm the actual assistant turn independently, with no batching or padding.
for side in parent tuned; do
  python -u "$C/metal_forward.py" "$side" generate --out turns --batch 1 --stop-at-turn
done
python -u "$C/score_mac.py" turns
