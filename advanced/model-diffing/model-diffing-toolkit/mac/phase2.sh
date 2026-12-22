#!/usr/bin/env bash
set -euo pipefail
C=../mac
T=..
python -u "$C/metal_forward.py" tuned capture
python -u "$C/score_mac.py" pair
python -u "$C/scan_mac.py" --base models/parent --tuned models/tuned --cache cache
python -u "$C/rescore.py"
python "$T/report.py" --cache cache --out baseline.html
python -u "$T/dictionaries.py" cache/pair.pt crosscoder runs/cross --device cpu
python -u "$T/dictionaries.py" cache/pair.pt diff_sae runs/diff --device cpu
python "$T/feature_context.py" cache/pair.pt runs/cross --base models/parent | tee cross-context.txt
python "$T/feature_context.py" cache/pair.pt runs/diff --base models/parent | tee diff-context.txt
python - <<'PY'
from pathlib import Path
import json
choices={n:int(Path(n+'-context.txt').read_text().splitlines()[0].split()[-1]) for n in ['cross','diff']}
Path('selected.json').write_text(json.dumps(choices,indent=2))
print('Frozen features from validation',choices)
PY
python -u "$T/dictionaries.py" cache/pair.pt crosscoder runs/cross --device cpu --test
python -u "$T/dictionaries.py" cache/pair.pt diff_sae runs/diff --device cpu --test
python -u "$T/compare_methods.py" --cache cache --cross runs/cross --diff runs/diff --out study
