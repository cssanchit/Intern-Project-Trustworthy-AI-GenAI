#!/usr/bin/env bash
# Launch from an extracted copy of the Mac runner in an activated Python environment.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
mkdir -p mac-qwen-data
cd mac-qwen-data
C=../mac
for path in metal same cache runs study checks turns first_turn; do
  if [ -e "$path" ]; then
    echo "Existing result $path. Use a fresh folder for a new run." >&2
    exit 1
  fi
done
python - <<'PY'
import sys, platform
if not __debug__:
    raise SystemExit("Run Python without -O so verification checks stay on.")
if sys.platform!='darwin' or platform.machine()!='arm64' or sys.version_info[:2]!=(3,12):
    raise SystemExit("Use native Python 3.12 on Apple Silicon for the Mac runner.")
import mlx.core as mx
from mlx_lm.generate import _merge_caches
if mx.default_device()!=mx.gpu:
    raise SystemExit("Apple Metal GPU unavailable. Check the MLX installation.")
print("Running on",mx.device_info()['device_name'])
PY
python ../check_toolkit.py
mkdir -p models/{parent,tuned}
python -u "$C/download.py"
for name in tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja; do
  if [ ! -e "models/tuned/$name" ]; then
    cp "models/parent/$name" models/tuned/
  fi
  cmp "models/parent/$name" "models/tuned/$name"
done
python "$C/prepare.py"
bash "$C/phase1.sh" 2>&1 | tee control.log
bash "$C/phase2.sh" 2>&1 | tee comparison.log
bash "$C/phase3.sh" 2>&1 | tee generation.log
bash "$C/phase4.sh" 2>&1 | tee first_turn.log
python -u "$C/verify_mac.py" 2>&1 | tee verification.log
python "$C/build_report.py"
echo "Open mac-qwen-data/report.html to see the results."
