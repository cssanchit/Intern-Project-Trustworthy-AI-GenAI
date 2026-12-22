#!/usr/bin/env bash
# Launch from an extracted copy of the Mac runner in an activated Python environment.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
# With no argument, preserve the original single-command experiment.
stage=${1-all}
if [[ $# -gt 1 || ! "$stage" =~ ^(1|2|3|all)$ ]]; then
  echo "Usage: bash run_mac.sh [1|2|3|all]" >&2
  exit 2
fi
mkdir -p mac-qwen-data
cd mac-qwen-data
C=../mac

check_fresh() {
  for path in "$@"; do
    if [ -e "$path" ]; then
      echo "Existing result $path. Keep it and continue to the next milestone if this one finished." >&2
      echo "For a new run, use a fresh toolkit folder." >&2
      exit 1
    fi
  done
}

require_previous() {
  if [ ! -f "$1" ]; then
    echo "Complete milestone $2 first in this folder: bash run_mac.sh $2" >&2
    exit 1
  fi
}

case "$stage" in
  1|all) check_fresh metal same cache runs study checks turns first_turn ;;
  2) require_previous baseline.html 1; check_fresh runs study ;;
  3) require_previous selected.json 2; check_fresh study checks turns first_turn ;;
esac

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

if [[ "$stage" == 1 || "$stage" == all ]]; then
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
  echo "Milestone 1 complete. Compare mac-qwen-data/same.html and mac-qwen-data/baseline.html."
fi

if [[ "$stage" == 2 || "$stage" == all ]]; then
  bash "$C/fit_features.sh" 2>&1 | tee features.log
  echo "Milestone 2 complete. Read the examples in mac-qwen-data/cross-context.txt and diff-context.txt."
fi

if [[ "$stage" == 3 || "$stage" == all ]]; then
  bash "$C/test_features.sh" 2>&1 | tee test.log
  bash "$C/phase3.sh" 2>&1 | tee generation.log
  bash "$C/phase4.sh" 2>&1 | tee first_turn.log
  python -u "$C/verify_mac.py" 2>&1 | tee verification.log
  python "$C/build_report.py"
  echo "Open mac-qwen-data/report.html to see the results."
fi
