#!/usr/bin/env bash
set -euo pipefail
T=..
python -u "$T/dictionaries.py" cache/pair.pt crosscoder runs/cross --device cpu --test
python -u "$T/dictionaries.py" cache/pair.pt diff_sae runs/diff --device cpu --test
python -u "$T/compare_methods.py" --cache cache --cross runs/cross --diff runs/diff --out study
