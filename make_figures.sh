#!/usr/bin/env bash
# Rebuild every figure from data/ and check each against the published numbers (CPU only, ~1 min).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
for d in experiments/*/; do
  if [ -f "$d/make_figure.py" ]; then (cd "$d" && python make_figure.py > /dev/null && echo "ok   $d"); fi
done
(cd experiments/09_text_tags && python tally.py > /dev/null && echo "ok   experiments/09_text_tags/")
