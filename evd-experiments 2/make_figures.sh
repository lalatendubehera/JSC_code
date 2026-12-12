#!/bin/sh
set -e
cd "$(dirname "$0")"
OUT=results
EXTRA=""
if [ "$1" = "--quick" ]; then OUT=results-quick; EXTRA="--quick"; fi
python3 run_experiments.py --exp all --out "$OUT" $EXTRA
python3 make_section8_figures.py --results "$OUT" --out "$OUT/section8_figures.tex"
echo "Figures and tables: $OUT/section8_figures.tex  (previews: $OUT/E*/preview.png)"
