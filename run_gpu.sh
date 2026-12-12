#!/usr/bin/env bash
set -e
PY=${PYTHON:-$(command -v python3 || command -v python)}
cd "$(dirname "$0")"
export EVD_JOINT_BACKEND=cupy
export EVD_JOINT_BLOCK=${EVD_JOINT_BLOCK:-2097152}
export EVD_JOINT_GPU_MIN=${EVD_JOINT_GPU_MIN:-4e6}
NGPU=$("$PY" -c "import cupy; print(cupy.cuda.runtime.getDeviceCount())")
NCPU=$("$PY" -c "import os; print(os.cpu_count())")
JOBS=${JOBS:-$NCPU}
SETS=${SETS:-1000}
OUT=${OUT:-results}
mkdir -p logs
EXPS=${@:-E15}
for E in $EXPS; do
  echo "== $E with $JOBS workers on $NGPU GPU(s), $SETS task sets per point (log: logs/${OUT}_$E.log)"
  "$PY" run_experiments.py --exp "$E" --sets "$SETS" --jobs "$JOBS" --out "$OUT" 2>&1 | tee -a "logs/${OUT}_$E.log"
done
[ "$OUT" = results ] && ./pack_results.sh results || true
