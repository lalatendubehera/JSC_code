#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-$(command -v python3 || command -v python)}
JOBS=${JOBS:-$("$PY" -c "import os; print(os.cpu_count())")}
mkdir -p logs
"$PY" run_test_f.py --exp ${@:-E15 E16} --jobs "$JOBS" 2>&1 | tee -a logs/testF.log
ZIP="testF-results-$(date +%Y%m%d-%H%M).zip"
"$PY" - "$ZIP" <<'PYEOF'
import os, sys, zipfile
z = zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED)
for root in ("results/testF",):
    for f in sorted(os.listdir(root)):
        z.write(os.path.join(root, f))
z.write("logs/testF.log")
z.close()
print("wrote", sys.argv[1], "- send this file")
PYEOF
