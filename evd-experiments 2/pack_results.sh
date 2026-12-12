#!/usr/bin/env bash
set -e
PY=${PYTHON:-$(command -v python3 || command -v python)}
OUT=${1:-results}
STAMP=$(date +%Y%m%d-%H%M)
ZIP="evd-results-$(hostname)-$STAMP.zip"
FILES=()
for d in "$OUT/E15" "$OUT/E16" logs; do [ -e "$d" ] && FILES+=("$d"); done
[ -d "$OUT/cache" ] && FILES+=("$OUT/cache")
"$PY" - "$ZIP" "${FILES[@]}" <<'PY'
import os, sys, zipfile
z = zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED)
for p in sys.argv[2:]:
    for root, _, fs in os.walk(p) if os.path.isdir(p) else [(os.path.dirname(p), [], [os.path.basename(p)])]:
        for f in fs:
            fp = os.path.join(root, f)
            if "cache" in fp and not os.path.basename(fp).startswith("p"):
                continue
            z.write(fp)
z.close()
print("wrote", sys.argv[1])
PY
