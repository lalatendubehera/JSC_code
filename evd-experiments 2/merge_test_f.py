# created by Dr. Lalatendu Behera
"""Merge Test F results (results/testF/<exp>.jsonl from run_test_f.py) into the per-set
records of E15/E16 in results/cache, then rebuild the experiment outputs from the cache:

    python3 merge_test_f.py --results results --testf results/testF
    python3 run_experiments.py --exp E15 --sets 1000 --out results   (reads the cache only)
The original cache files are copied to results/cache_preF/ first.
"""
import argparse, csv, glob, json, os, re, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcsched.experiments.definitions import BASE, U15
from mcsched.experiments.common import Point

N_OF = {"E15": 10, "E16": 20}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--testf", default="results/testF")
    ap.add_argument("--exp", nargs="+", default=["E15", "E16"])
    a = ap.parse_args()
    bak = os.path.join(a.results, "cache_preF")
    os.makedirs(bak, exist_ok=True)
    for exp in a.exp:
        path = os.path.join(a.testf, exp + ".jsonl")
        if not os.path.exists(path):
            print(f"{exp}: no {path}, skipped"); continue
        F = {(round(d["u"], 3), d["set"]): d for d in map(json.loads, open(path))}
        keys = {Point(BASE.with_(n=N_OF[exp], resolution=1, u_b=u)).key(): round(u, 3) for u in U15}
        patched = adm = 0
        for f in glob.glob(os.path.join(a.results, "cache", "p*.csv")):
            k = int(re.match(r"p(\d+)_", os.path.basename(f)).group(1))
            if k not in keys:
                continue
            rows = list(csv.DictReader(open(f)))
            fields = list(rows[0].keys())
            if "EVD-full" not in fields:
                continue
            changed = False
            for r in rows:
                d = F.get((keys[k], int(r["set"])))
                if d is None or r.get("EVD-full:reached") == "F":
                    continue
                if not os.path.exists(os.path.join(bak, os.path.basename(f))):
                    shutil.copy(f, bak)
                assert r["EVD-full"] == "0", (f, r["set"])
                r["EVD-full:time"] = str(float(r["EVD-full:time"]) + float(d.get("f_time", d.get("time"))))
                r["EVD-full:reached"] = "F"
                if d["ok"]:
                    r["EVD-full"], r["EVD-full:test"] = "1", "F"
                    adm += 1
                patched += 1
                changed = True
            if changed:
                with open(f, "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)
        print(f"{exp}: {len(F)} Test-F results, {patched} records patched, {adm} newly admitted")


if __name__ == "__main__":
    main()
