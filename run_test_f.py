# created by Dr. Lalatendu Behera
"""Run Test F (greedy tunings seeded with a common scaling factor) on the task sets of
E15/E16 that the complete EVD (Tests A-E) rejected although they satisfy U_B <= 1.

Every other task set keeps its verdict: Test F runs only after Tests A-E have rejected,
and a task set with U_B > 1 is rejected by the necessary-condition check before any test.
Needs the per-set results of E15/E16 in results/cache (left there by run_cpu.sh).

    python3 run_test_f.py --jobs 10            # E15 and E16
    python3 run_test_f.py --exp E15 --jobs 10  # only E15
Re-running resumes: finished task sets are skipped.  Output: results/testF/<exp>.jsonl
"""
import argparse, csv, glob, json, multiprocessing as mp, os, re, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcsched.experiments.definitions import BASE, U15
from mcsched.experiments.common import Point
from mcsched.generator import rng_for
from mcsched.analysis.evd_ext import test_f

N_OF = {"E15": 10, "E16": 20}


def gap_sets(results, exp):
    n = N_OF[exp]
    keys = {Point(BASE.with_(n=n, resolution=1, u_b=u)).key(): u for u in U15}
    out, seen = [], 0
    for f in glob.glob(os.path.join(results, "cache", "p*.csv")):
        k = int(re.match(r"p(\d+)_", os.path.basename(f)).group(1))
        if k not in keys:
            continue
        for r in csv.DictReader(open(f)):
            if "EVD-full" not in r:
                continue
            seen += 1
            if float(r["u_b"]) <= 1 and r["EVD-full"] == "0":
                out.append({"exp": exp, "n": n, "u": keys[k], "set": int(r["set"]), "u_b": float(r["u_b"]),
                            "evd_time": float(r["EVD-full:time"])})
    return out, seen


def work(g):
    p = Point(BASE.with_(n=g["n"], resolution=1, u_b=g["u"]))
    ts = p.make(rng_for(2026, p.key(), g["set"]))
    t0 = time.perf_counter()
    r = test_f(ts)
    return {**g, "ok": int(r.accepted), "f_time": round(time.perf_counter() - t0, 3),
            **{k: str(r.info[k]) for k in ("seed_alpha", "proc", "reading") if k in r.info}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=["E15", "E16"])
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.results, "testF"), exist_ok=True)
    for exp in a.exp:
        gap, seen = gap_sets(a.results, exp)
        if seen != 7000:
            sys.exit(f"{exp}: found {seen} task sets in {a.results}/cache, expected 7000 - run from the folder of the E15/E16 run")
        path = os.path.join(a.results, "testF", exp + ".jsonl")
        done = set()
        if os.path.exists(path):
            done = {(d["u"], d["set"]) for d in map(json.loads, open(path))}
        todo = sorted((g for g in gap if (g["u"], g["set"]) not in done), key=lambda g: g["evd_time"])
        print(f"{exp}: {len(gap)} task sets need Test F, {len(todo)} still to do, {a.jobs} workers", flush=True)
        t0, adm = time.time(), 0
        ctx = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
        with ctx.Pool(a.jobs) as pool, open(path, "a") as out:
            for i, r in enumerate(pool.imap_unordered(work, todo), 1):
                out.write(json.dumps(r) + "\n"); out.flush()
                adm += r["ok"]
                print(f"[{time.strftime('%H:%M:%S')}] {exp} {i}/{len(todo)} admitted so far {adm}  "
                      f"(last: U_B={r['u']} set {r['set']}, {r['f_time']:.0f}s)  elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
        print(f"{exp} done.", flush=True)


if __name__ == "__main__":
    main()
