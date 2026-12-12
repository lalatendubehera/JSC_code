# created by Dr. Lalatendu Behera
"""Search for a counterexample to the soundness of EVD (Theorem: every admitted task set
is schedulable under rules R1-R4).

Small random integer task sets are generated; for each set admitted by EVD (Tests A-F),
the configuration returned by EVD is simulated under many adversarial job patterns.
Every deadline miss counts: an LC job that is not discarded at a scenario switch, or any
HC job.  The script also runs a negative control: configurations that EVD rejects are
simulated in the same way, to show that the harness does find misses.

    python3 validation/stress_soundness.py                 # all modes, about 5 min
    python3 validation/stress_soundness.py --mode joint    # only sets that need the joint condition
Modes: general (Tests A-F), joint (sets rejected by Tests A-C but admitted by EVD),
       realtime (joint sets with non-integer release and execution times), negative.
"""
import argparse, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mcsched.model import Task, U_B
from mcsched.analysis.evd import evd, candidate_factors
from mcsched.analysis.dbf import DemandAnalyzer
from mcsched.sim.simulator import simulate
from mcsched.sim.workload import Job


def rand_set(rng, n, Tmax):
    ts = []
    for _ in range(n):
        T = rng.randint(2, Tmax)
        hc = rng.random() < 0.6
        clc = rng.randint(1, max(1, T // 2))
        chc = rng.randint(clc, T) if hc else clc
        ts.append(Task(T, "HC" if hc else "LC", clc, chc))
    return ts


def adversarial_jobs(ts, H, offsets, trig):
    """Jobs before the trigger job run exactly C(LC); the trigger job (task, index) and every
    HC job that may be pending at its release or is released later run C(HC)."""
    per = []
    for i, t in enumerate(ts):
        a, k, L = offsets[i], 0, []
        while a < H:
            L.append((i, a, k)); a += t.T; k += 1
        per.append(L)
    sw = None
    if trig is not None and trig[1] < len(per[trig[0]]):
        sw = per[trig[0]][trig[1]][1]
    jobs = []
    for L in per:
        for i, a, k in L:
            t = ts[i]
            d = float(t.c_hc) if (t.is_hc and sw is not None and a + t.T > sw) else float(t.c_lc)
            jobs.append(Job(i, a, a + t.T, d))
    jobs.sort(key=lambda j: (j.release, j.task))
    return jobs


def patterns(ts, rng, trials=12, max_k=6):
    n = len(ts)
    hc = [i for i, t in enumerate(ts) if t.is_hc and t.c_hc > t.c_lc]
    for trial in range(trials):
        if trial == 0:
            offs = [0.0] * n
        elif trial < trials // 2:
            offs = [float(rng.randint(0, t.T - 1)) for t in ts]
        else:
            offs = [rng.uniform(0, t.T) for t in ts]
        for tr in [None] + [(i, k) for i in hc for k in range(max_k)]:
            yield offs, tr


def missed(res):
    return res.hc_misses > 0 or res.lc_misses > 0


def mode_general(rng, sets, joint_only):
    kept = sims = fails = 0; by = {}
    while kept < sets:
        ts = rand_set(rng, rng.randint(2, 5 if joint_only else 4), 20 if joint_only else 12)
        r = evd(ts, c_step=1.0, use_joint=True)
        if not r.accepted:
            continue
        if joint_only and evd(ts, c_step=1.0, use_joint=False).accepted:
            continue
        kept += 1; by[r.test] = by.get(r.test, 0) + 1
        H = min(6 * max(t.T for t in ts) * max(2, len(ts)), 400)
        for offs, tr in patterns(ts, rng):
            res = simulate(ts, r.alpha, r.fixed, adversarial_jobs(ts, H, offs, tr)); sims += 1
            if missed(res):
                fails += 1
                print("COUNTEREXAMPLE", r.test, [(t.T, t.crit, t.c_lc, t.c_hc) for t in ts], tr, flush=True)
                break
    return {"admitted_sets": kept, "by_test": by, "simulations": sims, "sets_with_miss": fails}


def mode_realtime(rng, sets):
    kept = sims = fails = 0; by = {}
    while kept < sets:
        ts = rand_set(rng, rng.randint(2, 5), 20)
        r = evd(ts, c_step=1.0, use_joint=True)
        if not r.accepted or evd(ts, c_step=1.0, use_joint=False).accepted:
            continue
        kept += 1; by[r.test] = by.get(r.test, 0) + 1
        H = 300.0
        for _ in range(300):
            sw = rng.uniform(0, H / 2); jobs = []
            for i, t in enumerate(ts):
                a = rng.uniform(0, t.T)
                while a < H:
                    if t.is_hc and a + t.T > sw and rng.random() < 0.7:
                        d = rng.uniform(t.c_lc, t.c_hc) if rng.random() < 0.5 else float(t.c_hc)
                    else:
                        d = float(t.c_lc) if rng.random() < 0.6 else rng.uniform(0.3 * t.c_lc, t.c_lc)
                    jobs.append(Job(i, a, a + t.T, d))
                    a += t.T + (rng.uniform(0, 0.5 * t.T) if rng.random() < 0.3 else 0.0)
            jobs.sort(key=lambda j: (j.release, j.task))
            res = simulate(ts, r.alpha, r.fixed, jobs); sims += 1
            if missed(res):
                fails += 1
                print("COUNTEREXAMPLE", r.test, [(t.T, t.crit, t.c_lc, t.c_hc) for t in ts], flush=True)
                break
    return {"admitted_sets": kept, "by_test": by, "simulations": sims, "sets_with_miss": fails}


def mode_negative(rng, sets):
    tried = caught = 0
    while tried < sets:
        ts = rand_set(rng, rng.randint(2, 4), 12)
        if U_B(ts) > 1 or evd(ts, c_step=1.0, use_joint=True).accepted:
            continue
        S = candidate_factors(ts, 120, "full"); an = DemandAnalyzer(ts)
        a = next((s for s in S if an.check_lc(s).ok), None)
        if a is None:
            continue
        tried += 1
        alpha = [a if t.is_hc else 1.0 for t in ts]
        caught += any(missed(simulate(ts, alpha, frozenset(), adversarial_jobs(ts, 400, offs, tr)))
                      for offs, tr in patterns(ts, rng))
    return {"rejected_configurations": tried, "miss_found": caught}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["all", "general", "joint", "realtime", "negative"], default="all")
    ap.add_argument("--sets", type=int, default=None, help="admitted (or rejected) sets per mode")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    modes = ["general", "joint", "realtime", "negative"] if a.mode == "all" else [a.mode]
    default = {"general": 2000, "joint": 100, "realtime": 50, "negative": 200}
    out = {}
    for m in modes:
        t0 = time.time(); k = a.sets or default[m]
        res = (mode_general(rng, k, False) if m == "general" else mode_general(rng, k, True) if m == "joint"
               else mode_realtime(rng, k) if m == "realtime" else mode_negative(rng, k))
        res["seconds"] = round(time.time() - t0, 1); out[m] = res
        print(m, json.dumps(res), flush=True)
    bad = sum(out[m].get("sets_with_miss", 0) for m in out)
    print("RESULT:", "no counterexample found" if bad == 0 else f"{bad} COUNTEREXAMPLE(S)")


if __name__ == "__main__":
    main()
