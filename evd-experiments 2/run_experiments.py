# created by Dr. Lalatendu Behera
"""Run the experiments of Section 8 of the EVD paper.

Examples
--------
  python run_experiments.py --exp all                 # everything, 1000 sets/point
  python run_experiments.py --exp E2 E4 --jobs 8      # selected experiments, 8 processes
  python run_experiments.py --exp all --quick         # smoke test (50 sets/point)
  python run_experiments.py --list                    # list experiments

Outputs are written to --out (default: results/), one sub-folder per
experiment (summary.csv, figure.tex, preview.png).  Raw per-task-set results
are cached in results/cache/ and reused across experiments and runs; delete
that folder (or use another --out/--seed) to recompute.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from mcsched.experiments import EXPERIMENTS, RunConfig
from mcsched.experiments.common import make_pool

DESCRIPTIONS = {
    "E1": "Schedulable task sets (%) vs number of task sets (n=10, U_B=0.9)",
    "E2": "Schedulable task sets vs U_B in [0.05, 0.95] (n=20)",
    "E3": "Schedulable task sets vs n in {10,20,30,40} (U_B=0.9)",
    "E4": "Effect of the criticality factor CF in {2,3,4}",
    "E5": "Effect of the percentage of HC tasks (40%..90%)",
    "E6": "Weighted schedulability vs n, CF, P_HC",
    "E7": "Empirical check of the dominance theorem (run after the others)",
    "E8": "Ablation study (Test A/B, candidates, grid size K)",
    "E9": "Runtime validation: HC misses and LC job loss (EVD vs EDF-VD)",
    "E10": "EVD-only task sets run with EDF-VD's virtual deadlines",
    "E11": "Admission-control cost vs n and period range",
    "E12": "Stress test with U_HC^HC close to 1",
    "E13": "Comparison with Ekberg-Yi greedy deadline tuning (two time granularities)",
    "E14": "Comparison with the joint-test tunings of Easwaran and Gu-Easwaran (integer setting)",
    "E15": "Complete EVD (Tests A-E) vs ECDF, Gu-Easwaran, Ekberg-Yi, EDF-VD family; default generator, integer ms, n=10",
    "E16": "As E15 with n=20 (optional, slower)",
}
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E8", "E9", "E10", "E11", "E12", "E13", "E14", "E7"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", nargs="+", default=["all"], help="experiments to run (E1..E13 or 'all')")
    ap.add_argument("--sets", type=int, default=1000, help="task sets per data point (default 1000)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="worker processes (default: #cores - 1)")
    ap.add_argument("--seed", type=int, default=2026, help="master random seed")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--K", type=int, default=120, help="EVD grid resolution K (default 120)")
    ap.add_argument("--max-points", type=int, default=2_000_000, help="DBF analysis budget per check")
    ap.add_argument("--sim-sets", type=int, default=100, help="task sets per point in E9/E10")
    ap.add_argument("--sim-runs", type=int, default=5, help="random workloads per set in E9/E10")
    ap.add_argument("--quick", action="store_true", help="smoke test: 50 sets/point, 10 sim sets, 2 runs")
    ap.add_argument("--no-png", action="store_true", help="do not write matplotlib previews")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--list", action="store_true", help="list experiments and exit")
    a = ap.parse_args(argv)

    if a.list:
        for e in ORDER:
            print(f"{e:>4}  {DESCRIPTIONS[e]}")
        return 0

    exps = ORDER if "all" in [e.lower() for e in a.exp] else [e.upper() for e in a.exp]
    for e in exps:
        if e not in EXPERIMENTS:
            ap.error(f"unknown experiment {e}")
    if "E7" in exps:
        exps = [e for e in exps if e != "E7"] + ["E7"]

    cfg = RunConfig(n_sets=50 if a.quick else a.sets, jobs=a.jobs, seed=a.seed, out_dir=a.out,
                    K=a.K, max_points=a.max_points, png=not a.no_png,
                    sim_sets=10 if a.quick else a.sim_sets, sim_runs=2 if a.quick else a.sim_runs,
                    verbose=not a.quiet)
    os.makedirs(cfg.out_dir, exist_ok=True)
    pool = make_pool(cfg)
    t0 = time.time()
    try:
        for e in exps:
            t1 = time.time()
            files = EXPERIMENTS[e](cfg, pool)
            print(f"== {e} done in {time.time() - t1:.1f}s -> " + ", ".join(files), flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    print(f"All done in {time.time() - t0:.1f}s. Results in {os.path.abspath(cfg.out_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
