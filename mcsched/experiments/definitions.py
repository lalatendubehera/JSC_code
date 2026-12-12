# created by Dr. Lalatendu Behera
"""Experiments E1--E12 of Section 8.

Every experiment writes into <out_dir>/<EXP>/:
  summary.csv  -- the numbers behind the figure/table
  figure.tex   -- pgfplots figure(s) / LaTeX table(s), ready to paste
  preview.png  -- matplotlib preview (if matplotlib is installed)
Raw per-task-set results are cached in <out_dir>/cache/ and shared between
experiments that use the same task-set populations.
"""

from __future__ import annotations

import glob
import os
import time
from typing import Dict, List

import numpy as np

from ..analysis import edf_vd_factor
from ..generator import GenParams, rng_for
from ..model import U_HC_LC, U_LC_LC, hyperperiod
from ..output import csvio, pgf, plots
from ..sim import generate_jobs, simulate
from .common import (ALL, MAIN, U_GRID, Point, RunConfig, counts, evaluate_point, evaluate_point_chunked,
                     get_algorithm, log, sweep, weighted_schedulability)

BASE = GenParams()


def _u_points(gen: GenParams, grid=U_GRID) -> Dict[float, Point]:
    return {u: Point(gen.with_(u_b=u)) for u in grid}


def _series(cnt: Dict, xs, algos) -> Dict[str, list]:
    return {a: [(x, cnt[x][a]) for x in xs] for a in algos}


def _write(cfg: RunConfig, exp: str, rows: List[Dict], tex: str) -> List[str]:
    files = [csvio.write_rows(cfg.path(exp, "summary.csv"), rows)]
    p = cfg.path(exp, "figure.tex")
    with open(p, "w") as f:
        f.write(tex + "\n")
    files.append(p)
    return files


def _ylab(cfg):
    return f"Number of schedulable task sets (out of {cfg.n_sets})"


def e1(cfg: RunConfig, pool=None):
    """Schedulable task sets (%) vs number of generated task sets (Fig. 3)."""
    log(cfg, "E1: n=10, U_B=0.9, cumulative acceptance")
    rows = evaluate_point(cfg, Point(BASE.with_(n=10, u_b=0.9)), ALL, pool=pool)
    steps = [int(round(cfg.n_sets * k / 10)) for k in range(1, 11)]
    out, series = [], {a: [] for a in MAIN}
    for m in steps:
        rec = {"task_sets": m}
        for a in ALL:
            pct = 100.0 * sum(int(r[a]) for r in rows[:m]) / m
            rec[a] = round(pct, 2)
            if a in MAIN:
                series[a].append((m, pct))
        out.append(rec)
    tex = pgf.figure(series, "Comparison of task sets successfully scheduled for $U_B=0.9$ and $n=10$.",
                     "Graph1", xlabel="Number of task sets", ylabel="Schedulable task sets (\\%)",
                     xtick=steps, ymin=0, ymax=100, legend_pos="north east")
    files = _write(cfg, "E1", out, tex)
    if cfg.png:
        plots.line_png(cfg.path("E1", "preview.png"), series, "Number of task sets",
                       "Schedulable task sets (%)", "E1")
    return files


def e2(cfg: RunConfig, pool=None):
    """Schedulable task sets vs utilization, n = 20 (Fig. 4)."""
    log(cfg, "E2: n=20, U_B sweep")
    res = sweep(cfg, _u_points(BASE.with_(n=20)), ALL, pool)
    cnt = counts(res, ALL)
    out = [{"U_B": u, **cnt[u]} for u in U_GRID]
    series = _series(cnt, U_GRID, MAIN)
    tex = pgf.figure(series, "Comparison of schedulable task sets for different $U_B$ ($n=20$).",
                     "Graph2", xlabel="Utilization $U_B$", ylabel=_ylab(cfg),
                     xtick=[0.1, 0.3, 0.5, 0.7, 0.9], xmin=0.05, xmax=0.95, ymin=0)
    files = _write(cfg, "E2", out, tex)
    if cfg.png:
        plots.line_png(cfg.path("E2", "preview.png"), series, "U_B", "# schedulable", "E2 (n=20)")
    return files


def e3(cfg: RunConfig, pool=None, u_b: float = 0.9, ns=(10, 20, 30, 40)):
    """Schedulable task sets vs number of tasks (Fig. 5)."""
    log(cfg, f"E3: n sweep at U_B={u_b}")
    res = sweep(cfg, {n: Point(BASE.with_(n=n, u_b=u_b)) for n in ns}, ALL, pool)
    cnt = counts(res, ALL)
    out = [{"n": n, **cnt[n]} for n in ns]
    series = _series(cnt, ns, MAIN)
    tex = pgf.figure(series, f"Comparison of task sets successfully scheduled for different numbers of tasks ($U_B={u_b}$).",
                     "Graph3", xlabel="Number of tasks in a task set", ylabel=_ylab(cfg),
                     xtick=list(ns), ymin=0, legend_pos="north east")
    files = _write(cfg, "E3", out, tex)
    if cfg.png:
        plots.line_png(cfg.path("E3", "preview.png"), series, "n", "# schedulable", "E3")
    return files


def e4(cfg: RunConfig, pool=None, cfs=(2.0, 3.0, 4.0)):
    """Effect of the criticality factor (Figs. 6-7)."""
    out, panels, texs = [], [], []
    for cf in cfs:
        log(cfg, f"E4: CF={cf}")
        res = sweep(cfg, _u_points(BASE.with_(cf=cf)), ALL, pool)
        cnt = counts(res, ALL)
        out += [{"CF": cf, "U_B": u, **cnt[u]} for u in U_GRID]
        s = _series(cnt, U_GRID, MAIN)
        panels.append((f"CF $={cf:g}$", s))
        texs.append(pgf.figure(s, f"Comparison of schedulable task sets for different $U_B$ at criticality factor {cf:g}.",
                               f"Graph4-cf{cf:g}", xlabel="Utilization $U_B$", ylabel=_ylab(cfg),
                               xtick=[0.1, 0.3, 0.5, 0.7, 0.9], xmin=0.05, xmax=0.95, ymin=0))
    files = _write(cfg, "E4", out, "\n\n".join(texs))
    if cfg.png:
        plots.panels_png(cfg.path("E4", "preview.png"), panels, "U_B", "# schedulable")
    return files


def e5(cfg: RunConfig, pool=None, p_hcs=(0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    """Effect of the percentage of HC tasks (Fig. 8)."""
    out, panels = [], []
    for p in p_hcs:
        log(cfg, f"E5: P_HC={p}")
        res = sweep(cfg, _u_points(BASE.with_(p_hc=p)), ALL, pool)
        cnt = counts(res, ALL)
        out += [{"P_HC": p, "U_B": u, **cnt[u]} for u in U_GRID]
        panels.append((f"{int(round(100 * p))}\\%", _series(cnt, U_GRID, MAIN)))
    tex = pgf.subfigures(panels, "Comparison of schedulable task sets for a varying percentage of \\textit{HC} tasks (40\\% to 90\\%).",
                         "Graph5", per_row=3, xlabel="Utilization $U_B$", ylabel=_ylab(cfg),
                         xtick=[0.1, 0.3, 0.5, 0.7, 0.9], xmin=0.05, xmax=0.95, ymin=0)
    files = _write(cfg, "E5", out, tex)
    if cfg.png:
        plots.panels_png(cfg.path("E5", "preview.png"),
                         [(t.replace("\\%", "%"), s) for t, s in panels], "U_B", "# schedulable")
    return files


def e6(cfg: RunConfig, pool=None):
    """Weighted schedulability vs n, CF and P_HC (reuses E4/E5 populations)."""
    groups = {
        "n": [(n, BASE.with_(n=n)) for n in (10, 20, 30, 40)],
        "CF": [(cf, BASE.with_(cf=cf)) for cf in (2.0, 3.0, 4.0)],
        "P_HC": [(p, BASE.with_(p_hc=p)) for p in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)],
    }
    xl = {"n": "Number of tasks $n$", "CF": "Criticality factor CF",
          "P_HC": "Fraction of \\textit{HC} tasks $P_{HC}$"}
    out, texs, panels = [], [], []
    for g, items in groups.items():
        series = {a: [] for a in MAIN}
        for val, gen in items:
            log(cfg, f"E6: {g}={val}")
            res = sweep(cfg, _u_points(gen), ALL, pool)
            cnt = counts(res, ALL)
            rec = {"param": g, "value": val}
            for a in ALL:
                w = weighted_schedulability(U_GRID, [cnt[u][a] / cfg.n_sets for u in U_GRID])
                rec[a] = round(w, 4)
                if a in MAIN:
                    series[a].append((val, w))
            out.append(rec)
        panels.append((g, series))
        texs.append(pgf.figure(series, f"Weighted schedulability as a function of {xl[g]}.",
                               f"Graph6-{g}", xlabel=xl[g], ylabel="Weighted schedulability",
                               xtick=[v for v, _ in items], ymin=0, ymax=1, legend_pos="south west"))
    files = _write(cfg, "E6", out, "\n\n".join(texs))
    if cfg.png:
        plots.panels_png(cfg.path("E6", "preview.png"), panels, "parameter", "weighted schedulability")
    return files


def e7(cfg: RunConfig, pool=None):
    """Empirical check of the dominance theorem over all cached task sets.
    Ekberg-Yi is included for the task sets on which it was evaluated (E13)."""
    log(cfg, "E7: dominance check over all cached task sets")
    files = sorted(glob.glob(os.path.join(cfg.out_dir, "cache", "*.csv")))
    comp = ALL[1:] + ["Ekberg-Yi"]
    total = 0
    n_eval = {a: 0 for a in comp}
    acc = {a: 0 for a in comp}
    evd_acc = {a: 0 for a in comp}
    viol = {a: 0 for a in comp}
    gain = {a: 0 for a in comp}
    evd_total = 0
    evd_only_all = 0
    sets_all5 = 0
    ad_not_vd = ade_mismatch = 0
    merged = {}
    for fpath in files:
        pkey = os.path.basename(fpath).split("_")[0]
        for r in csvio.read_rows(fpath):
            merged.setdefault((pkey, r["set"]), {}).update({k: v for k, v in r.items() if v != ""})
    for r in merged.values():
        if not all(a in r for a in ALL):
            continue
        total += 1
        f = {a: int(r[a]) for a in ALL}
        ey = [k for k in r if k.startswith("Ekberg-Yi") and ":" not in k]
        if ey:
            f["Ekberg-Yi"] = int(r[ey[0]])
        evd_total += f["EVD"]
        for a in comp:
            if a not in f:
                continue
            n_eval[a] += 1
            acc[a] += f[a]
            evd_acc[a] += f["EVD"]
            viol[a] += int(f[a] and not f["EVD"])
            gain[a] += int(f["EVD"] and not f[a])
        if "Ekberg-Yi" in f:
            sets_all5 += 1
            evd_only_all += int(f["EVD"] and not any(f[a] for a in comp))
        ad_not_vd += int(f["EDF-AD"] and not f["EDF-VD"])
        ade_mismatch += int(f["EDF-AD-E"] != (r.get("EVD:test") == "A"))
    rows = [{"algorithm": a, "task_sets_evaluated": n_eval[a], "accepted": acc[a],
             "EVD_accepted_same_sets": evd_acc[a], "accepted_by_X_not_EVD": viol[a],
             "accepted_by_EVD_not_X": gain[a]} for a in comp]
    rows.append({"algorithm": "EVD (all task sets)", "task_sets_evaluated": total, "accepted": evd_total})
    rows.append({"algorithm": "EVD only, sets evaluated by all five", "task_sets_evaluated": sets_all5,
                 "accepted": evd_only_all})
    rows.append({"algorithm": "check: EDF-AD but not EDF-VD", "accepted": ad_not_vd})
    rows.append({"algorithm": "check: EDF-AD-E != EVD Test A", "accepted": ade_mismatch})
    trows = [[a.replace("Ekberg-Yi", "Ekberg--Yi"), f"{n_eval[a]:,}".replace(",", "\\,"),
              f"{acc[a]:,}".replace(",", "\\,"), f"{evd_acc[a]:,}".replace(",", "\\,"), viol[a],
              f"{gain[a]:,}".replace(",", "\\,")] for a in ["EDF-VD", "MC-Flex", "EDF-AD", "Ekberg-Yi"]]
    tex = pgf.table(["Algorithm $\\mathcal{X}$", "Task sets", "Admitted by $\\mathcal{X}$", "Admitted by EVD",
                     "$\\mathcal{X}$ only", "EVD only"], trows,
                    "Empirical verification of Theorem~\\ref{thm:dominance}. For each algorithm $\\mathcal{X}$, the table "
                    "lists the task sets on which $\\mathcal{X}$ was evaluated, the numbers admitted by $\\mathcal{X}$ and by "
                    "EVD, and the task sets admitted by only one of the two.", "tab:e7")
    log(cfg, f"E7: total={total}, violations={viol}")
    return _write(cfg, "E7", rows, tex)


def e8(cfg: RunConfig, pool=None):
    """Ablation: contribution of Tests A, B, C, of the candidates, and of K."""
    variants = ["EVD", "EVD-AB", "EVD-A", "EVD-B", "EVD-util", "EVD-K=12", "EVD-K=24",
                "EVD-K=60", "EVD-K=240"]
    names = {"EVD": "EVD", "EVD-AB": "Tests A and B", "EVD-A": "Test A only", "EVD-B": "Test B only",
             "EVD-util": "$\\alpha_1,\\alpha_2,\\alpha_3$ only"}
    log(cfg, "E8: ablation, n=10, U_B sweep")
    res = sweep(cfg, _u_points(BASE), variants, pool)
    cnt = counts(res, variants)
    out = [{"U_B": u, **cnt[u]} for u in U_GRID]
    series = {names[v]: [(u, cnt[u][v]) for u in U_GRID] for v in names}
    share = {"Test A": [], "Test B": [], "Test C": []}
    for u in U_GRID:
        for t in ("A", "B", "C"):
            k = sum(1 for r in res[u] if r.get("EVD:test") == t)
            share["Test " + t].append((u, k))
            out[U_GRID.index(u)]["EVD_by_" + t] = k
    label = {"EVD": "EVD ($K=120$)", "EVD-AB": "Tests A and B", "EVD-A": "Test A only",
             "EVD-B": "Test B only", "EVD-util": "$\\alpha_1,\\alpha_2,\\alpha_3$ only"}
    ws, wrows = [], []
    for v in variants:
        w = weighted_schedulability(U_GRID, [cnt[u][v] / cfg.n_sets for u in U_GRID])
        ws.append([label.get(v, "EVD ($K=" + v.split("=")[-1] + "$)"), f"{w:.4f}"])
        wrows.append({"variant": v, "W": round(w, 4)})
    csvio.write_rows(cfg.path("E8", "weighted.csv"), wrows)
    tex = "\n\n".join([
        pgf.figure(series, "Ablation study: contribution of the components of EVD ($n=10$).",
                   "Graph8", xlabel="Utilization $U_B$", ylabel=_ylab(cfg),
                   xtick=[0.1, 0.3, 0.5, 0.7, 0.9], xmin=0.05, xmax=0.95, ymin=0),
        pgf.figure(share, "Number of task sets admitted by Test~A, Test~B, and Test~C of EVD ($n=10$).",
                   "Graph8b", xlabel="Utilization $U_B$", ylabel="Admitted task sets",
                   xtick=[0.1, 0.3, 0.5, 0.7, 0.9], xmin=0.05, xmax=0.95, ymin=0,
                   legend_pos="north east"),
        pgf.table(["Variant", "Weighted schedulability"], ws,
                  "Weighted schedulability of EVD variants ($n=10$).", "tab:ablation"),
    ])
    files = _write(cfg, "E8", out, tex)
    if cfg.png:
        plots.panels_png(cfg.path("E8", "preview.png"),
                         [("variants", {k.replace("$", "").replace("\\", ""): v for k, v in series.items()}),
                          ("EVD admissions by test", share)], "U_B", "# sets", per_row=2)
    return files


def _horizon(ts, max_jobs: int = 4000) -> float:
    tmax = max(t.T for t in ts)
    rate = sum(1.0 / t.T for t in ts)
    return float(min(hyperperiod(ts), 10 * tmax, max_jobs / rate))


def _sim_set(args):
    """Simulate one task set under several configurations and workloads."""
    point, idx, seed, configs, p_list, runs, mode, switch_back = args
    ts = point.make(rng_for(seed, point.key(), idx))
    hor = _horizon(ts)
    out = []
    for name, alpha, fixed in configs:
        for p in p_list:
            agg = {"config": name, "p": p, "hc_jobs": 0, "hc_misses": 0,
                   "lc_jobs": 0, "lc_completed": 0, "runs": 0}
            patterns = [("periodic", "worst")] + [("sporadic", mode)] * runs
            for k, (rel, exe) in enumerate(patterns):
                rng = rng_for(seed, point.key(), idx, int(p * 1000), k, 7)
                jobs = generate_jobs(ts, hor, rng, release=rel, execution=exe, p_overrun=p)
                r = simulate(ts, alpha, fixed, jobs, switch_back=switch_back)
                agg["hc_jobs"] += r.hc_jobs
                agg["hc_misses"] += r.hc_misses
                agg["lc_jobs"] += r.lc_jobs
                agg["lc_completed"] += r.lc_completed
                agg["runs"] += 1
            out.append(agg)
    return idx, out


def _admit_cfg(name, ts, cfg, resolution: int = 1000):
    r = get_algorithm(name, cfg.K, cfg.max_points, resolution)(ts)
    return r if r.accepted else None


def e9(cfg: RunConfig, pool=None, us=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95), p_list=(0.3, 0.5, 0.7)):
    """Runtime behaviour of EVD vs EDF-VD (option (b)).

    Pass 1 (validation, paper's model, no return to the LC scenario):
        HC deadline misses of every admitted task set (expected: 0).
    Pass 2 (LC service, return to the LC scenario at idle instants):
        ratio of LC jobs that are discarded or miss their deadline (LC DMR)
        on task sets admitted by both algorithms; HC misses are counted too.
    """
    rows, panels = [], []
    lc = {p: {"EVD": [], "EDF-VD": []} for p in p_list}
    for u in us:
        point = Point(BASE.with_(u_b=u))
        sets = evaluate_point(cfg, point, ALL, cfg.sim_sets, pool)
        base_args, both = [], {}
        for r in sets:
            i = int(r["set"])
            ts = point.make(rng_for(cfg.seed, point.key(), i))
            confs = []
            for a in ("EVD", "EDF-VD"):
                adm = _admit_cfg(a, ts, cfg)
                if adm is not None:
                    confs.append((a, adm.alpha, adm.fixed))
            if confs:
                both[i] = len(confs) == 2
                base_args.append((point, i, cfg.seed, confs, p_list, cfg.sim_runs, "random"))
        log(cfg, f"E9: U_B={u}: simulating {len(base_args)} admitted task sets")
        res = {}
        for sb in (False, True):
            args = [x + (sb,) for x in base_args]
            res[sb] = pool.map(_sim_set, args) if pool else [_sim_set(x) for x in args]
        for p in p_list:
            for a in ("EVD", "EDF-VD"):
                rec = {"U_B": u, "p_overrun": p, "algorithm": a}
                for sb, tag in ((False, "model"), (True, "switchback")):
                    nsets = hcj = hcm = lcj = lcc = 0
                    for idx, out in res[sb]:
                        for o in out:
                            if o["config"] != a or o["p"] != p:
                                continue
                            nsets += 1
                            hcj += o["hc_jobs"]
                            hcm += o["hc_misses"]
                            if both[idx]:
                                lcj += o["lc_jobs"]
                                lcc += o["lc_completed"]
                    rec["admitted_sets"] = nsets
                    rec[f"hc_jobs_{tag}"] = hcj
                    rec[f"hc_misses_{tag}"] = hcm
                    if sb:
                        rec["lc_dmr_common_sets"] = round(1 - lcc / lcj, 4) if lcj else 0.0
                rows.append(rec)
                lc[p][a].append((u, rec["lc_dmr_common_sets"]))
    for p in p_list:
        panels.append((f"Overrun probability $={p}$", lc[p]))
    tot_m = sum(r["hc_misses_model"] + r["hc_misses_switchback"] for r in rows)
    tot_j = sum(r["hc_jobs_model"] + r["hc_jobs_switchback"] for r in rows)
    tex = "\n\n".join([
        pgf.subfigures(panels, "DMR of \\textit{LC} jobs (discarded or late) for task sets admitted by both EVD and "
                       "EDF-VD, for a varying probability of \\textit{HC} overruns.",
                       "Graph9", per_row=3, xlabel="Utilization $U_B$", ylabel="DMR of \\textit{LC} jobs",
                       xtick=list(us), ymin=0, legend_pos="north west"),
        pgf.table(["$U_B$", "Overrun prob.", "Algorithm", "Admitted sets", "\\textit{HC} jobs", "\\textit{HC} misses"],
                  [[r["U_B"], r["p_overrun"], r["algorithm"], r["admitted_sets"],
                    r["hc_jobs_model"] + r["hc_jobs_switchback"],
                    r["hc_misses_model"] + r["hc_misses_switchback"]] for r in rows],
                  f"Runtime validation: \\textit{{HC}} deadline misses of admitted task sets "
                  f"({tot_m} misses among {tot_j} simulated \\textit{{HC}} jobs).", "tab:runtime"),
    ])
    files = _write(cfg, "E9", rows, tex)
    if cfg.png:
        plots.panels_png(cfg.path("E9", "preview.png"),
                         [(t.replace("$", ""), s_) for t, s_ in panels], "U_B", "LC DMR")
    return files


def e10(cfg: RunConfig, pool=None, us=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95), p_list=(0.1, 0.5, 1.0)):
    """Task sets admitted only by EVD, run with EVD's virtual deadlines and
    with EDF-VD's scaling factor x = min(1, alpha_3): fraction of task sets
    exhibiting at least one HC deadline miss."""
    rows = []
    series = {"EVD": [], "EDF-VD virtual deadlines": []}
    for u in us:
        point = Point(BASE.with_(u_b=u))
        sets = evaluate_point(cfg, point, ALL, None, pool)
        cand = [int(r["set"]) for r in sets if int(r["EVD"]) and not int(r["EDF-VD"])]
        cand = cand[:cfg.sim_sets]
        args = []
        for i in cand:
            ts = point.make(rng_for(cfg.seed, point.key(), i))
            adm = _admit_cfg("EVD", ts, cfg)
            x = edf_vd_factor(ts)
            x = 1.0 if x is None else min(1.0, max(x, 1e-9))
            confs = [("EVD", adm.alpha, adm.fixed),
                     ("EDF-VD virtual deadlines", [x if t.is_hc else 1.0 for t in ts], frozenset())]
            args.append((point, i, cfg.seed, confs, p_list, cfg.sim_runs, "worst", False))
        log(cfg, f"E10: U_B={u}: {len(args)} EVD-only task sets")
        results = pool.map(_sim_set, args) if pool else [_sim_set(a) for a in args]
        for name in series:
            bad = sum(1 for _, out in results
                      if any(o["config"] == name and o["hc_misses"] > 0 for o in out))
            n = len(results)
            pct = 100.0 * bad / n if n else 0.0
            rows.append({"U_B": u, "configuration": name, "evd_only_sets": n,
                         "sets_with_hc_miss": bad, "percent": round(pct, 2)})
            series[name].append((u, pct))
    tex = pgf.figure(series, "Task sets admitted only by EVD: percentage of task sets with at least one "
                     "\\textit{HC} deadline miss when executed with EVD's virtual deadlines and with "
                     "EDF-VD's scaling factor.", "Graph10", xlabel="Utilization $U_B$",
                     ylabel="Task sets with \\textit{HC} miss (\\%)", xtick=list(us), ymin=0,
                     legend_pos="north west")
    files = _write(cfg, "E10", rows, tex)
    if cfg.png:
        plots.line_png(cfg.path("E10", "preview.png"), series, "U_B", "% sets with HC miss", "E10")
    return files


def e11(cfg: RunConfig, pool=None, ns=(10, 20, 30, 40),
        ranges=((10, 100), (10, 1000), (10, 10000), (1, 100000000)), u_b: float = 0.8):
    """Cost of admission control vs n and period range."""
    n_sets = min(cfg.n_sets, 200)
    rows = []
    for rg in ranges:
        for n in ns:
            point = Point(BASE.with_(n=n, u_b=u_b, period_range=rg))
            log(cfg, f"E11: n={n}, periods={rg}")
            sets = evaluate_point(cfg, point, ALL, n_sets, pool)
            rec = {"period_range": f"{rg[0]}--{rg[1]:,}".replace(",", "\\,"), "n": n}
            for a in MAIN:
                ts_ = np.array([float(r[a + ":time"]) for r in sets]) * 1000
                rec[a + "_mean_ms"] = round(float(ts_.mean()), 3)
                rec[a + "_p95_ms"] = round(float(np.percentile(ts_, 95)), 3)
            ev = np.array([float(r["EVD:time"]) for r in sets]) * 1000
            reach = np.array([r.get("EVD:reached", "") for r in sets])
            rec["EVD_max_ms"] = round(float(ev.max()), 3)
            for t in ("B", "C"):
                m = (reach == "B") | (reach == "C") if t == "B" else (reach == "C")
                rec[f"EVD_reach{t}_mean_ms"] = round(float(ev[m].mean()), 3) if m.any() else 0.0
                rec[f"EVD_reach{t}_sets"] = int(m.sum())
            pts = np.array([float(r.get("EVD:points") or 0) for r in sets])
            rec["EVD_mean_dbf_points"] = round(float(pts.mean()), 1)
            for t in ("A", "B", "C"):
                rec[f"EVD_by_{t}"] = sum(r.get("EVD:test") == t for r in sets)
            rec["EVD_budget_hits"] = sum(int(r.get("EVD:budget") or 0) for r in sets)
            rows.append(rec)
    trows = [[r["period_range"], r["n"], r["EVD_mean_ms"], r["EVD_reachB_mean_ms"], r["EVD_reachC_sets"],
              r["EVD_reachC_mean_ms"], r["EVD_max_ms"], r["EVD_budget_hits"], r["EDF-VD_mean_ms"],
              r["MC-Flex_mean_ms"]] for r in rows]
    tex = pgf.table(["Periods (ms)", "$n$", "EVD mean", "Test~B reached", "Test~C sets", "Test~C reached",
                     "EVD max", "Budget", "EDF-VD", "MC-Flex"], trows,
                    f"Offline admission-control time per task set in ms ($U_B={u_b}$, {n_sets} task sets per row).", "tab:cost")
    return _write(cfg, "E11", rows, tex)


def e12(cfg: RunConfig, pool=None, u_hhs=(0.90, 0.95, 0.98, 0.99),
        u_lcs=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    """Stress test with U_HC^HC close to 1."""
    out, panels = [], []
    for uhh in u_hhs:
        log(cfg, f"E12: U_HC^HC={uhh}")
        pts = {ul: Point(BASE, kind="split", u_lc=ul, u_hh=uhh) for ul in u_lcs}
        res = sweep(cfg, pts, ALL, pool)
        cnt = counts(res, ALL)
        out += [{"U_HC_HC": uhh, "U_LC_scenario": ul, **cnt[ul]} for ul in u_lcs]
        panels.append((f"$U_{{HC}}^{{HC}}(\\Gamma)={uhh}$", _series(cnt, u_lcs, MAIN)))
    tex = pgf.subfigures(panels, "Schedulable task sets when the \\textit{HC}-scenario utilization is close to one.",
                         "Graph12", per_row=2,
                         xlabel="$U_{LC}^{LC}(\\Gamma)+U_{HC}^{LC}(\\Gamma)$", ylabel=_ylab(cfg),
                         xtick=list(u_lcs), ymin=0, legend_pos="north east")
    files = _write(cfg, "E12", out, tex)
    if cfg.png:
        plots.panels_png(cfg.path("E12", "preview.png"),
                         [(t.replace("$", "").replace("\\", ""), s) for t, s in panels],
                         "U_LC scenario", "# schedulable", per_row=2)
    return files


def e13(cfg: RunConfig, pool=None):
    """Comparison with Ekberg and Yi's demand-based greedy deadline tuning.

    Two time granularities: (a) the default generator (periods in ms, WCETs in
    us; Ekberg-Yi shortens deadlines in steps of 1 ms), and (b) Ekberg and Yi's
    native integer setting (periods and WCETs in ms, steps of 1 time unit)."""
    settings = [("us", BASE, "Ekberg-Yi@1000"), ("ms", BASE.with_(resolution=1), "Ekberg-Yi@1")]
    out, panels, trows = [], [], []
    for tag, gen, ey in settings:
        algos = ALL + [ey]
        log(cfg, f"E13: granularity={tag}")
        res = sweep(cfg, _u_points(gen), algos, pool)
        cnt = counts(res, algos)
        for u in U_GRID:
            out.append({"granularity": tag, "U_B": u, **{a.split("@")[0]: cnt[u][a] for a in algos}})
        series = _series(cnt, U_GRID, ["EVD", ey, "MC-Flex", "EDF-VD"])
        series = {("Ekberg-Yi" if k == ey else k): v for k, v in series.items()}
        panels.append(("Periods in ms, WCETs in $\\mu$s" if tag == "us" else "Integer time (ms)", series))
        rows_all = [r for u in U_GRID for r in res[u]]
        e_acc = sum(int(r["EVD"]) for r in rows_all)
        y_acc = sum(int(r[ey]) for r in rows_all)
        e_only = sum(int(r["EVD"]) and not int(r[ey]) for r in rows_all)
        by_c = sum(1 for r in rows_all if r.get("EVD:test") == "C")
        y_only = sum(int(r[ey]) and not int(r["EVD"]) for r in rows_all)
        we = weighted_schedulability(U_GRID, [cnt[u]["EVD"] / cfg.n_sets for u in U_GRID])
        wy = weighted_schedulability(U_GRID, [cnt[u][ey] / cfg.n_sets for u in U_GRID])
        tm = np.mean([float(r[ey + ":time"]) for r in rows_all]) * 1000
        te = np.mean([float(r["EVD:time"]) for r in rows_all]) * 1000
        trows.append(["$\\mu$s WCETs" if tag == "us" else "integer (ms)", e_acc, y_acc,
                      e_only, y_only, by_c, f"{we:.3f}", f"{wy:.3f}", f"{te:.2f}", f"{tm:.1f}"])
        n_total = len(rows_all)
        n_txt = f"{n_total:,}".replace(",", "\\,")
    tex = "\n\n".join([
        pgf.subfigures(panels, "Comparison with the demand-based greedy deadline tuning of Ekberg and Yi ($n=10$).",
                       "fig:e13", per_row=2, xlabel="Utilization $U_B$", ylabel=_ylab(cfg),
                       xtick=[0.1, 0.3, 0.5, 0.7, 0.9], xmin=0.05, xmax=0.95, ymin=0, legend_pos="south west"),
        pgf.table(["Setting", "EVD", "EY", "EVD only", "EY only", "Test C", "$W$ EVD", "$W$ EY",
                   "$t$ EVD", "$t$ EY"], trows,
                  f"EVD versus Ekberg--Yi (EY) over all utilizations ({n_txt} task sets per setting): admitted "
                  "task sets, task sets admitted by only one of the two algorithms, task sets admitted by Test~C of "
                  "EVD, weighted schedulability $W$, and mean admission time $t$ per task set in ms.", "tab:e13"),
    ])
    files = _write(cfg, "E13", out, tex)
    with open(cfg.path("E13", "table.csv"), "w") as f:
        f.write("granularity,EVD,EY,EVD_only,EY_only,EVD_by_C,W_EVD,W_EY,EVD_ms,EY_ms\n")
        for r in trows:
            f.write(",".join(str(x).replace("$\\mu$s WCETs", "us").replace("integer (ms)", "ms") for x in r) + "\n")
    if cfg.png:
        plots.panels_png(cfg.path("E13", "preview.png"), [(t.replace("$\\mu$", "u"), s_) for t, s_ in panels],
                         "U_B", "# schedulable", per_row=2)
    return files


E14_ALGOS = ["EVD-full", "EVD", "ECDF", "Gu-Easwaran", "Ekberg-Yi", "MC-Flex", "EDF-VD", "EDF-AD"]
E14_LABEL = {"EVD-full": "EVD", "EVD": "EVD (Tests A--C)", "Ekberg-Yi": "Ekberg--Yi",
             "Gu-Easwaran": "Gu--Easwaran"}


def e14(cfg: RunConfig, pool=None):
    """Comparison with the joint-test tunings of Easwaran (ECDF) and Gu and Easwaran
    in their integer setting: periods uniform in [5, 100] (integers), task
    utilizations in [0.02, 0.25], CF in [2, 4], tasks added until U_B is reached."""
    n_sets = cfg.n_sets * 5
    U14 = [round(0.30 + 0.05 * k, 2) for k in range(14)] + [0.975, 0.99]
    gen0 = BASE.with_(resolution=1, period_range=(5, 100))
    out, panels, trows, wrows = [], [], [], []
    viol_total = 0
    only_rows = []
    all_rows_by_setting = []
    for p_hc in (0.5, 0.7):
        gen = gen0.with_(p_hc=p_hc)
        points = {u: Point(gen.with_(u_b=u), kind="inc") for u in U14}
        log(cfg, f"E14: P_HC={p_hc}")
        res = sweep(cfg, points, E14_ALGOS, pool, n_sets=n_sets)
        cnt = counts(res, E14_ALGOS)
        for u in U14:
            out.append({"P_HC": p_hc, "U_B": u, **{a: cnt[u][a] for a in E14_ALGOS}})
        shown = ["EVD-full", "ECDF", "Gu-Easwaran", "EVD", "Ekberg-Yi"]
        series = {E14_LABEL.get(a, a): [(u, 100.0 * cnt[u][a] / n_sets) for u in U14 if u >= 0.8] for a in shown}
        panels.append((f"{int(p_hc * 100)}\\% \\textit{{HC}} tasks", series))
        rows_all = [r for u in U14 for r in res[u]]
        all_rows_by_setting.append((p_hc, rows_all))
        others = [a for a in E14_ALGOS if a not in ("EVD-full", "EVD")]
        for a in E14_ALGOS:
            w = weighted_schedulability(U14, [cnt[u][a] / n_sets for u in U14])
            v = sum(int(r[a]) and not int(r["EVD-full"]) for r in rows_all)
            g = sum(int(r["EVD-full"]) and not int(r[a]) for r in rows_all)
            tmean = float(np.mean([float(r[a + ":time"]) for r in rows_all])) * 1000
            wrows.append({"P_HC": p_hc, "algorithm": a, "accepted": sum(int(r[a]) for r in rows_all),
                          "W": round(w, 4), "accepted_by_X_not_EVD": v, "accepted_by_EVD_not_X": g,
                          "mean_ms": round(tmean, 3)})
            if a != "EVD-full":
                viol_total += v
        only = [r for r in rows_all if int(r["EVD-full"]) and not any(int(r[a]) for a in others)]
        only_rows += [{"P_HC": p_hc, "U_B": r["u_b"], "set": r["set"], "test": r.get("EVD-full:test", "")}
                      for r in only]
        by = {t: sum(1 for r in rows_all if r.get("EVD-full:test") == t) for t in "ABCDEF"}
        trows.append([f"{int(p_hc * 100)}\\%", len(rows_all)] +
                     [f"{next(w['W'] for w in wrows if w['P_HC'] == p_hc and w['algorithm'] == a):.3f}"
                      for a in ["EVD-full", "ECDF", "Gu-Easwaran", "Ekberg-Yi", "MC-Flex"]] +
                     [len(only), by["B"], by["D"] + by["E"]])
        for r in only:
            pass
    pair_algos = ["EVD-full", "EVD", "ECDF", "Gu-Easwaran", "Ekberg-Yi", "MC-Flex"]
    allrows = [r for (ph, rows) in all_rows_by_setting for r in rows]
    prow = []
    for x in pair_algos:
        rec = {"X": x}
        for y in pair_algos:
            rec[y] = sum(int(r[x]) and not int(r[y]) for r in allrows)
        prow.append(rec)
    csvio.write_rows(cfg.path("E14", "pairwise.csv"), prow)
    tm = {a: (float(np.mean([float(r[a + ":time"]) for r in allrows])) * 1000,
              float(np.max([float(r[a + ":time"]) for r in allrows])) * 1000) for a in E14_ALGOS}
    csvio.write_rows(cfg.path("E14", "time.csv"), [{"algorithm": a, "mean_ms": round(tm[a][0], 3),
                                                     "max_ms": round(tm[a][1], 1)} for a in E14_ALGOS])
    by_test = {t: sum(1 for r in allrows if r.get("EVD-full:test") == t) for t in "ABCDEF"}
    joint_b = sum(1 for r in allrows if r.get("EVD-full:test") == "B" and not int(r["EVD"]))
    csvio.write_rows(cfg.path("E14", "by_test.csv"), [{**by_test, "B_joint_only": joint_b,
                                                       "total": len(allrows), "violations": viol_total}])
    csvio.write_rows(cfg.path("E14", "weighted.csv"), wrows)
    csvio.write_rows(cfg.path("E14", "evd_only.csv"), only_rows or [{"P_HC": "", "U_B": "", "set": "", "test": ""}])
    n_txt = f"{len(U14) * n_sets:,}".replace(",", "\\,")
    tex = "\n\n".join([
        pgf.subfigures(panels, "Comparison with the deadline tunings based on the joint condition of Easwaran "
                       "(integer periods in $[5,100]$, $U_B\\ge0.80$). The utilization-based tests admit far fewer "
                       "task sets in this range; Table~\\ref{tab:e14} lists the weighted schedulability of MC-Flex, "
                       "the best of them.", "fig:e14", per_row=2,
                       xlabel="Utilization $U_B$", ylabel="Schedulable task sets (\\%)",
                       xtick=[0.8, 0.85, 0.9, 0.95, 0.99], xmin=0.8, xmax=0.99, ymin=60, legend_pos="south west"),
        pgf.table(["$P_{HC}$", "Sets", "$W$ EVD", "$W$ ECDF", "$W$ GE", "$W$ EY",
                   "$W$ MC-Flex", "EVD only", "Test~B", "Tests~D/E"], trows,
                  f"Integer setting ({n_txt} task sets per row): weighted schedulability $W$ of EVD, ECDF, "
                  "Gu--Easwaran (GE), Ekberg--Yi (EY), and MC-Flex, task sets admitted by "
                  "EVD and by none of the other algorithms, and task sets admitted by Test~B and by Tests~D or~E "
                  "of EVD.", "tab:e14"),
    ])
    log(cfg, f"E14: task sets admitted by another algorithm but rejected by EVD: {viol_total}")
    files = _write(cfg, "E14", out, tex)
    if cfg.png:
        plots.panels_png(cfg.path("E14", "preview.png"), [(t.replace("\\%", "%").replace("\\textit{HC}", "HC"), s_)
                                                          for t, s_ in panels], "U_B", "% schedulable", per_row=2)
    return files


E15_ALGOS = ["EVD-full", "EVD", "ECDF", "Gu-Easwaran", "Ekberg-Yi", "MC-Flex", "EDF-VD", "EDF-AD"]
U15 = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.975]


def _full_compare(cfg: RunConfig, exp: str, n: int, pool=None):
    """Complete EVD (Tests A-E) versus ECDF, Gu-Easwaran, Ekberg-Yi and the EDF-VD
    family on the default generator of Section 8.2 with integer time (1 time unit =
    1 ms, i.e. resolution 1): n tasks, P_HC = 0.5, CF in [2, 4], log-uniform
    periods in [10, 1000]."""
    gen = BASE.with_(n=n, resolution=1)
    n_sets = cfg.n_sets
    log(cfg, f"{exp}: n={n}, {n_sets} task sets per point, U_B in {U15}")
    res = {}
    for u in U15:
        t0 = time.time()
        res[u] = evaluate_point_chunked(cfg, Point(gen.with_(u_b=u)), E15_ALGOS, n_sets, pool,
                                        chunk=max(10, min(50, n_sets // 4)), label=f"U_B={u}")
        acc = {a: sum(int(r[a]) for r in res[u]) for a in E15_ALGOS}
        log(cfg, f"  {u}: {acc}  ({time.time() - t0:.1f}s)")
    cnt = counts(res, E15_ALGOS)
    rows_all = [r for u in U15 for r in res[u]]
    out = [{"U_B": u, **cnt[u]} for u in U15]
    others = [a for a in E15_ALGOS if a not in ("EVD-full", "EVD")]
    wrows, viol = [], 0
    for a in E15_ALGOS:
        w = weighted_schedulability(U15, [cnt[u][a] / n_sets for u in U15])
        v = sum(int(r[a]) and not int(r["EVD-full"]) for r in rows_all)
        if a != "EVD-full":
            viol += v
        wrows.append({"algorithm": a, "accepted": sum(int(r[a]) for r in rows_all), "W": round(w, 4),
                      "accepted_by_X_not_EVD": v,
                      "accepted_by_EVD_not_X": sum(int(r["EVD-full"]) and not int(r[a]) for r in rows_all),
                      "mean_ms": round(float(np.mean([float(r[a + ":time"]) for r in rows_all])) * 1000, 3),
                      "max_ms": round(float(np.max([float(r[a + ":time"]) for r in rows_all])) * 1000, 1),
                      "budget_hits": sum(int(r.get(a + ":budget") or 0) for r in rows_all)})
    pair_algos = ["EVD-full", "EVD", "ECDF", "Gu-Easwaran", "Ekberg-Yi", "MC-Flex"]
    prow = [{"X": x, **{y: sum(int(r[x]) and not int(r[y]) for r in rows_all) for y in pair_algos}}
            for x in pair_algos]
    only = [{"U_B": r["u_b"], "set": r["set"], "test": r.get("EVD-full:test", "")}
            for r in rows_all if int(r["EVD-full"]) and not any(int(r[a]) for a in others)]
    by = {t: sum(1 for r in rows_all if r.get("EVD-full:test") == t) for t in "ABCDEF"}
    by["B_joint_only"] = sum(1 for r in rows_all if r.get("EVD-full:test") == "B" and not int(r["EVD"]))
    by.update({"total": len(rows_all), "violations": viol, "n": n})
    csvio.write_rows(cfg.path(exp, "weighted.csv"), wrows)
    csvio.write_rows(cfg.path(exp, "pairwise.csv"), prow)
    csvio.write_rows(cfg.path(exp, "by_test.csv"), [by])
    csvio.write_rows(cfg.path(exp, "necessary.csv"),
                     [{"U_B": u, "U_B_le_1": sum(float(r["u_b"]) <= 1 for r in res[u]),
                       "mean_actual_U_B": round(float(np.mean([float(r["u_b"]) for r in res[u]])), 4)} for u in U15])
    csvio.write_rows(cfg.path(exp, "evd_only.csv"), only or [{"U_B": "", "set": "", "test": ""}])
    lab = {"EVD-full": "EVD", "EVD": "EVD (Tests A--C)", "Ekberg-Yi": "Ekberg--Yi", "Gu-Easwaran": "Gu--Easwaran"}
    series = {lab.get(a, a): [(u, 100.0 * cnt[u][a] / n_sets) for u in U15]
              for a in ["EVD-full", "ECDF", "Gu-Easwaran", "EVD", "Ekberg-Yi", "MC-Flex"]}
    W = {w["algorithm"]: w["W"] for w in wrows}
    tex = "\n\n".join([
        pgf.figure(series, f"Complete EVD versus the deadline tunings on the default generator with integer "
                   f"time ($n={n}$).", f"fig:{exp.lower()}", xlabel="Utilization $U_B$",
                   ylabel="Schedulable task sets (\\%)", xtick=[0.7, 0.8, 0.9, 0.975], xmin=0.7, xmax=0.975,
                   ymin=0, legend_pos="south west"),
        pgf.table(["Algorithm", "Admitted", "$W$", "Rejected by EVD", "Mean (ms)", "Max (ms)", "Budget"],
                  [[lab.get(w["algorithm"], w["algorithm"]), w["accepted"], f"{w['W']:.4f}",
                    w["accepted_by_X_not_EVD"], w["mean_ms"], w["max_ms"], w["budget_hits"]] for w in wrows],
                  f"Default generator with integer time, $n={n}$ ({len(rows_all)} task sets): admitted task sets, "
                  "weighted schedulability $W$ over $U_B\\in\\{0.70,\\ldots,0.975\\}$, task sets admitted by the "
                  "algorithm but rejected by EVD, admission time per task set, and task sets rejected because an "
                  "analysis budget was exceeded.", f"tab:{exp.lower()}"),
    ])
    log(cfg, f"{exp}: task sets admitted by another algorithm but rejected by EVD: {viol}; EVD only: {len(only)}")
    return _write(cfg, exp, out, tex)


def e15(cfg: RunConfig, pool=None):
    return _full_compare(cfg, "E15", 10, pool)


def e16(cfg: RunConfig, pool=None):
    return _full_compare(cfg, "E16", 20, pool)


EXPERIMENTS = {"E1": e1, "E2": e2, "E3": e3, "E4": e4, "E5": e5, "E6": e6, "E7": e7,
               "E8": e8, "E9": e9, "E10": e10, "E11": e11, "E12": e12, "E13": e13,
               "E14": e14, "E15": e15, "E16": e16}
