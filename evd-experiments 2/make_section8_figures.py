# created by Dr. Lalatendu Behera
"""Compose the figures and tables of Section 8 from results/*/summary.csv.

Usage:  python make_section8_figures.py [--results results] [--out section8_figures.tex]

Writes one .tex file with all figure/table environments (labels fig:e*/tab:e*)
in the order in which they appear in Section 8.
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

from mcsched.output import pgf

ALGS = ["EVD", "MC-Flex", "EDF-AD", "EDF-VD"]
UT = [0.1, 0.3, 0.5, 0.7, 0.9]
UAX = dict(xlabel="Utilization $U_B$", xtick=UT, xmin=0.05, xmax=0.95, ymin=0)


def rows(res, exp):
    with open(os.path.join(res, exp, "summary.csv"), newline="") as f:
        return list(csv.DictReader(f))


def series(rs, xkey, algs=ALGS, flt=lambda r: True, scale=1.0):
    return {a: [(float(r[xkey]), float(r[a]) * scale) for r in rs if flt(r)] for a in algs}



def full_compare_floats(R, e):
    """Figure and table of E15/E16 (complete EVD vs the joint-test tunings on the
    default generator with integer time), including the necessary condition U_B <= 1."""
    import csv
    rd = lambda name: list(csv.DictReader(open(os.path.join(R, e, name))))
    summ, wt = rd("summary.csv"), {r["algorithm"]: r for r in rd("weighted.csv")}
    nec = {round(float(r["U_B"]), 3): int(r["U_B_le_1"]) for r in rd("necessary.csv")}
    n = int(rd("by_test.csv")[0]["n"])
    us = [round(float(r["U_B"]), 3) for r in summ]
    N = {u: sum(int(r[a]) for a in ["EVD-full"]) for u, r in zip(us, summ)}
    sets = int(rd("by_test.csv")[0]["total"]) // len(us)
    st = [("EVD-full", "EVD", "color=blue, mark=*"), ("ECDF", "ECDF", "color=red, mark=x"),
          ("Gu-Easwaran", "Gu--Easwaran", "color=orange, mark=+"),
          ("EVD", "EVD (Tests A--C)", "color=green!60!black, mark=diamond*"),
          ("Ekberg-Yi", "Ekberg--Yi", "color=violet, mark=pentagon*"),
          ("MC-Flex", "MC-Flex", "color=brown, mark=square*")]
    co = lambda pts: " ".join(f"({x:g},{y:.4g})" for x, y in pts)

    def ax(rows, ylabel, ymin, ymax, legend, xs=us):
        L = ["\\begin{tikzpicture}", "  \\begin{axis}[", f"    xlabel={{Target utilization $U_B$}}, ylabel={{{ylabel}}},",
             "    legend style={font=\\scriptsize, at={(0.5,-0.22)}, anchor=north, legend columns=2},",
             "    grid=major, grid style={draw=black!10}, xticklabel style={/pgf/number format/precision=3},",
             f"    ymin={ymin}, ymax={ymax}, xmin={xs[0]}, xmax={xs[-1]}, xtick={{0.7,0.8,0.9,0.975}}", "  ]"]
        names = []
        for style, name, pts in rows:
            L.append(f"    \\addplot[{style}, thick, mark size=1.8pt] coordinates {{{co(pts)}}};")
            names.append("{" + name + "}")
        L += ["    \\legend{" + ",".join(names) + "}", "  \\end{axis}", "\\end{tikzpicture}"]
        return "\n".join(L)

    left = [("black, dashed, mark=none", "$U_B\\le 1$ (necessary)", [(u, 100 * nec[u] / sets) for u in us])]
    left += [(sty, lab, [(u, 100 * int(r[a]) / sets) for u, r in zip(us, summ)]) for a, lab, sty in st]
    right = [(sty, lab, [(u, 100 * int(r[a]) / nec[u]) for u, r in zip(us, summ)]) for a, lab, sty in st[:4]]
    lo = min(p[1] for _, _, pts in right for p in pts)
    sub = lambda body, cap, lab: "\n".join(["\\begin{subfigure}[b]{0.48\\textwidth}", "\\begin{adjustbox}{width=\\linewidth}",
                                            body, "\\end{adjustbox}", f"\\caption{{{cap}}}", f"\\label{{{lab}}}", "\\end{subfigure}"])
    fig = "\n".join(["\\begin{figure*}[!htbp]", "\\centering",
        sub(ax(left, "Schedulable task sets (\\%)", 0, 100, "south west"), "All generated task sets", f"fig:{e.lower()}:0"),
        "\\hfill",
        sub(ax(right, "Admitted among sets with $U_B\\le 1$ (\\%)", int(lo // 5 * 5), 100, "south west"),
            "Task sets that satisfy the necessary condition $U_B\\le 1$", f"fig:{e.lower()}:1"),
        f"\\caption{{Complete EVD versus the joint-test tunings on the default generator with integer time ($n={n}$, "
        f"{sets} task sets per point). Because WCETs are rounded to whole milliseconds, the actual $U_B$ of a task set "
        "can exceed the target; the dashed line gives the task sets with $U_B\\le 1$, an upper bound for every algorithm.}",
        f"\\label{{fig:{e.lower()}}}", "\\end{figure*}"])
    lab = {"EVD-full": "EVD", "EVD": "EVD (Tests A--C)", "Ekberg-Yi": "Ekberg--Yi", "Gu-Easwaran": "Gu--Easwaran"}
    tot_nec = sum(nec.values())
    th = lambda x: f"{x:,}".replace(",", "\\,")
    rows = []
    for a in ["EVD-full", "ECDF", "Gu-Easwaran", "EVD", "Ekberg-Yi", "MC-Flex", "EDF-VD", "EDF-AD"]:
        w = wt[a]
        rows.append(" & ".join([lab.get(a, a), f"{int(w['accepted']):,}".replace(",", "\\,"),
                                f"{100 * int(w['accepted']) / tot_nec:.1f}", f"{float(w['W']):.4f}",
                                w["accepted_by_X_not_EVD"], f"{int(w['accepted_by_EVD_not_X']):,}".replace(",", "\\,"),
                                f"{float(w['mean_ms']):.1f}" if float(w['mean_ms']) >= 0.1 else "$<0.1$",
                                f"{float(w['max_ms']) / 1000:.1f}" if float(w['max_ms']) >= 100 else "$<0.1$"]) + " \\\\")
    tab = "\n".join(["\\begin{table}[!htbp]", "\\centering",
        f"\\caption{{Default generator with integer time, $n={n}$ ({th(int(rd('by_test.csv')[0]['total']))} task sets, "
        f"{th(tot_nec)} of them with $U_B\\le 1$): admitted task sets, their share among the task sets with $U_B\\le 1$, weighted "
        "schedulability $W$ over the target utilizations, task sets admitted by the algorithm and rejected by EVD (X$\\setminus$EVD) "
        "and vice versa (EVD$\\setminus$X), and mean and maximum admission time per task set}",
        f"\\label{{tab:{e.lower()}}}", "\\begin{tabular}{lrrrrrrr}", "\\toprule",
        "Algorithm & Admitted & \\% of $U_B\\le1$ & $W$ & X$\\setminus$EVD & EVD$\\setminus$X & Mean (ms) & Max (s) \\\\", "\\midrule",
        *rows, "\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return fig, tab

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="section8_figures.tex")
    a = ap.parse_args()
    R = a.results
    nsets = int(float(rows(R, "E2")[0]["EVD"]))
    ylab = f"Schedulable task sets (out of {nsets})"
    out = {}

    r = rows(R, "E1")
    out["e1"] = pgf.figure(series(r, "task_sets"),
        "Percentage of schedulable task sets for an increasing number of generated task sets ($n=10$, $U_B=0.9$).",
        "fig:e1", xlabel="Number of task sets", ylabel="Schedulable task sets (\\%)",
        xtick=[int(float(x["task_sets"])) for x in r], ymin=0, ymax=100, legend_pos="north east")

    out["e2"] = pgf.figure(series(rows(R, "E2"), "U_B"),
        "Number of schedulable task sets for different utilizations $U_B$ ($n=20$).",
        "fig:e2", ylabel=ylab, legend_pos="south west", **UAX)

    r = rows(R, "E3")
    out["e3"] = pgf.figure(series(r, "n"),
        "Number of schedulable task sets for different numbers of tasks per task set ($U_B=0.9$).",
        "fig:e3", xlabel="Number of tasks in a task set", ylabel=ylab,
        xtick=[int(x["n"]) for x in r], ymin=0, ymax=1050, legend_pos="north east",
        extra="legend style={at={(0.97,0.68)},anchor=east}")

    r = rows(R, "E4")
    panels = [(f"CF $={cf:g}$", series(r, "U_B", flt=lambda x, cf=cf: float(x["CF"]) == cf))
              for cf in (2.0, 3.0, 4.0)]
    out["e4"] = pgf.subfigures(panels,
        "Number of schedulable task sets for different utilizations $U_B$ at a fixed criticality factor "
        "CF $\\in\\{2,3,4\\}$ ($n=10$).", "fig:e4", per_row=3, ylabel=ylab, legend_pos="south west", **UAX)

    r = rows(R, "E5")
    panels = [(f"{int(round(100 * p))}\\%", series(r, "U_B", flt=lambda x, p=p: abs(float(x["P_HC"]) - p) < 1e-9))
              for p in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
    out["e5"] = pgf.subfigures(panels,
        "Number of schedulable task sets for a varying percentage of \\textit{HC} tasks, from 40\\% to 90\\% ($n=10$).",
        "fig:e5", per_row=3, ylabel=ylab, legend_pos="south west", **UAX)

    r = rows(R, "E6")
    xl = {"n": "Number of tasks $n$", "CF": "Criticality factor CF", "P_HC": "Fraction of \\textit{HC} tasks"}
    panels = []
    for g in ("n", "CF", "P_HC"):
        rr = [x for x in r if x["param"] == g]
        panels.append((xl[g], {al: [(float(x["value"]), float(x[al])) for x in rr] for al in ALGS}))
    out["e6"] = pgf.subfigures(panels,
        "Weighted schedulability over $U_B\\in[0.05,0.95]$ as a function of (a) the number of tasks, "
        "(b) the criticality factor, and (c) the fraction of \\textit{HC} tasks.",
        "fig:e6", per_row=3, xlabel="Parameter value", ylabel="Weighted schedulability",
        ymin=0.6, ymax=1.0, legend_pos="south west")

    r = rows(R, "E12")
    panels = []
    for uhh in sorted({float(x["U_HC_HC"]) for x in r}):
        panels.append((f"$U_{{HC}}^{{HC}}(\\Gamma)={uhh:g}$",
                       series(r, "U_LC_scenario", flt=lambda x, u=uhh: abs(float(x["U_HC_HC"]) - u) < 1e-9)))
    out["e12"] = pgf.subfigures(panels,
        "Number of schedulable task sets when the \\textit{HC}-scenario utilization is close to one ($n=10$).",
        "fig:e12", per_row=2, xlabel="$U_{LC}^{LC}(\\Gamma)+U_{HC}^{LC}(\\Gamma)$", ylabel=ylab,
        xtick=[0.3, 0.5, 0.7, 0.9], ymin=0, legend_pos="south west")

    with open(os.path.join(R, "E7", "figure.tex")) as f:
        out["e7"] = f.read().strip()

    r = rows(R, "E8")
    names = {"EVD": "EVD", "EVD-AB": "Tests A and B", "EVD-A": "Test A only", "EVD-B": "Test B only",
             "EVD-util": "$\\alpha_1,\\alpha_2,\\alpha_3$ only"}
    s1 = {names[v]: [(float(x["U_B"]), float(x[v])) for x in r] for v in names}
    s2 = {f"Test {t}": [(float(x["U_B"]), float(x["EVD_by_" + t])) for x in r] for t in "ABC"}
    out["e8"] = pgf.subfigures([("EVD variants", s1), ("Admissions by test", s2, {"legend_pos": "at=(0.03,0.5)"})],
        "Ablation study ($n=10$): (a) acceptance of EVD and of restricted variants; "
        "(b) number of task sets admitted by Test~A, Test~B, and Test~C within EVD.",
        "fig:e8", per_row=2, ylabel=ylab, legend_pos="south west", **UAX)
    with open(os.path.join(R, "E8", "figure.tex")) as f:
        t = f.read()
    tab = t[t.index("\\begin{table}"):]
    out["e8t"] = tab.replace("\\label{tab:ablation}", "\\label{tab:e8}")

    r = rows(R, "E9")
    panels = []
    for p in sorted({x["p_overrun"] for x in r}):
        panels.append((f"Overrun probability ${p}$",
                       {al: [(float(x["U_B"]), float(x["lc_dmr_common_sets"])) for x in r
                             if x["p_overrun"] == p and x["algorithm"] == al] for al in ("EVD", "EDF-VD")}))
    out["e9"] = pgf.subfigures(panels,
        "DMR of \\textit{LC} jobs (discarded or late) on the task sets admitted by both EVD and EDF-VD, "
        "for different probabilities of an \\textit{HC} overrun.", "fig:e9", per_row=3,
        xlabel="Utilization $U_B$", ylabel="DMR of \\textit{LC} jobs",
        xtick=[0.5, 0.7, 0.9], ymin=0, legend_pos="north west")
    agg = defaultdict(lambda: [0, 0, 0, 0, 0])
    for x in r:
        k = x["U_B"]
        i = 0 if x["algorithm"] == "EVD" else 1
        if x["p_overrun"] == r[0]["p_overrun"]:
            agg[k][i] = int(x["admitted_sets"])
        agg[k][2 + i] += int(x["hc_jobs_model"]) + int(x["hc_jobs_switchback"])
        agg[k][4] += int(x["hc_misses_model"]) + int(x["hc_misses_switchback"])
    trows = [[u, v[0], v[1], f"{v[2]:,}".replace(",", "\\,"), f"{v[3]:,}".replace(",", "\\,"), v[4]]
             for u, v in sorted(agg.items(), key=lambda kv: float(kv[0]))]
    out["e9t"] = pgf.table(["$U_B$", "Admitted (EVD)", "Admitted (EDF-VD)", "\\textit{HC} jobs (EVD)",
                            "\\textit{HC} jobs (EDF-VD)", "\\textit{HC} misses"], trows,
                           "Runtime validation: simulated \\textit{HC} jobs of admitted task sets and observed "
                           "\\textit{HC} deadline misses (100 task sets per $U_B$, all overrun probabilities and "
                           "workloads).", "tab:e9")

    r = rows(R, "E11")
    def ms(v, sets=None):
        v = float(v)
        if sets is not None and int(sets) == 0:
            return "--"
        if v < 10:
            return f"{v:.2f}"
        if v < 1000:
            return f"{v:.1f}"
        return f"{v:,.0f}".replace(",", "\\,")
    trows = [[x["period_range"], x["n"], ms(x["EVD_mean_ms"]), ms(x["EVD_reachB_mean_ms"]), x["EVD_reachC_sets"],
              ms(x["EVD_reachC_mean_ms"], x["EVD_reachC_sets"]), ms(x["EVD_max_ms"]), x["EVD_budget_hits"],
              ms(x["EDF-VD_mean_ms"]), ms(x["MC-Flex_mean_ms"])] for x in r]
    out["e11"] = pgf.table(["Periods (ms)", "$n$", "EVD mean", "B/C path", "C sets", "C path", "EVD max",
                            "Budget", "EDF-VD", "MC-Flex"], trows,
                           "Offline admission-control time per task set in milliseconds ($U_B=0.8$, 200 task sets "
                           "per row). ``B/C path'' and ``C path'' are the mean times over the task sets for which "
                           "Test~B, respectively Test~C, is executed, and ``C sets'' is the number of such task sets "
                           "for Test~C; ``Budget'' is the number of task sets rejected because an analysis budget "
                           "was exceeded.", "tab:e11")

    with open(os.path.join(R, "E13", "figure.tex")) as f:
        out["e13"] = f.read().strip()

    with open(os.path.join(R, "E14", "figure.tex")) as f:
        out["e14"] = f.read().strip()
    for e in ("E15", "E16"):
        if os.path.exists(os.path.join(R, e, "summary.csv")):
            fig, tab = full_compare_floats(R, e)
            out[e.lower()] = fig
            out[e.lower() + "t"] = tab

    with open(a.out, "w") as f:
        for k, v in out.items():
            if k not in ("e14", "e15", "e15t", "e16", "e16t"):
                v = v.replace("\\legend{{EVD},", "\\legend{{EVD (Tests A--C)},")
            v = v.replace("{Ekberg-Yi}", "{Ekberg--Yi}")
            if k == "e1":
                v = v.replace("xtick={100,200,300,400,500,600,700,800,900,1000}", "xtick={200,400,600,800,1000}")
            f.write(f"% ---- {k} ----\n{v}\n\n")
    print(f"wrote {a.out} ({len(out)} floats)")


if __name__ == "__main__":
    main()
