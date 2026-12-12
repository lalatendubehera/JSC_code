# EVD: implementation and experiments

Reproducible implementation of the admission control and of all experiments (Section 8) of the paper
*"EVD: An Efficient Virtual Deadline Algorithm for Mixed-criticality Systems"*.

The package contains:

* the offline admission control of **EVD** (Algorithm 1, Tests A–F);
* the compared tests: **EDF-VD**, **EDF-AD** (and EDF-AD-E), **MC-Flex**, the deadline tuning of
  **Ekberg and Yi**, and the joint-condition tunings **ECDF** (Easwaran) and **Gu–Easwaran**;
* Easwaran's joint condition (J) in C, compiled automatically, with an equivalent NumPy/CuPy backend
  for GPUs;
* a discrete-event simulator of the runtime rules R1–R4;
* the experiments E1–E16, all results used in the paper (including the raw data of every task set),
  and the scripts that turn them into the figures and tables of Section 8;
* unit tests and validation scripts.

All commands are run from this folder. Use `python3`; on macOS, `python` may not exist.
In the zsh shell of macOS, do not paste the `# ...` comments of the command lines below.

---

## 1. Quick start

### 1.1 Install (about 1 minute)

Requirements:

* Python 3.9 or later;
* a C compiler (`cc`, `gcc`, or `clang`); on macOS, run `xcode-select --install` once if `cc --version` fails;
* Linux or macOS (on Windows, use WSL2).

```bash
python3 -m pip install -r requirements.txt
```

`requirements.txt` installs `numpy` (required), `matplotlib` (optional, PNG previews), and
`pytest` (optional, tests).

### 1.2 Reproduce all figures and tables of Section 8 from the stored results (seconds)

```bash
python3 make_section8_figures.py --results results --out results/section8_figures.tex
```

`results/section8_figures.tex` holds every figure and table of Section 8, one block per float,
each preceded by a comment such as `% ---- e1 ----` and carrying the label used in the paper
(`fig:e1`, `tab:e14`, ...). The blocks need only `tikz`, `pgfplots`, `adjustbox`, and `subcaption`,
which the paper already loads.

### 1.3 Check the implementation (about 3 minutes)

```bash
python3 -m pytest -q tests                  # expected: 35 passed
python3 validation/witnesses.py             # the witness task sets of Lemmas 15-17 and their verdicts
python3 validation/stress_soundness.py      # search for a counterexample to soundness (about 1 minute)
```

`stress_soundness.py` simulates task sets admitted by EVD under adversarial job patterns and counts
every deadline miss. Its expected last line is `RESULT: no counterexample found`. The `negative`
mode shows that the same harness finds misses for configurations that EVD rejects.

---

## 2. Experiments and where they appear in the paper

| Exp. | Paper | Content | Parameters |
|---|---|---|---|
| E1 | Sec. 8.3, Fig. 2 | schedulable task sets (%) vs number of task sets | n = 10, U_B = 0.9 |
| E2 | Sec. 8.3 | schedulable task sets vs U_B | n = 20, U_B = 0.05…0.95 |
| E3 | Sec. 8.3 | schedulable task sets vs n | n = 10, 20, 30, 40, U_B = 0.9 |
| E4 | Sec. 8.3 | effect of the criticality factor | CF = 2, 3, 4 (fixed), n = 10 |
| E5 | Sec. 8.3 | effect of the share of HC tasks | P_HC = 0.4…0.9, n = 10 |
| E6 | Sec. 8.3 | weighted schedulability vs n, CF, P_HC | U_B = 0.05…0.95 |
| E12 | Sec. 8.3 | stress test with U_HC^HC close to 1 | U_HC^HC = 0.90…0.99 |
| E13 | Sec. 8.4 | comparison with the deadline tuning of Ekberg and Yi | n = 10; µs WCETs with 1 ms steps, and integer ms |
| E14 | Sec. 8.5 | complete EVD vs ECDF and Gu–Easwaran on the generator of Easwaran | integer periods 5–100 ms, P_HC = 0.5 and 0.7, U_B = 0.30…0.99, 5000 sets per point |
| E15 | Sec. 8.5 | complete EVD vs ECDF, Gu–Easwaran, Ekberg–Yi, MC-Flex, EDF-VD, EDF-AD on the default generator with integer ms | n = 10, U_B = 0.70…0.975, 1000 sets per point |
| E16 | Sec. 8.5 | as E15 | n = 20 |
| E7 | Sec. 8.6 | empirical check of the dominance theorem on all cached task sets | run after the others |
| E8 | Sec. 8.7 | ablation: Tests A+B without C, Test A or B alone, α1–α3 only, K = 12…240 | n = 10 |
| E9 | Sec. 8.8 | runtime: HC misses (expected 0) and LC deadline-miss ratio, EVD vs EDF-VD | U_B = 0.5…0.95, overrun probability 0.3/0.5/0.7 |
| E10 | Sec. 8.8 | task sets admitted only by EVD, executed with EDF-VD's virtual deadlines | U_B = 0.5…0.95 |
| E11 | Sec. 8.9 | admission-control time vs n and period range | n = 10…40, periods up to 10^8 ms |

Unless varied, the defaults are n = 10, U_B = 0.9, P_HC = 0.5, CF uniform in [2, 4], periods
log-uniform integers in [10, 1000] ms expressed in µs, and K = 120.

**Which EVD is evaluated where.** Outside Section 8.5, EVD is evaluated with Tests A–C (labelled
"EVD (Tests A–C)" in the figures): at the microsecond granularity of the default generator, the joint
condition (J) needs about 4·10^12 pairs per check. In Section 8.5 (E14–E16), all parameters are
integers in ms and EVD runs all Tests A–F (`EVD-full` in the result files).

---

## 3. Re-running the experiments

The results of the paper are already in `results/`. Re-running is optional.

| What | Command | Time (approx.) |
|---|---|---|
| E1–E14 | `./make_figures.sh` | E1–E13 about 70 min on 2 cores; E14 about 3 CPU-hours |
| smoke test | `./make_figures.sh --quick` (50 sets per point, written to `results-quick/`) | a few minutes |
| selected experiments | `python3 run_experiments.py --exp E2 E4 --jobs 8 --out results` | |
| E15, E16 | `./run_cpu.sh E15 E16` (see `RUN_ME.md`) or `./run_gpu.sh E15 E16` (NVIDIA GPU, see `RUN_ME_GPU.md`) | E15 about 4 h, E16 about 20 h on 10 cores |
| Test F on E15/E16 | `./run_test_f.sh` (see `RUN_TEST_F.md`), then `python3 merge_test_f.py` | E15 about 1 h, E16 several hours |
| E7 (dominance check) | `python3 run_experiments.py --exp E7 --out results` | minutes; run after the others |

`make_figures.sh` runs `run_experiments.py --exp all` (E1–E14, with E7 last) followed by
`make_section8_figures.py`. E15 and E16 are long and are started explicitly.

**Resuming and caching.** Per-task-set results are cached in `results/cache/`. An interrupted run
resumes where it stopped when the same command is started again, and re-running an experiment on the
stored cache rebuilds its outputs in seconds without recomputing anything. To recompute from
scratch, use another `--out` folder.

**Reproducibility.** Every task set is generated from its own random stream
`SeedSequence([seed, data-point key, set index])` with master seed 2026, so the results are identical
on every machine and for any number of worker processes.

### Options of `run_experiments.py`

| Option | Default | Meaning |
|---|---|---|
| `--exp` | `all` | experiments to run (`E1` … `E16`, or `all` for E1–E14) |
| `--sets` | 1000 | task sets per data point |
| `--jobs` | number of cores − 1 | worker processes |
| `--seed` | 2026 | master seed |
| `--out` | `results` | output folder |
| `--K` | 120 | grid resolution of EVD's candidate set |
| `--max-points` | 2 000 000 | interval lengths per demand-bound check (exceeding it rejects, which is safe) |
| `--sim-sets` | 100 | task sets per point in E9 and E10 |
| `--sim-runs` | 5 | random workloads per task set in E9 and E10 |
| `--quick` | – | 50 sets per point, 10 simulated sets, 2 runs |
| `--no-png` | – | skip the matplotlib previews |
| `--list` | – | list E1–E14 and exit |

---

## 4. Outputs

```
results/
  E1/ ... E16/
    summary.csv       numbers behind the figure or table (one row per data point)
    weighted.csv      weighted schedulability, admission times, budget hits (E14-E16)
    pairwise.csv      task sets admitted by one algorithm and rejected by another (E14-E16)
    by_test.csv       which test of EVD admitted each task set (E14-E16)
    evd_only.csv      task sets admitted by EVD and by no other algorithm (E14-E16)
    necessary.csv     task sets with U_B <= 1 per data point (E15, E16)
    figure.tex        pgfplots figure(s) and LaTeX table(s)
    preview.png       matplotlib preview
  testF/              Test F results on the E15/E16 task sets (one JSON line per task set)
  cache/              raw per-task-set results, reused across experiments and runs
  section8_figures.tex  all figures and tables of Section 8
```

---

## 5. Task-set generation (Section 8.2)

1. UUniFast splits utilization 1 into n weights w_i.
2. round(P_HC · n) random tasks are HC (at least one HC and one LC task).
3. HC tasks get CF_i (uniform in [2, 4] or fixed); LC tasks get CF_i = 1.
4. The weights are scaled by U_B / max(1, Σ_HC CF_i w_i), so that
   U_B = max(U_LC^LC + U_HC^LC, U_HC^HC) is met exactly.
5. Periods T_i are log-uniform integers in [10, 1000] ms, in ticks of 1 µs.
6. C_i(LC) = max(1, round(w_i T_i)) and C_i(HC) = max(C_i(LC), round(CF_i C_i(LC))).
7. A task set with some C_i(HC) > T_i is discarded and regenerated.

E15 and E16 use the same generator with ticks of 1 ms. Rounding the WCETs to whole milliseconds
raises the utilization of tasks with short periods, so the actual U_B can exceed the target; the
files `necessary.csv` count the task sets with U_B ≤ 1, which is necessary for every algorithm.
E14 uses the integer generator of Easwaran (`generate_taskset_incremental`).

---

## 6. Implemented admission tests

| Algorithm | Source | Implementation |
|---|---|---|
| EVD | Algorithm 1 of the paper: Test A (utilization, fixed-mode HC tasks); Test B (optimal common scaling factor by binary search, demand bounds of Ekberg and Yi, joint check (J) if (B2) fails); Test C (tuning of Ekberg and Yi); Tests D and E (ECDF and Gu–Easwaran, both readings); Test F (Tests D and E started from common scaling factors). `EVD` = Tests A–C, `EVD-full` = Tests A–F | `mcsched/analysis/evd.py`, `evd_ext.py`, `dbf.py`, `ekberg_yi.py`, `joint.py`, `easwaran.py` |
| ECDF | Easwaran, RTSS 2013: joint test (Theorem 2) and deadline tuning; admitted if either reading of the candidate selection admits | `mcsched/analysis/easwaran.py`, `joint.py`, `_joint.c` |
| Gu–Easwaran | Gu and Easwaran, ACM TECS 2017, TuneMode(2) with the joint test; admitted if either order of the candidate selection admits | `mcsched/analysis/easwaran.py` |
| EDF-VD | Baruah et al., ECRTS 2012 | `mcsched/analysis/edfvd.py` |
| MC-Flex | Lee and Lee, IEEE TC 2022, Theorems 2 and 3 | `mcsched/analysis/mcflex.py` |
| EDF-AD | Lee et al. (MC-ADAPT), ACM TECS 2017, Theorem 5.10 | `mcsched/analysis/edfad.py` |
| EDF-AD-E | MC-ADAPT, Theorem 6.5 | `mcsched/analysis/edfad.py` |
| Ekberg–Yi | Ekberg and Yi, ECRTS 2012 / Real-Time Systems 2014, greedy deadline tuning | `mcsched/analysis/ekberg_yi.py` |

**Shared implementations.** Test C of EVD and the tuning of Ekberg and Yi share one implementation
and one budget (at most 20 000 iterations and 5·10^8 inspected interval lengths in total), so they
always take identical decisions; the time unit of the tuning is 1 ms. Tests D–F of EVD and the
baselines ECDF and Gu–Easwaran share one implementation of (J), which inspects at most 4·10^8 pairs
per evaluation. Exceeding a budget leads to a rejection, which is safe.

**Demand-bound checks.** Conditions (B1) and (B2) are checked on the finite sets of interval lengths
of the paper's finite-check lemma. They are cross-checked in the unit tests against an implementation
in exact rational arithmetic.

### Joint condition (J) and its C implementation

`mcsched/analysis/_joint.c` implements Theorem 2 of Easwaran (RTSS 2013) for implicit deadlines and
integer virtual deadlines. It is compiled on first use with the system C compiler
(the variable `CC` selects another one). Only the pairs (t1, t2) within the horizons of the paper's
horizon lemma are checked, and the test is applied only if both scenario utilizations are below 1.
The unit tests check that Easwaran's Theorem 3 ((B2) implies (J)) holds on random task sets, that no
pair beyond the horizons is violated, and that adversarial simulations of configurations certified by
(J) but not by (B2) show no HC deadline miss.

**Backends.** `EVD_JOINT_BACKEND=c` (default), `numpy`, or `cupy` (GPU) selects the implementation
of the large searches; `python3 validation/check_backend.py` compares a backend with the C code
(expected: 0 differences).

---

## 7. Runtime simulator (E9, E10, validation)

`mcsched/sim/simulator.py` implements rules R1–R4: EDF on the effective deadlines, a system-wide
scenario switch at the first instant at which an HC job of a non-fixed task exceeds its LC WCET,
discarding of all LC jobs at the switch, and fixed-mode tasks that keep their original deadlines and
never trigger the switch. With a common scaling factor and no fixed-mode tasks, it is exactly the
EDF-VD runtime. Workloads are periodic (synchronous, worst-case execution) or sporadic (extra delay
uniform in [0, 0.5 T_i] with probability 0.3); each HC job overruns with a given probability. For the
LC-service metric of E9, the simulator can return to the LC scenario at the first idle instant after a
switch (`switch_back=True`); HC deadline misses are also validated in the paper's model without
switch-back.

---

## 8. Package layout

```
run_experiments.py              command-line entry point for E1-E16
make_section8_figures.py        builds all figures and tables of Section 8 from results/
make_figures.sh                 runs E1-E14 and builds the figures
run_cpu.sh, run_gpu.sh          runners for E15/E16 (CPU or NVIDIA GPU); RUN_ME.md, RUN_ME_GPU.md
run_test_f.py, run_test_f.sh    Test F on stored E15/E16 results; RUN_TEST_F.md
merge_test_f.py                 merges Test F results into the cache
pack_results.sh                 zips results for sending
mcsched/model.py                task model and utilizations (Section 3)
mcsched/generator.py            task-set generators (Section 8.2)
mcsched/analysis/               admission tests (EVD incl. Test F, EDF-VD, MC-Flex, EDF-AD, EDF-AD-E,
                                Ekberg-Yi, ECDF, Gu-Easwaran), demand bounds, joint condition
mcsched/sim/                    workload generator and runtime simulator
mcsched/experiments/            definitions of E1-E16 and the shared runner
mcsched/output/                 CSV, pgfplots/LaTeX, and matplotlib output
validation/witnesses.py         witness task sets Gamma*, W1, W2, W3 and their verdicts
validation/stress_soundness.py  counterexample search for the soundness of EVD
validation/check_backend.py     NumPy/CuPy backend of (J) vs the C implementation
tests/                          unit tests (pytest)
results/                        all results used in the paper
```

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `python: command not found` | use `python3` |
| `ERROR: file or directory not found: #` | the shell received a comment; copy the command without `# ...` |
| `No C compiler found` | macOS: `xcode-select --install`; Linux: install `gcc` |
| a long run was interrupted | start the same command again; finished chunks are reused |
| GPU out of memory (`run_gpu.sh`) | lower `JOBS` or `EVD_JOINT_BLOCK` (see `RUN_ME_GPU.md`) |
