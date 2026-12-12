# EVD – new experiments E15 / E16 (CPU version)

These two experiments compare the **complete EVD (Tests A–E)** with ECDF (Easwaran 2013),
Gu–Easwaran, Ekberg–Yi, MC-Flex, EDF-VD, EDF-AD and EVD restricted to Tests A–C, on the
**default task-set generator of Section 8** with integer time (1 time unit = 1 ms).

| Experiment | Tasks per set | U_B points | Task sets per point | Total sets |
|---|---|---|---|---|
| E15 (required) | n = 10 | 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.975 | 1000 | 7000 |
| E16 (optional) | n = 20 | same | 1000 | 7000 |

Below U_B = 0.70 every algorithm except EDF-VD/EDF-AD admits almost every set, so these points
are not repeated (E1 already covers 0.05–0.95).

## 1. Requirements

* Linux or macOS (on Windows use WSL2), Python ≥ 3.9, `gcc` (the joint test is compiled C;
  it is compiled automatically on first use).
* Check: `python3 --version && cc --version`

```bash
cd evd-experiments
python3 -m venv .venv && source .venv/bin/activate        # optional
python3 -m pip install -r requirements.txt
```

### macOS (Apple Silicon M1/M2/M3)

```bash
xcode-select --install            # once: installs the C compiler (skip if cc --version works)
cd evd-experiments
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

All scripts call `python3` automatically (use `PYTHON=/path/to/python ./run_cpu.sh` to choose
another interpreter). To stop the Mac from sleeping during the run:
`caffeinate -i ./run_cpu.sh E15 E16`. An M2 Pro (10–12 cores) needs roughly 3–5 h for E15.

## 2. Verify the installation (≈ 2 min)

```bash
python3 -m pytest -q tests          # expected: 35 passed
```

## 3. Run

```bash
./run_cpu.sh                # E15 on all cores
./run_cpu.sh E15 E16        # E15, then E16
JOBS=24 ./run_cpu.sh E16    # choose the number of worker processes
```

or directly: `python3 run_experiments.py --exp E15 --sets 1000 --jobs <cores> --out results`

* **Progress:** the log prints, per U_B point, `sets k/1000  elapsed …  ETA …`.
  Logs go to `logs/results_E15.log`, `logs/results_E16.log`.
* **Resume:** results are cached every 50 task sets in `results/cache/`. If the run stops
  (Ctrl-C, reboot, time limit), start the **same command** again; finished chunks are not recomputed.
* **Running inside a long session:** use `nohup ./run_cpu.sh E15 E16 > run.out 2>&1 &`
  or `tmux`/`screen`, so closing the terminal does not stop it.
* **Two machines:** run E15 on one and E16 on the other; both use seed 2026, so the
  task sets are the same as on any other machine.

## 4. How long it takes

Measured on our machine (one core): the complete EVD needs on average ≈ 3 s per task set,
ECDF ≈ 1.6 s and Gu–Easwaran ≈ 8 s at U_B ≥ 0.9 (a few sets take up to ≈ 2 min). All
algorithms together: ≈ 10–20 CPU-seconds per set at high utilization, much less below 0.85.

| | 1 core | 16 cores | 64 cores |
|---|---|---|---|
| E15 (n = 10) | ≈ 20–30 h | ≈ 1.5–2 h | ≈ 25–30 min |
| E16 (n = 20) | ≈ 2–4× E15 | | |

These are estimates; the ETA in the log is the reliable number after the first point.
For a quick check first: `SETS=20 OUT=results_test ./run_cpu.sh` (≈ 5–10 min on 8 cores;
it writes to `results_test/`, separate from the real run).

## 5. What to send back

`run_cpu.sh` ends by writing **`evd-results-<host>-<date>.zip`** containing
`results/E15/`, `results/E16/` (if run), `logs/` and the raw per-set cache. Send that zip.
To create it by hand: `./pack_results.sh results`.

The important files inside: `results/E15/summary.csv` (counts per U_B),
`weighted.csv` (W, admission time, budget hits, sets admitted by X but rejected by EVD),
`pairwise.csv`, `by_test.csv`, `evd_only.csv`, `figure.tex`.
The column `accepted_by_X_not_EVD` must be 0 for every algorithm; the log line
`task sets admitted by another algorithm but rejected by EVD: 0` confirms it.
