# created by Dr. Lalatendu Behera
"""Discrete-event simulator of the EVD / EDF-VD runtime (rules R1--R4).

* LC scenario: EDF on effective deadlines a_i + T'_i with T'_i = alpha_i T_i
  (alpha_i = 1 for LC tasks and fixed-mode tasks); ties by task index.
* Scenario switch: at the first instant at which a job of a non-fixed HC task
  has executed C_i(LC) without completing.  All pending and future LC jobs
  are discarded; HC jobs use their original deadlines a_i + T_i.
* Fixed-mode HC tasks run with their original deadline and up to C_i(HC) in
  both scenarios and never trigger the switch.
* By default there is no switch back to the LC scenario (the paper's model).
  With ``switch_back=True`` the system returns to the LC scenario at the
  first idle instant after a switch (no pending job), a common runtime
  convention for EDF-VD-like schedulers; at such an instant no job is
  carried over, so the system restarts from an empty state.  This option is
  used only to measure LC service in E9.

With alpha_i = x for all HC tasks and no fixed-mode tasks this is exactly the
EDF-VD runtime, so the same simulator serves both algorithms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, List, Optional, Sequence

from ..model import Task
from .workload import Job

_EPS = 1e-9


@dataclass
class SimResult:
    hc_jobs: int = 0
    hc_misses: int = 0
    lc_jobs: int = 0
    lc_completed: int = 0
    lc_dropped: int = 0
    lc_misses: int = 0
    switch_time: Optional[float] = None
    switches: int = 0

    @property
    def lc_loss_ratio(self) -> float:
        """Fraction of released LC jobs that did not complete in time."""
        return 0.0 if self.lc_jobs == 0 else 1.0 - self.lc_completed / self.lc_jobs


def simulate(ts: Sequence[Task], alpha: Sequence[float], fixed: FrozenSet[int],
             jobs: List[Job], switch_back: bool = False) -> SimResult:
    vd = [a * t.T for a, t in zip(alpha, ts)]
    is_hc = [t.is_hc for t in ts]
    trig = [t.is_hc and i not in fixed for i, t in enumerate(ts)]
    c_lc = [float(t.c_lc) for t in ts]

    res = SimResult()
    hc_mode = False
    ready: List[Job] = []
    k = 0
    t = 0.0
    N = len(jobs)

    def eff_deadline(j: Job) -> float:
        if hc_mode or not is_hc[j.task]:
            return j.deadline
        return j.release + vd[j.task]

    while k < N or ready:
        while k < N and jobs[k].release <= t + _EPS:
            j = jobs[k]
            k += 1
            if hc_mode and not is_hc[j.task]:
                j.dropped = True
            else:
                ready.append(j)
        if not ready:
            if k >= N:
                break
            if hc_mode and switch_back:
                hc_mode = False
            t = jobs[k].release
            continue
        cur = min(ready, key=lambda j: (eff_deadline(j), j.task, j.release))
        nxt = jobs[k].release if k < N else float("inf")
        remaining = cur.demand - cur.executed
        run = min(remaining, nxt - t)
        switch_now = False
        if not hc_mode and trig[cur.task] and cur.demand > c_lc[cur.task] + _EPS:
            to_budget = c_lc[cur.task] - cur.executed
            if to_budget <= run + _EPS:
                run = max(to_budget, 0.0)
                switch_now = True
        cur.executed += run
        t += run
        if cur.executed >= cur.demand - _EPS:
            cur.finish = t
            ready.remove(cur)
        if switch_now and not hc_mode:
            hc_mode = True
            res.switches += 1
            if res.switch_time is None:
                res.switch_time = t
            for j in ready:
                if not is_hc[j.task]:
                    j.dropped = True
            ready = [j for j in ready if is_hc[j.task]]

    for j in jobs:
        if is_hc[j.task]:
            res.hc_jobs += 1
            if j.finish < 0 or j.finish > j.deadline + _EPS * max(1.0, j.deadline):
                res.hc_misses += 1
        else:
            res.lc_jobs += 1
            if j.dropped:
                res.lc_dropped += 1
            elif j.finish < 0 or j.finish > j.deadline + _EPS * max(1.0, j.deadline):
                res.lc_misses += 1
            else:
                res.lc_completed += 1
    return res
