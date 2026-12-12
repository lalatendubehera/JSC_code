# created by Dr. Lalatendu Behera
"""Job sequences for the runtime simulation (E9, E10).

Release patterns
  periodic : synchronous, jobs released exactly every T_i from time 0
  sporadic : first release uniform in [0, T_i); each inter-arrival time is T_i,
             plus, with probability `p_delay`, an extra delay uniform in
             [0, delay_frac * T_i]

Execution demands
  random : LC jobs and non-overrunning HC jobs execute U[0.5, 1] * C_i(LC);
           an overrunning HC job executes U(C_i(LC), C_i(HC)]
  worst  : LC jobs and non-overrunning HC jobs execute exactly C_i(LC);
           an overrunning HC job executes exactly C_i(HC)
Each job of an HC task overruns independently with probability `p_overrun`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from ..model import Task


@dataclass
class Job:
    task: int
    release: float
    deadline: float
    demand: float
    executed: float = 0.0
    finish: float = -1.0
    dropped: bool = False


def generate_jobs(ts: Sequence[Task], horizon: float, rng: np.random.Generator,
                  release: str = "sporadic", execution: str = "random",
                  p_overrun: float = 0.2, p_delay: float = 0.3,
                  delay_frac: float = 0.5) -> List[Job]:
    jobs: List[Job] = []
    for i, t in enumerate(ts):
        a = 0.0 if release == "periodic" else float(rng.uniform(0, t.T))
        while a < horizon:
            if t.is_hc and t.c_hc > t.c_lc and rng.random() < p_overrun:
                if execution == "worst":
                    d = float(t.c_hc)
                else:
                    d = float(t.c_hc) - float(rng.uniform(0.0, 1.0)) * (t.c_hc - t.c_lc)
                    d = max(d, t.c_lc + 1e-6 * t.c_lc)
            else:
                d = float(t.c_lc) if execution == "worst" else \
                    float(rng.uniform(0.5, 1.0)) * t.c_lc
            jobs.append(Job(i, a, a + t.T, d))
            gap = float(t.T)
            if release == "sporadic" and rng.random() < p_delay:
                gap += float(rng.uniform(0, delay_frac * t.T))
            a += gap
    jobs.sort(key=lambda j: (j.release, j.task))
    return jobs
