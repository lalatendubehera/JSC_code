# created by Dr. Lalatendu Behera
"""Random task-set generation (Section 8.1 of the paper).

Procedure for one task set (UUniFast-Discard):

1. UUniFast splits a total utilization of 1 into n weights w_1..w_n.
2. Exactly round(p_hc * n) randomly chosen tasks are HC (at least one HC
   and at least one LC task).
3. Every HC task receives a criticality factor CF_i (uniform in a range or
   fixed); LC tasks have CF_i = 1.
4. The weights are scaled by s = U_B / max(1, sum_HC CF_i w_i), so that the
   normalized utilization max(U_LC^LC + U_HC^LC, U_HC^HC) equals U_B.
5. Periods are log-uniform integers in [T_min, T_max] (in ms) and are
   expressed in ticks of 1/resolution ms (default 1 us).
6. C_i(LC) = max(1, round(s w_i T_i)),  C_i(HC) = max(C_i(LC), round(CF_i C_i(LC))).
7. The set is discarded and regenerated if some C_i(HC) > T_i.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import List, Optional, Tuple, Union

import numpy as np

from .model import HC, LC, Task, TaskSet

CF = Union[float, Tuple[float, float]]


@dataclass(frozen=True)
class GenParams:
    n: int = 10
    u_b: float = 0.9
    p_hc: float = 0.5
    cf: CF = (2.0, 4.0)
    period_range: Tuple[int, int] = (10, 1000)
    resolution: int = 1000
    max_tries: int = 1000

    def with_(self, **kw) -> "GenParams":
        return replace(self, **kw)


def uunifast(n: int, total: float, rng: np.random.Generator) -> np.ndarray:
    """UUniFast (Bini and Buttazzo): n utilizations summing to `total`."""
    u = np.empty(n)
    s = total
    for i in range(n - 1):
        nxt = s * rng.random() ** (1.0 / (n - 1 - i))
        u[i] = s - nxt
        s = nxt
    u[n - 1] = s
    return u


def log_uniform_periods(n: int, lo: int, hi: int, rng: np.random.Generator) -> np.ndarray:
    """Integer periods log-uniformly distributed in [lo, hi] (Emberson et al.)."""
    x = np.exp(rng.uniform(np.log(lo), np.log(hi + 1), size=n))
    return np.clip(np.floor(x).astype(np.int64), lo, hi)


def _crit_vector(n: int, p_hc: float, rng) -> np.ndarray:
    n_hc = int(round(p_hc * n))
    n_hc = min(max(n_hc, 1), n - 1)
    is_hc = np.zeros(n, dtype=bool)
    is_hc[rng.choice(n, size=n_hc, replace=False)] = True
    return is_hc


def _cf_vector(n: int, cf: CF, rng) -> np.ndarray:
    if isinstance(cf, (tuple, list)):
        return rng.uniform(cf[0], cf[1], size=n)
    return np.full(n, float(cf))


def _build(w_scaled, cfs, is_hc, periods_ms, resolution) -> Optional[TaskSet]:
    ts: TaskSet = []
    for w, c, hc, Tms in zip(w_scaled, cfs, is_hc, periods_ms):
        T = int(Tms) * resolution
        c_lc = max(1, int(round(w * T)))
        c_hc = max(c_lc, int(round(c * c_lc))) if hc else c_lc
        if c_hc > T or c_lc > T:
            return None
        ts.append(Task(T=T, crit=HC if hc else LC, c_lc=c_lc, c_hc=c_hc))
    return ts


def generate_taskset(p: GenParams, rng: np.random.Generator) -> TaskSet:
    """Generate one task set with normalized utilization p.u_b."""
    if p.n < 2:
        raise ValueError("n must be at least 2 (one LC and one HC task)")
    for _ in range(p.max_tries):
        w = uunifast(p.n, 1.0, rng)
        is_hc = _crit_vector(p.n, p.p_hc, rng)
        cfs = np.where(is_hc, _cf_vector(p.n, p.cf, rng), 1.0)
        u_hh_raw = float(np.sum(w[is_hc] * cfs[is_hc]))
        s = p.u_b / max(1.0, u_hh_raw)
        periods = log_uniform_periods(p.n, *p.period_range, rng)
        ts = _build(w * s, cfs, is_hc, periods, p.resolution)
        if ts is not None:
            return ts
    raise RuntimeError(f"could not generate a valid task set for {p}")


def generate_taskset_split(n: int, u_lc_scenario: float, u_hh: float,
                           p: GenParams, rng: np.random.Generator) -> TaskSet:
    """Generator for the high-HC-utilization stress test (E12).

    The LC-scenario utilization U_LC^LC + U_HC^LC is set to `u_lc_scenario`
    and the HC-scenario utilization U_HC^HC to `u_hh` independently.  The HC
    WCETs are obtained by scaling CF_i * C_i(LC) such that sum_HC C_i(HC)/T_i
    equals u_hh; sets in which some C_i(HC) < C_i(LC) or C_i(HC) > T_i are
    discarded.
    """
    for _ in range(p.max_tries):
        w = uunifast(n, u_lc_scenario, rng)
        is_hc = _crit_vector(n, p.p_hc, rng)
        cfs = np.where(is_hc, _cf_vector(n, p.cf, rng), 1.0)
        hh_raw = float(np.sum(w[is_hc] * cfs[is_hc]))
        scale = u_hh / hh_raw
        eff_cf = cfs * scale
        if np.any(eff_cf[is_hc] < 1.0):
            continue
        periods = log_uniform_periods(n, *p.period_range, rng)
        ts = _build(w, np.where(is_hc, eff_cf, 1.0), is_hc, periods, p.resolution)
        if ts is not None:
            return ts
    raise RuntimeError("could not generate a valid split task set")


def rng_for(*keys: int) -> np.random.Generator:
    """Deterministic, independent random stream for a tuple of integer keys."""
    return np.random.default_rng(np.random.SeedSequence(list(keys)))


def generate_taskset_incremental(u_b: float, rng: np.random.Generator,
                                 period_range=(5, 100), u_task=(0.02, 0.25),
                                 p_hc: float = 0.5, cf=(2.0, 4.0), eps: float = 0.005,
                                 max_tries: int = 10000) -> TaskSet:
    """Integer task sets in the style of Easwaran (RTSS 2013) and Gu and
    Easwaran (TECS 2017), used for the comparison with the joint test (E14).

    Tasks are added one at a time until U_B = max(U_LC^LC + U_HC^LC, U_HC^HC)
    lies in [u_b - eps, u_b]; a task set that overshoots is discarded.
      T_i      integer, uniform in period_range (time unit: 1 ms)
      u_i      uniform in u_task,  C_i(LC) = max(1, round(u_i T_i))
      HC with probability p_hc;  C_i(HC) = round(CF_i C_i(LC)), CF_i ~ U[cf]
      (a task with C_i(HC) > T_i is redrawn).
    Every task set contains at least one LC and one HC task.
    """
    lo_t, hi_t = period_range
    for _ in range(max_tries):
        ts: TaskSet = []
        ulo = uhh = 0.0
        while True:
            T = int(rng.integers(lo_t, hi_t + 1))
            cl = max(1, int(round(float(rng.uniform(*u_task)) * T)))
            if rng.random() < p_hc:
                f = float(rng.uniform(*cf)) if isinstance(cf, tuple) else float(cf)
                ch = max(cl, int(round(f * cl)))
                if ch > T:
                    continue
                task = Task(T, HC, cl, ch)
            else:
                task = Task(T, LC, cl, cl)
            ulo2 = ulo + cl / T
            uhh2 = uhh + (task.c_hc / T if task.is_hc else 0.0)
            if max(ulo2, uhh2) > u_b + 1e-12:
                break
            ts.append(task)
            ulo, uhh = ulo2, uhh2
            if max(ulo, uhh) >= u_b - eps and any(t.is_hc for t in ts) and any(not t.is_hc for t in ts):
                return ts
    raise RuntimeError(f"could not generate an incremental task set with U_B={u_b}")
