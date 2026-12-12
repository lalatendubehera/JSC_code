# created by Dr. Lalatendu Behera
"""Demand-based deadline tuning with the joint HC-scenario test.

* ``ecdf``        - Easwaran, RTSS 2013, Algorithm 1 (ECDF).
* ``gu_easwaran`` - Gu and Easwaran, ACM TECS 17(1), 2017, TuneMode(2) with the
                    candidate selection of their Algorithm 3, for two criticality
                    levels.  For two levels their multi-mode test is an extension
                    of Easwaran's joint test; we instantiate it with Easwaran's
                    Theorem 2 (``joint.py``).

Both procedures use the runtime of rules R1-R4 with no fixed-mode tasks, start
from T'_i = T_i, shorten one virtual deadline per iteration by one time unit,
and accept when the LC-scenario condition (B1) and the joint test hold.  They
require integer task parameters.

Interpretation choices (the published pseudo-code leaves them open; in each
case we chose the reading that admits more task sets):
* ECDF FINDCANDIDATE: among case-2 candidates whose reduction C(HC) - C(LC)
  covers the excess demand, the smallest DEC (tie: largest reduction, then
  smallest index).  If no candidate covers the excess, reading "strict"
  rejects, reading "fallback" takes the case-2 candidate with the smallest
  DEC.  No case-2 candidate => reject.
* Gu-Easwaran find_candidate: the first key Delta_i * T'_i is sorted
  descending (reading "desc", the prose states that a larger Delta is
  preferable) or ascending (reading "asc", the order of their Algorithm 3),
  then smallest max(0, len_i), then smallest index.
The baselines ``ecdf`` and ``gu_easwaran`` admit a task set if ANY of their
readings admits it; EVD's Tests D and E run the same readings, so the
inclusion of both admission regions holds for every reading.
"""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from ..model import Task
from .base import AdmissionResult, reject
from .ekberg_yi import _PerTaskDBF
from .joint import JointTest

MAX_ITER = 20000


def _setup(ts, max_points):
    an = _PerTaskDBF(ts, max_points)
    jt = JointTest(ts)
    T = [int(t.T) for t in ts]
    CL = [int(t.c_lc) for t in ts]
    CH = [int(t.c_hc) for t in ts]
    hc = [t.is_hc for t in ts]
    return an, jt, T, CL, CH, hc


def _accept(name, ts, DL, it, t0, **kw):
    alpha = tuple(d / t.T for d, t in zip(DL, ts))
    return AdmissionResult(True, name, kw.pop("test", None), alpha, frozenset(),
                           {"iterations": it, "time": time.perf_counter() - t0, "vd": tuple(DL), **kw})


def ecdf(ts: Sequence[Task], max_points: int = 2_000_000, max_iter: int = MAX_ITER,
         name: str = "ECDF") -> AdmissionResult:
    """ECDF: admitted if the 'fallback' or the 'strict' reading admits the task set."""
    t0 = time.perf_counter()
    r = _ecdf(ts, max_points, max_iter, name, "fallback")
    if not r.accepted:
        r2 = _ecdf(ts, max_points, max_iter, name, "strict")
        if r2.accepted or r2.info.get("reason") == "budget":
            r = r2
    r.info["time"] = time.perf_counter() - t0
    return r


def _ecdf(ts, max_points, max_iter, name, reading, start=None) -> AdmissionResult:
    t0 = time.perf_counter()
    an, jt, T, CL, CH, hc = _setup(ts, max_points)
    if not jt.applicable:
        return reject(name, reason="budget", time=time.perf_counter() - t0)
    DL = list(T) if start is None else [int(d) for d in start]
    cand = [i for i in range(len(ts)) if hc[i] and DL[i] > CL[i]]
    last = None
    it = 0
    while it < max_iter:
        it += 1
        lo = an.lo_ok(np.array(DL, float))
        if lo is None:
            return reject(name, reason="budget", iterations=it, time=time.perf_counter() - t0)
        if not lo:
            if last is None:
                return reject(name, reason="lo", iterations=it, time=time.perf_counter() - t0)
            DL[last] += 1
            if last in cand:
                cand.remove(last)
            last = None
            continue
        v = jt.first_violation(DL)
        if v is None:
            return _accept(name, ts, DL, it, t0)
        if v[0] == "budget":
            return reject(name, reason="budget", iterations=it, time=time.perf_counter() - t0)
        t1, t2, lhs = v
        if t1 == 0 or not cand:
            return reject(name, reason="hi", iterations=it, time=time.perf_counter() - t0)
        dem = lhs - t2
        t = t2 - t1
        best = None
        for i in cand:
            g = T[i] - DL[i]
            q, m = divmod(t, T[i])
            if not (m > g and (q + 1) * T[i] <= t2):
                continue
            dec = m - g
            diff = CH[i] - CL[i]
            if reading == "strict" and diff < dem:
                continue
            key = (0 if diff >= dem else 1, dec, -diff, i)
            if best is None or key < best[0]:
                best = (key, i)
        if best is None:
            return reject(name, reason="no_candidate", iterations=it, time=time.perf_counter() - t0)
        i = best[1]
        DL[i] -= 1
        last = i
        if DL[i] - 1 < CL[i]:
            cand.remove(i)
    return reject(name, reason="budget", iterations=it, time=time.perf_counter() - t0)


def gu_easwaran(ts: Sequence[Task], max_points: int = 2_000_000, max_iter: int = MAX_ITER,
                name: str = "Gu-Easwaran") -> AdmissionResult:
    """Gu-Easwaran: admitted if the 'desc' or the 'asc' reading admits the task set."""
    t0 = time.perf_counter()
    r = _gu_easwaran(ts, max_points, max_iter, name, "desc")
    if not r.accepted:
        r2 = _gu_easwaran(ts, max_points, max_iter, name, "asc")
        if r2.accepted or r2.info.get("reason") == "budget":
            r = r2
    r.info["time"] = time.perf_counter() - t0
    return r


def _gu_easwaran(ts, max_points, max_iter, name, reading, start=None) -> AdmissionResult:
    t0 = time.perf_counter()
    an, jt, T, CL, CH, hc = _setup(ts, max_points)
    if not jt.applicable:
        return reject(name, reason="budget", time=time.perf_counter() - t0)
    n = len(ts)
    Ta = np.array(T, float)
    CLa = np.array(CL, float)
    CHa = np.array(CH, float)
    hcm = np.array(hc)
    DL = list(T) if start is None else [int(d) for d in start]
    lo = an.lo_ok(np.array(DL, float))
    if not lo:
        return reject(name, reason="lo" if lo is not None else "budget", time=time.perf_counter() - t0)
    psi = [i for i in range(n) if hc[i]]

    def sm_task(e, D):
        g = Ta - np.array(D, float)
        return np.where(hcm, _PerTaskDBF.dbf_hi(np.full(n, float(e)), Ta, CLa, CHa, g), 0.0)

    it = 0
    while it < max_iter:
        it += 1
        viol = None
        for e in range(1, jt.Ht):
            if sm_task(e, DL).sum() <= e:
                continue
            if jt.t_violation(DL, e) is None:
                continue
            viol = e
            break
        if viol is None:
            return _accept(name, ts, DL, it, t0)
        if not psi:
            return reject(name, reason="hi", iterations=it, time=time.perf_counter() - t0)
        e = viol
        d_now = sm_task(e, DL) - sm_task(e - 1, DL)
        best = None
        for i in psi:
            length = (e % T[i]) - (T[i] - DL[i]) - CL[i]
            first = -d_now[i] * DL[i] if reading == "desc" else d_now[i] * DL[i]
            key = (first, max(0, length), i)
            if best is None or key < best[0]:
                best = (key, i)
        i = best[1]
        DL[i] -= 1
        if DL[i] < CL[i]:
            DL[i] += 1
            psi.remove(i)
            continue
        lo = an.lo_ok(np.array(DL, float))
        if lo is None:
            return reject(name, reason="budget", iterations=it, time=time.perf_counter() - t0)
        if not lo:
            DL[i] += 1
            psi.remove(i)
    return reject(name, reason="budget", iterations=it, time=time.perf_counter() - t0)
