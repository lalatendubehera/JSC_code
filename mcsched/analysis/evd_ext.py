# created by Dr. Lalatendu Behera
"""Candidate extensions of EVD that use the joint condition (J) more effectively.

Both tests only choose integer virtual deadlines and certify them with the LC-scenario
condition (B1) and Easwaran's joint condition (J), exactly like Tests D and E, so they
certify the same runtime (rules R1-R4, no fixed-mode tasks) and are sound for the same
reason.

* test_bj  ("Test B_J", NOT part of EVD): common scaling factor chosen with (J).
  Evaluated on the 126 task sets of E15 with U_B <= 1 that Tests A-E reject: it admitted
  none of them, so it was not added to Algorithm 1.  For every candidate
  alpha >= alpha* of Eq. (22) (all of them satisfy (B1), since (B1) is monotone in alpha),
  check (J) at D_i = ceil(alpha T_i) for HC tasks.  Test B checks (J) only at alpha*.
* test_f   ("Test F"):  the greedy tunings of Tests D and E, seeded with the deadlines of
  a common scaling factor instead of the periods.  Seeds: alpha* and up to `n_seeds`
  further candidates above it, spread evenly.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .base import AdmissionResult, reject
from .dbf import DemandAnalyzer
from .easwaran import _ecdf, _gu_easwaran, MAX_ITER
from .ekberg_yi import _PerTaskDBF
from .evd import candidate_factors, NAME
from .joint import JointTest


def _alpha_star(ts, K, max_points):
    S = candidate_factors(ts, K, "full")
    an = DemandAnalyzer(ts, max_points=max_points)
    lo, hi = 0, len(S)
    while lo < hi:
        mid = (lo + hi) // 2
        if an.check_lc(S[mid]).ok:
            hi = mid
        else:
            lo = mid + 1
    return S, lo


def _dl(ts, a):
    return [max(int(t.c_lc), math.ceil(a * t.T - 1e-9)) if t.is_hc else int(t.T) for t in ts]


def test_bj(ts, K: int = 120, max_points: int = 2_000_000) -> AdmissionResult:
    t0 = time.perf_counter()
    S, k = _alpha_star(ts, K, max_points)
    jt = JointTest(ts)
    if k == len(S) or not jt.applicable:
        return reject(NAME, reason="lo" if k == len(S) else "budget")
    pd = _PerTaskDBF(ts, max_points)
    seen = set()
    for a in S[k:]:
        DL = _dl(ts, a)
        key = tuple(DL)
        if key in seen:
            continue
        seen.add(key)
        if not pd.lo_ok(np.array(DL, float)):
            continue
        v = jt.first_violation(DL)
        if v is None:
            return AdmissionResult(True, NAME, "BJ", [d / t.T for d, t in zip(DL, ts)], frozenset(),
                                   {"alpha": a, "vd": key, "time": time.perf_counter() - t0})
        if v[0] == "budget":
            return reject(NAME, reason="budget")
    return reject(NAME, reason="hi", time=time.perf_counter() - t0)


def test_f(ts, K: int = 120, n_seeds: int = 4, max_points: int = 2_000_000,
           max_iter: int = MAX_ITER) -> AdmissionResult:
    t0 = time.perf_counter()
    S, k = _alpha_star(ts, K, max_points)
    if k == len(S):
        return reject(NAME, reason="lo")
    rest = S[k + 1:]
    picks = [S[k]] + [rest[int(round(j * (len(rest) - 1) / max(1, n_seeds)))] for j in range(1, n_seeds + 1)] if rest else [S[k]]
    seeds, seen = [], set()
    for a in picks:
        DL = tuple(_dl(ts, a))
        if DL not in seen and DL != tuple(int(t.T) for t in ts):
            seen.add(DL); seeds.append((a, DL))
    for a, DL in seeds:
        for name, proc, readings in (("ECDF", _ecdf, ("fallback", "strict")), ("GE", _gu_easwaran, ("desc", "asc"))):
            for rd in readings:
                r = proc(ts, max_points, max_iter, NAME, rd, start=list(DL))
                if r.accepted:
                    return AdmissionResult(True, NAME, "F", r.alpha, frozenset(),
                                           {"seed_alpha": a, "proc": name, "reading": rd, "vd": r.info.get("vd"),
                                            "time": time.perf_counter() - t0})
    return reject(NAME, reason="hi", time=time.perf_counter() - t0)
