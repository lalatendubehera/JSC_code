# created by Dr. Lalatendu Behera
"""Ekberg and Yi's demand-based test with greedy virtual-deadline tuning
(P. Ekberg, W. Yi, "Bounding and shaping the demand of mixed-criticality
sporadic tasks", ECRTS 2012; RTS 2014).

Per-task LC-scenario deadlines D_i(LO) are tuned greedily:
  1. D_i(LO) = T_i for every HC task.
  2. If the LC-scenario condition (B1) fails: reject (shortening deadlines can
     only increase LC-scenario demand).
  3. Find the smallest l at which the HC-scenario condition (B2) is violated;
     if none: accept.
  4. Among the HC tasks with D_i(LO) - step >= C_i(LC), shorten by `step`
     the one whose HC-scenario demand at l decreases the most (ties, including
     a zero decrease, are broken by the smallest increase of LC-scenario
     density C_i(LC)/D_i(LO)); if no task can be shortened: reject.  Go to 2.

The same analysis budget is used whether the procedure runs as Ekberg-Yi or\nas Test C of EVD, so both always take identical decisions.\n\nTime is discretised in steps of `step` ticks (default: 1 ms = 1000 ticks,
the granularity of the generated periods).
"""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from ..model import Task, hyperperiod
from .base import AdmissionResult, reject

NAME = "Ekberg-Yi"
_REL = 1e-9
_CHUNK = 20000


class _PerTaskDBF:
    def __init__(self, ts: Sequence[Task], max_points: int):
        self.T = np.array([t.T for t in ts], float)
        self.CL = np.array([t.c_lc for t in ts], float)
        self.CH = np.array([t.c_hc for t in ts], float)
        self.hc = np.array([t.is_hc for t in ts], bool)
        self.H = float(hyperperiod(ts))
        self.max_points = max_points
        self.U_lo = float(np.sum(self.CL / self.T))
        self.U_hh = float(np.sum(self.CH[self.hc] / self.T[self.hc]))
        self.points_used = 0

    def _points(self, offs, pers, L):
        cnt = np.maximum(np.floor((L - offs) / pers * (1 + _REL)).astype(np.int64) + 1, 0)
        if int(cnt.sum()) > self.max_points:
            return None
        pts = np.concatenate([o + np.arange(c) * p for o, p, c in zip(offs, pers, cnt) if c > 0] or [np.empty(0)])
        pts = np.unique(pts[(pts >= 0) & (pts <= L * (1 + _REL))])
        self.points_used += int(pts.size)
        return pts

    def lo_ok(self, D):
        if self.U_lo > 1 + 1e-12:
            return False
        num = float(np.sum(self.CL / self.T * (self.T - D)))
        L = min(self.H, num / (1 - self.U_lo)) if self.U_lo < 1 - 1e-12 else self.H
        pts = self._points(D, self.T, L)
        if pts is None:
            return False
        for s in range(0, pts.size, _CHUNK):
            P = pts[s:s + _CHUNK, None]
            k = np.maximum(np.floor((P - D[None, :]) / self.T[None, :] + _REL) + 1, 0)
            if np.any((k * self.CL[None, :]).sum(1) > P[:, 0] + _REL * np.maximum(P[:, 0], 1)):
                return False
        return True

    @staticmethod
    def dbf_hi(P, T, CL, CH, g):
        full = np.maximum(np.floor((P - g) / T + _REL) + 1, 0) * CH
        r = np.maximum(P - np.floor(P / T + _REL) * T, 0)
        win = (r >= g - _REL * T) & (r < T)
        done = np.where(win, np.maximum(0, CL - np.maximum(r - g, 0)), 0)
        return full - done

    def first_hi_violation(self, D):
        """Smallest violating l of (B2), None if (B2) holds, nan if budget hit."""
        if self.U_hh > 1 + 1e-12:
            return float("nan")
        h = self.hc
        T, CL, CH, g = self.T[h], self.CL[h], self.CH[h], (self.T - D)[h]
        num = float(np.sum(CH / T * D[h]))
        L = min(self.H, num / (1 - self.U_hh)) if self.U_hh < 1 - 1e-12 else self.H
        pts = self._points(np.concatenate([np.zeros_like(T), g, g + CL]), np.concatenate([T, T, T]), L)
        if pts is None:
            return float("nan")
        for s in range(0, pts.size, _CHUNK):
            P = pts[s:s + _CHUNK, None]
            dem = self.dbf_hi(P, T[None, :], CL[None, :], CH[None, :], g[None, :]).sum(1)
            bad = np.nonzero(dem > P[:, 0] + _REL * np.maximum(P[:, 0], 1))[0]
            if bad.size:
                return float(P[bad[0], 0])
        return None


MAX_TOTAL_POINTS = 500_000_000


def ekberg_yi(ts: Sequence[Task], step: float = 1000.0, max_iter: int = 20000,
              max_points: int = 2_000_000, max_total_points: int = MAX_TOTAL_POINTS) -> AdmissionResult:
    """Greedy tuning.  Analysis budget (rejection when exceeded, which is safe):
    at most max_points interval lengths per evaluation, at most max_total_points
    in total, and at most max_iter iterations."""
    t0 = time.perf_counter()
    an = _PerTaskDBF(ts, max_points)
    D = an.T.copy()
    hc_idx = np.nonzero(an.hc)[0]
    it = 0
    while it < max_iter:
        it += 1
        if an.points_used > max_total_points:
            return reject(NAME, iterations=it, reason="budget", time=time.perf_counter() - t0)
        if not an.lo_ok(D):
            return reject(NAME, iterations=it, reason="LO", time=time.perf_counter() - t0)
        l = an.first_hi_violation(D)
        if l is None:
            alpha = [float(D[i] / an.T[i]) for i in range(len(ts))]
            return AdmissionResult(True, NAME, "greedy", alpha, frozenset(),
                                   {"iterations": it, "time": time.perf_counter() - t0})
        if l != l:
            return reject(NAME, iterations=it, reason="budget", time=time.perf_counter() - t0)
        best, key = -1, None
        for i in hc_idx:
            if D[i] - step < an.CL[i] - 1e-9:
                continue
            T, CL, CH = an.T[i], an.CL[i], an.CH[i]
            gain = an.dbf_hi(l, T, CL, CH, T - D[i]) - an.dbf_hi(l, T, CL, CH, T - (D[i] - step))
            cost = CL / (D[i] - step) - CL / D[i]
            k = (round(float(gain), 9), -cost)
            if key is None or k > key:
                best, key = i, k
        if best < 0:
            return reject(NAME, iterations=it, reason="stuck", time=time.perf_counter() - t0)
        D[best] -= step
    return reject(NAME, iterations=it, reason="max_iter", time=time.perf_counter() - t0)
