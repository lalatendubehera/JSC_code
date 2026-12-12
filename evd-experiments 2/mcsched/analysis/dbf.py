# created by Dr. Lalatendu Behera
"""Demand bound functions of Ekberg and Yi and the finite verification of
conditions (B1) and (B2) (Eqs. (13)-(18) and Lemma 5 of the paper).

For a common scaling factor alpha, HC tasks use the virtual deadline
T'_i = alpha T_i in the LC scenario and LC tasks use T'_i = T_i.

  dbf_i^LC(l) = max(0, floor((l - T'_i)/T_i) + 1) C_i(LC)
  dbf_i^HC(l) = full_i(l) - done_i(l),   g_i = T_i - T'_i,  r_i = l mod T_i
  full_i(l)   = max(0, floor((l - g_i)/T_i) + 1) C_i(HC)
  done_i(l)   = max(0, C_i(LC) - r_i + g_i)  if g_i <= r_i < T_i, else 0

(B1) sum_all dbf^LC(l) <= l  and  (B2) sum_HC dbf^HC(l) <= l  for all l >= 0.
By Lemma 5 it suffices to check l in the breakpoint sets P_LC, P_HC up to the
horizons L_LC, L_HC.  If the number of breakpoints exceeds `max_points`, the
check returns False (rejecting is always safe); this is reported as a
"budget" event in the diagnostics.

Floating point: task parameters are integers (ticks), so all exact demand
values and interval lengths are of order >= 1 tick, while rounding errors are
of order 1e-16 relative.  Jobs whose deadline coincides with l (up to a
relative 1e-9) are counted, and demands are compared with l using the same
relative tolerance 1e-9, i.e. far below one tick.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

from ..model import Task, hyperperiod

_REL = 1e-9
_CHUNK = 20000


@dataclass
class CheckResult:
    ok: bool
    points: int
    reason: str = ""


class DemandAnalyzer:
    """Pre-computes per-task arrays of a task set for repeated DBF checks."""

    def __init__(self, ts: Sequence[Task], max_points: int = 2_000_000):
        self.ts = ts
        self.T = np.array([t.T for t in ts], dtype=float)
        self.CL = np.array([t.c_lc for t in ts], dtype=float)
        self.CH = np.array([t.c_hc for t in ts], dtype=float)
        self.is_hc = np.array([t.is_hc for t in ts], dtype=bool)
        self.H = hyperperiod(ts)
        self.max_points = int(max_points)
        self.U_lo = float(np.sum(self.CL / self.T))
        self.U_hh = float(np.sum(self.CH[self.is_hc] / self.T[self.is_hc]))

    def _horizon(self, num: float, util: float) -> float:
        if util < 1.0 - 1e-12:
            return min(float(self.H), num / (1.0 - util))
        return float(self.H)

    def _points(self, offsets: np.ndarray, periods: np.ndarray, L: float):
        """Union of {o + k T : k >= 0, o + k T <= L} for all (o, T)."""
        counts = np.floor((L - offsets) / periods * (1 + _REL)).astype(np.int64) + 1
        counts = np.maximum(counts, 0)
        total = int(counts.sum())
        if total > self.max_points:
            return None, total
        if total == 0:
            return np.empty(0), 0
        pts = np.concatenate([o + np.arange(c) * T
                              for o, T, c in zip(offsets, periods, counts) if c > 0])
        pts = np.unique(pts[(pts >= 0) & (pts <= L * (1 + _REL))])
        return pts, int(pts.size)

    def check_lc(self, alpha: float) -> CheckResult:
        """Condition (B1) for the common scaling factor alpha."""
        if self.U_lo > 1.0 + 1e-12:
            return CheckResult(False, 0, "U_LC>1")
        D = np.where(self.is_hc, alpha * self.T, self.T)
        num = float(np.sum(self.CL / self.T * (self.T - D)))
        L = self._horizon(num, self.U_lo)
        pts, npts = self._points(D, self.T, L)
        if pts is None:
            return CheckResult(False, npts, "budget")
        for s in range(0, pts.size, _CHUNK):
            P = pts[s:s + _CHUNK, None]
            k = np.floor((P - D[None, :]) / self.T[None, :] + _REL) + 1.0
            dem = np.sum(np.maximum(k, 0.0) * self.CL[None, :], axis=1)
            if np.any(dem > P[:, 0] + _REL * np.maximum(P[:, 0], 1.0)):
                return CheckResult(False, npts, "violated")
        return CheckResult(True, npts)

    def check_hc(self, alpha: float) -> CheckResult:
        """Condition (B2) for the common scaling factor alpha."""
        if self.U_hh > 1.0 + 1e-12:
            return CheckResult(False, 0, "U_HH>1")
        h = self.is_hc
        T, CL, CH = self.T[h], self.CL[h], self.CH[h]
        g = (1.0 - alpha) * T
        num = float(np.sum(CH / T * (alpha * T)))
        L = self._horizon(num, self.U_hh)
        offs = np.concatenate([np.zeros_like(T), g, g + CL])
        pers = np.concatenate([T, T, T])
        pts, npts = self._points(offs, pers, L)
        if pts is None:
            return CheckResult(False, npts, "budget")
        for s in range(0, pts.size, _CHUNK):
            P = pts[s:s + _CHUNK, None]
            full = np.maximum(np.floor((P - g[None, :]) / T[None, :] + _REL) + 1.0, 0.0) * CH[None, :]
            q = np.floor(P / T[None, :] + _REL)
            r = np.maximum(P - q * T[None, :], 0.0)
            in_win = (r >= g[None, :] - _REL * T[None, :]) & (r < T[None, :])
            done = np.where(in_win, np.maximum(0.0, CL[None, :] - np.maximum(r - g[None, :], 0.0)), 0.0)
            dem = np.sum(full - done, axis=1)
            if np.any(dem > P[:, 0] + _REL * np.maximum(P[:, 0], 1.0)):
                return CheckResult(False, npts, "violated")
        return CheckResult(True, npts)



def dbf_lc_task(t: Task, alpha: float, l: float) -> float:
    D = alpha * t.T if t.is_hc else float(t.T)
    return max(0, np.floor((l - D) / t.T) + 1) * t.c_lc


def dbf_hc_task(t: Task, alpha: float, l: float) -> float:
    g = (1.0 - alpha) * t.T
    full = max(0, np.floor((l - g) / t.T) + 1) * t.c_hc
    r = l - np.floor(l / t.T) * t.T
    done = max(0.0, t.c_lc - r + g) if g <= r < t.T else 0.0
    return full - done
