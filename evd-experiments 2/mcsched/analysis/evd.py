# created by Dr. Lalatendu Behera
"""EVD admission control (Algorithm 1 of the paper).

1. Necessary conditions: U_LC^LC + U_HC^LC <= 1 and U_HC^HC <= 1.
2. Test A: alpha_A = min{1, (1 - U_HC^HC)/U_LC^LC} (1 if U_LC^LC = 0),
   Phi_A = {HC tasks with C_i(LC) > alpha_A C_i(HC)},
   (A1) U_LC^LC + U_HC^LC(Gamma \\ Phi_A)/alpha_A + U_HC^HC(Phi_A) <= 1,
   (A2) alpha_A U_LC^LC + U_HC^HC <= 1.
3. Test B: candidate set S = ({alpha_1, alpha_2, alpha_3} u {j/K}) n (0, 1],
   alpha* = smallest candidate satisfying (B1) (binary search, Lemma 4),
   accept iff (B2) holds for alpha*.
4. Test C: per-task virtual deadlines by the greedy demand-based tuning of
   Ekberg and Yi with time unit c_step; accept iff the tuning succeeds.

With use_joint=True (integer task parameters only), EVD additionally uses the
joint HC-scenario test of Easwaran (RTSS 2013, Theorem 2):
  * Test B: if (B2) fails for alpha*, the joint test is applied to the integer
    virtual deadlines ceil(alpha* T_i) ((B1) still holds, Lemma 2 per task);
  * Test D: deadline tuning of Easwaran (ECDF, Algorithm 1);
  * Test E: deadline tuning of Gu and Easwaran (TECS 2017).

Options (used by the ablation study E8):
  use_a, use_b : enable/disable Test A or Test B
  candidates   : "full" (alpha_1..3 and grid), "util" (alpha_1..3 only),
                 "grid" (grid only)
  K            : grid resolution
"""

from __future__ import annotations

import time

from ..model import U_HC_HC, U_HC_LC, U_LC_LC
from .base import EPS, AdmissionResult, reject
from .dbf import DemandAnalyzer

NAME = "EVD"


def candidate_factors(ts, K: int = 120, candidates: str = "full"):
    """The candidate set S of Eq. (22), sorted increasingly."""
    ull, uhl, uhh = U_LC_LC(ts), U_HC_LC(ts), U_HC_HC(ts)
    S = set()
    if candidates in ("full", "util"):
        if uhh > 0:
            S.add(ull / uhh)
        if uhl > 0:
            S.add(ull / uhl)
        if ull < 1:
            S.add(uhl / (1.0 - ull))
    if candidates in ("full", "grid"):
        S.update(j / K for j in range(1, K + 1))
    return sorted(a for a in S if 0.0 < a <= 1.0)


def test_a(ts) -> AdmissionResult:
    ull, uhh = U_LC_LC(ts), U_HC_HC(ts)
    a = 1.0 if ull <= 0.0 else min(1.0, (1.0 - uhh) / ull)
    if a <= 0.0:
        return reject(NAME, alpha_A=a)
    phi = frozenset(i for i, t in enumerate(ts) if t.is_hc and t.c_lc > a * t.c_hc)
    a1 = ull + sum((t.u_hc if i in phi else t.u_lc / a)
                   for i, t in enumerate(ts) if t.is_hc)
    a2 = a * ull + uhh
    if a1 <= 1.0 + EPS and a2 <= 1.0 + EPS:
        alpha = [1.0 if (i in phi or not t.is_hc) else a for i, t in enumerate(ts)]
        return AdmissionResult(True, NAME, "A", alpha, phi, {"alpha_A": a})
    return reject(NAME, alpha_A=a)


def _integer(ts):
    return all(float(v).is_integer() for t in ts for v in (t.T, t.c_lc, t.c_hc))


def test_b(ts, K: int = 120, candidates: str = "full",
           max_points: int = 2_000_000, use_joint: bool = False) -> AdmissionResult:
    S = candidate_factors(ts, K, candidates)
    an = DemandAnalyzer(ts, max_points=max_points)
    info = {"lc_checks": 0, "points": 0, "budget": False, "n_candidates": len(S)}
    lo, hi = 0, len(S)
    while lo < hi:
        mid = (lo + hi) // 2
        r = an.check_lc(S[mid])
        info["lc_checks"] += 1
        info["points"] += r.points
        info["budget"] |= r.reason == "budget"
        if r.ok:
            hi = mid
        else:
            lo = mid + 1
    if lo == len(S):
        return reject(NAME, **info)
    a_star = S[lo]
    r = an.check_hc(a_star)
    info["points"] += r.points
    info["budget"] |= r.reason == "budget"
    info["alpha_star"] = a_star
    if r.ok:
        alpha = [a_star if t.is_hc else 1.0 for t in ts]
        return AdmissionResult(True, NAME, "B", alpha, frozenset(), info)
    if use_joint and _integer(ts):
        import math
        from .joint import JointTest
        DL = [max(t.c_lc, math.ceil(a_star * t.T - 1e-9)) if t.is_hc else int(t.T) for t in ts]
        jt = JointTest(ts)
        if jt.applicable and jt.holds(DL):
            info["joint"] = True
            info["vd"] = tuple(DL)
            alpha = [d / t.T for d, t in zip(DL, ts)]
            return AdmissionResult(True, NAME, "B", alpha, frozenset(), info)
    return reject(NAME, **info)


def test_c(ts, step: float, max_points: int = 2_000_000) -> AdmissionResult:
    """Test C: per-task virtual deadlines by the greedy demand-based tuning of
    Ekberg and Yi with step `step` (same runtime R1-R4, Phi = empty)."""
    from .ekberg_yi import ekberg_yi
    r = ekberg_yi(ts, step=step, max_points=max_points)
    if r.accepted:
        return AdmissionResult(True, NAME, "C", r.alpha, frozenset(), dict(r.info))
    return reject(NAME, **r.info)


def evd(ts, K: int = 120, use_a: bool = True, use_b: bool = True,
        candidates: str = "full", max_points: int = 2_000_000,
        use_c: bool = True, c_step: float = 1000.0, use_joint: bool = False) -> AdmissionResult:
    """Algorithm 1: Test A, then Test B, then Test C (per-task greedy
    demand-based tuning with time unit c_step; default 1000 ticks = 1 ms for
    the generator's default resolution of 1 us)."""
    t0 = time.perf_counter()
    ull, uhl, uhh = U_LC_LC(ts), U_HC_LC(ts), U_HC_HC(ts)
    if ull + uhl > 1.0 + EPS or uhh > 1.0 + EPS:
        res = reject(NAME, stage="necessary")
    else:
        res = test_a(ts) if use_a else reject(NAME)
        reached = "A"
        if not res.accepted and use_b:
            res = test_b(ts, K, candidates, max_points, use_joint)
            reached = "B"
        if not res.accepted and use_c:
            b_info = dict(res.info)
            res = test_c(ts, c_step, max_points)
            reached = "C"
            c_info = {"c_" + k: v for k, v in res.info.items() if k != "time"}
            res.info = {**b_info, **c_info}
            res.info["budget"] = bool(b_info.get("budget", False)) or c_info.get("c_reason") == "budget"
        if not res.accepted and use_joint and _integer(ts):
            from .easwaran import ecdf, gu_easwaran
            for label, proc in (("D", ecdf), ("E", gu_easwaran)):
                r = proc(ts, max_points=max_points)
                reached = label
                if r.accepted:
                    res = AdmissionResult(True, NAME, label, r.alpha, frozenset(), dict(r.info))
                    break
                res.info[label.lower() + "_reason"] = r.info.get("reason")
                if r.info.get("reason") == "budget":
                    res.info["budget"] = True
            if not res.accepted:
                from .evd_ext import test_f
                r = test_f(ts, K=K, max_points=max_points)
                reached = "F"
                if r.accepted:
                    res = AdmissionResult(True, NAME, "F", r.alpha, frozenset(), dict(r.info))
        res.info["reached"] = reached
    res.info["time"] = time.perf_counter() - t0
    return res
