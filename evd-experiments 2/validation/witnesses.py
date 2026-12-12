# created by Dr. Lalatendu Behera
"""Reproduces the computational facts used in the witness lemmas of the paper.

    python validation/witnesses.py

* Gamma* (Table 3): admitted by EVD (Test B), rejected by EDF-VD, EDF-AD, MC-Flex and by
  the tuning of Ekberg and Yi under every tie-breaking rule (delta = 1).
* W1 (Table tab:witnessJ): admitted by EVD (Test B, joint check at (6, 4)), rejected by
  EDF-VD, EDF-AD, MC-Flex, Ekberg-Yi (every tie-breaking rule) and ECDF (both readings).
* W2: admitted by EVD (Test B, (B1) and (B2) at alpha* = 3/5, exact arithmetic), rejected
  by Gu-Easwaran (both readings).
* W3 (five tasks, from E14): admitted only by EVD (Test B with the joint check).
"""
import os
import sys
from fractions import Fraction as Fr

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tests"))

from mcsched.model import Task
from mcsched.analysis import edf_vd, edf_ad, mc_flex
from mcsched.analysis.evd import evd
from mcsched.analysis.ekberg_yi import ekberg_yi, _PerTaskDBF
from mcsched.analysis import easwaran as E
from mcsched.analysis.joint import JointTest
from test_exact import exact_b1, exact_b2


def ey_any_accept(ts, step=1.0, limit=200000):
    """True if SOME tie-breaking sequence of the Ekberg-Yi tuning accepts."""
    an = _PerTaskDBF(ts, 10 ** 6)
    hc = [i for i, t in enumerate(ts) if t.is_hc]
    seen, stack = set(), [tuple(float(t.T) for t in ts)]
    while stack:
        Dt = stack.pop()
        if Dt in seen:
            continue
        seen.add(Dt)
        if len(seen) > limit:
            return None
        D = np.array(Dt)
        if not an.lo_ok(D):
            continue
        l = an.first_hi_violation(D)
        if l is None:
            return True
        gains = {}
        for j in hc:
            if D[j] - step < an.CL[j]:
                continue
            T, CL, CH = an.T[j], an.CL[j], an.CH[j]
            gains[j] = round(float(an.dbf_hi(l, T, CL, CH, T - D[j]) - an.dbf_hi(l, T, CL, CH, T - (D[j] - step))), 9)
        if gains:
            m = max(gains.values())
            for j, g in gains.items():
                if g == m:
                    D2 = D.copy(); D2[j] -= step; stack.append(tuple(D2))
    return False


def feasible_integer(ts):
    an, jt = _PerTaskDBF(ts, 10 ** 7), JointTest(ts)
    hc = [i for i, t in enumerate(ts) if t.is_hc]
    assert len(hc) == 2
    out = []
    for a in range(ts[hc[0]].c_lc, ts[hc[0]].T + 1):
        for b in range(ts[hc[1]].c_lc, ts[hc[1]].T + 1):
            D = [t.T for t in ts]; D[hc[0]] = a; D[hc[1]] = b
            if an.lo_ok(np.array(D, float)) and jt.holds(D):
                out.append((a, b))
    return out


def report(name, ts, alpha_exact=None):
    u_lo = sum(Fr(t.c_lc, t.T) for t in ts)
    u_hh = sum(Fr(t.c_hc, t.T) for t in ts if t.is_hc)
    print(f"== {name}: U_LO = {u_lo}, U_HH = {u_hh}")
    r = evd(ts, c_step=1.0, use_joint=True)
    print(f"   EVD: {r.accepted} (Test {r.test}, alpha* = {r.info.get('alpha_star')}, joint = {bool(r.info.get('joint'))}, vd = {r.info.get('vd')})")
    for nm, f in (("EDF-VD", edf_vd), ("EDF-AD", edf_ad), ("MC-Flex", mc_flex)):
        print(f"   {nm}: {f(ts).accepted}")
    print(f"   Ekberg-Yi (delta=1): {ekberg_yi(ts, step=1.0).accepted}; some tie-breaking accepts: {ey_any_accept(ts)}")
    for rd in ("fallback", "strict"):
        print(f"   ECDF ({rd}): {E._ecdf(ts, 2_000_000, 20000, 'ECDF', rd).accepted}")
    for rd in ("desc", "asc"):
        print(f"   Gu-Easwaran ({rd}): {E._gu_easwaran(ts, 2_000_000, 20000, 'GE', rd).accepted}")
    if alpha_exact is not None:
        a = Fr(alpha_exact)
        smaller = [Fr(j, 120) for j in range(1, 121) if Fr(j, 120) < a]
        print(f"   exact: (B1) at {a}: {exact_b1(ts, a)}, (B2) at {a}: {exact_b2(ts, a)}, "
              f"(B1) at a smaller grid point: {any(exact_b1(ts, s) for s in smaller)}")
    if u_lo < 1 and u_hh < 1:
        jt = JointTest(ts)
        print(f"   joint horizons H1 = {jt.H1}, Ht = {jt.Ht}; feasible integer (T'_2, T'_3) under (B1)&(J): {feasible_integer(ts)}")


if __name__ == "__main__":
    report("Gamma*", [Task(2, "LC", 1, 1), Task(10, "HC", 1, 2), Task(6, "HC", 2, 4)], "1/2")
    report("W1", [Task(4, "LC", 2, 2), Task(15, "HC", 3, 10), Task(8, "HC", 1, 2)], "2/5")
    report("W2", [Task(8, "LC", 2, 2), Task(10, "HC", 5, 6), Task(7, "HC", 1, 2)], "3/5")
    W3 = [Task(69, "HC", 13, 32), Task(94, "HC", 10, 20), Task(21, "HC", 1, 4), Task(49, "HC", 2, 6), Task(19, "LC", 5, 5)]
    print("== W3")
    r = evd(W3, c_step=1.0, use_joint=True)
    print(f"   EVD: {r.accepted} (Test {r.test}, alpha* = {r.info.get('alpha_star')}, joint = {bool(r.info.get('joint'))}, vd = {r.info.get('vd')})")
    for nm, f in (("EDF-VD", edf_vd), ("EDF-AD", edf_ad), ("MC-Flex", mc_flex)):
        print(f"   {nm}: {f(W3).accepted}")
    print(f"   Ekberg-Yi: {ekberg_yi(W3, step=1.0).accepted}; some tie-breaking accepts: {ey_any_accept(W3, limit=300000)}")
    print(f"   ECDF: {[E._ecdf(W3, 2_000_000, 20000, 'x', rd).accepted for rd in ('fallback', 'strict')]}, "
          f"Gu-Easwaran: {[E._gu_easwaran(W3, 2_000_000, 20000, 'x', rd).accepted for rd in ('desc', 'asc')]}")
    a = Fr(41, 120)
    print(f"   exact: (B1) at 41/120: {exact_b1(W3, a)}, (B2): {exact_b2(W3, a)}, "
          f"(B1) at a smaller grid point: {any(exact_b1(W3, Fr(j, 120)) for j in range(1, 41))}")
