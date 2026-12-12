# created by Dr. Lalatendu Behera
"""Array implementation of Easwaran's joint test for NumPy (CPU) and CuPy (GPU).

It evaluates exactly the same integer formula as ``_joint.c`` and scans the
pairs in the same order (t2 ascending, then t1 ascending), so it returns the
same first violated pair and obeys the same budget.  ``validation/check_backend.py``
verifies that all backends agree.

Select the backend with the environment variable EVD_JOINT_BACKEND = c | numpy | cupy.
With cupy, the device is chosen by ``set_device`` (one per worker process).
"""
from __future__ import annotations

import os

BLOCK = int(os.environ.get("EVD_JOINT_BLOCK", str(1 << 21)))


def get_xp(name: str):
    if name == "cupy":
        import cupy
        return cupy
    import numpy
    return numpy


def set_device(index: int):
    """Called once per worker process (GPU backend)."""
    import cupy
    n = cupy.cuda.runtime.getDeviceCount()
    cupy.cuda.Device(index % max(1, n)).use()


class XPJoint:
    def __init__(self, xp, T, CL, CH, hc, H1, Ht, budget):
        self.xp = xp
        self.T = xp.asarray(T, dtype=xp.int64)[None, :]
        self.CL = xp.asarray(CL, dtype=xp.int64)[None, :]
        self.CH = xp.asarray(CH, dtype=xp.int64)[None, :]
        self.hc = xp.asarray(hc, dtype=bool)[None, :]
        self.H1, self.Ht, self.budget = int(H1), int(Ht), int(budget)
        self.Tn = [int(x) for x in T]
        self.hcn = [bool(x) for x in hc]

    def lhs(self, DL, t1, t2):
        xp = self.xp
        T, CL, CH, hc = self.T, self.CL, self.CH, self.hc
        dl = xp.asarray(DL, dtype=xp.int64)[None, :]
        t1 = t1[:, None]
        t2 = t2[:, None]
        t = t2 - t1
        g = T - dl
        inU = (~hc) | (t <= g)
        dbfl = xp.where(t1 >= dl, ((t1 - dl) // T + 1) * CL, 0)
        mod1 = t1 % T
        un = xp.where((dl > mod1) & ((t1 // T) * T + dl <= t2), xp.minimum(CL, mod1), 0)
        q = t // T
        m = t % T
        dbfh = q * CH
        dbflx = xp.maximum(0, t2 // T - q - 1) * CL
        c2 = (~inU) & (m > g) & ((q + 1) * T <= t2)
        c3 = (~inU) & (~c2)
        co = xp.minimum(CL, m - g)
        L1 = xp.where(inU, dbfl, 0).sum(1)
        un_sum = xp.where(inU, un, 0).sum(1)
        un_max = xp.where(inU, dl, 0).max(1)
        L23 = xp.where(c2, dbflx + CL - co, 0).sum(1) + xp.where(c3, dbflx + CL, 0).sum(1)
        H = xp.where(c2, dbfh + co + CH - CL, 0).sum(1) + xp.where(c3, dbfh, 0).sum(1)
        L = L1 + xp.minimum(un_max, un_sum) + L23
        return xp.minimum(t1[:, 0], L) + H

    def _ming(self, DL):
        gs = [T - int(d) for T, d, h in zip(self.Tn, DL, self.hcn) if h]
        return min(gs) if gs else None

    def first_violation(self, DL):
        """Same contract as joint_first_violation in _joint.c:
        None | (t1, t2, lhs) | ('budget',)."""
        xp = self.xp
        ming = self._ming(DL)
        if ming is None:
            return None
        H1, Ht = self.H1, self.Ht
        t2max = H1 + Ht
        used = 0
        t2 = 0
        while t2 <= t2max:
            t2s, los, cnts, total = [], [], [], 0
            while t2 <= t2max and total < BLOCK:
                lo = max(0, t2 - Ht + 1)
                hi = min(t2 - ming - 1, H1 - 1)
                if hi >= lo:
                    t2s.append(t2); los.append(lo); cnts.append(hi - lo + 1); total += hi - lo + 1
                t2 += 1
            if not total:
                continue
            cnt = xp.asarray(cnts, dtype=xp.int64)
            ends = xp.cumsum(cnt)
            ar = xp.arange(total, dtype=xp.int64)
            idx = xp.searchsorted(ends, ar, side="right")
            rep_t2 = xp.asarray(t2s, dtype=xp.int64)[idx]
            rep_t1 = xp.asarray(los, dtype=xp.int64)[idx] + (ar - (ends - cnt)[idx])
            v = self.lhs(DL, rep_t1, rep_t2)
            bad = v > rep_t2
            remaining = self.budget - used
            if bool(bad.any()):
                k = int(xp.argmax(bad))
                if k < remaining:
                    return (int(rep_t1[k]), int(rep_t2[k]), int(v[k]))
                return ("budget",)
            if total > remaining:
                return ("budget",)
            used += total
        return None

    def t_violation(self, DL, t):
        xp = self.xp
        ming = self._ming(DL)
        if ming is None or t <= ming or self.H1 <= 0:
            return None
        for s in range(0, self.H1, BLOCK):
            t1 = xp.arange(s, min(self.H1, s + BLOCK), dtype=xp.int64)
            t2 = t1 + t
            v = self.lhs(DL, t1, t2)
            bad = v > t2
            if bool(bad.any()):
                k = int(xp.argmax(bad))
                return (int(t1[k]), int(t2[k]), int(v[k]))
        return None

    def lhs_scalar(self, DL, t1, t2):
        xp = self.xp
        return int(self.lhs(DL, xp.asarray([t1], dtype=xp.int64), xp.asarray([t2], dtype=xp.int64))[0])
