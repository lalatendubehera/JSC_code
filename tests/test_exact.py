# created by Dr. Lalatendu Behera
"""Cross-check of the floating-point DBF checks against an independent
implementation in exact rational arithmetic (fractions.Fraction)."""

import os
import sys
from fractions import Fraction as Fr
from math import floor

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcsched.analysis.dbf import DemandAnalyzer
from mcsched.generator import GenParams, generate_taskset, rng_for
from mcsched.model import hyperperiod


def exact_b1(ts, a):
    D = [a * t.T if t.is_hc else Fr(t.T) for t in ts]
    L = hyperperiod(ts)
    for i, t in enumerate(ts):
        k = 0
        while D[i] + k * t.T <= L:
            l = D[i] + k * t.T
            if sum(max(0, floor((l - D[j]) / s.T) + 1) * s.c_lc for j, s in enumerate(ts)) > l:
                return False
            k += 1
    return True


def exact_b2(ts, a):
    hc = [t for t in ts if t.is_hc]
    L = hyperperiod(ts)
    pts = set()
    for t in hc:
        g = t.T - a * t.T
        for off in (0, g, g + t.c_lc):
            k = 0
            while off + k * t.T <= L:
                pts.add(off + k * t.T)
                k += 1
    for l in pts:
        s = 0
        for t in hc:
            g = t.T - a * t.T
            full = max(0, floor((l - g) / t.T) + 1) * t.c_hc
            r = l - floor(l / t.T) * t.T
            done = max(0, t.c_lc - r + g) if g <= r < t.T else 0
            s += full - done
        if s > l:
            return False
    return True


@pytest.mark.parametrize("u", [0.7, 0.85, 0.95])
def test_float_checks_agree_with_exact_arithmetic(u):
    grid = [Fr(j, 12) for j in range(1, 13)]
    for i in range(12):
        ts = generate_taskset(GenParams(n=5, u_b=u, period_range=(5, 30), resolution=1),
                              rng_for(21, int(100 * u), i))
        an = DemandAnalyzer(ts)
        for a in grid:
            assert an.check_lc(float(a)).ok == exact_b1(ts, a)
            assert an.check_hc(float(a)).ok == exact_b2(ts, a)
