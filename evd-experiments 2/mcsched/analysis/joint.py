# created by Dr. Lalatendu Behera
"""Joint HC-scenario test of Easwaran (RTSS 2013, Theorem 2).

The test is evaluated by the C routine in ``_joint.c``, which is compiled on
first use.  It requires integer task parameters and integer virtual deadlines.

Horizon (Lemma "joint horizon" of the paper).  With
    U_LO = sum_all C_i(LC)/T_i,  U_HH = sum_HC C_i(HC)/T_i,
    K_H  = sum_HC C_i(HC),       K_L  = sum_all C_i(LC) + max_i T_i,
every pair with t2 - t1 >= K_H / (1 - U_HH), or with
t1 >= (K_L + K_H) / (1 - U_LO), satisfies the condition, so only the pairs
with t1 < H1 = ceil((K_L + K_H)/(1 - U_LO)) and t2 - t1 < Ht = ceil(K_H/(1 - U_HH))
are checked.  If U_LO >= 1 or U_HH >= 1 the test is not applied (reject).
"""
from __future__ import annotations

import ctypes
import os
import subprocess
from fractions import Fraction
from math import ceil
from typing import Optional, Sequence

import numpy as np

from ..model import Task

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "_joint.c")
_LIB = None

DEFAULT_BUDGET = 400_000_000


def _lib():
    global _LIB
    if _LIB is None:
        so = os.path.join(_HERE, "_joint_lib.so")
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(_SRC):
            tmp = so + f".{os.getpid()}.tmp"
            import shutil
            cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
            if cc is None:
                raise RuntimeError("No C compiler found. On macOS run: xcode-select --install")
            subprocess.check_call([cc, "-O3", "-shared", "-fPIC", "-o", tmp, _SRC])
            os.replace(tmp, so)
        lib = ctypes.CDLL(so)
        P = ctypes.POINTER(ctypes.c_longlong)
        lib.joint_first_violation.argtypes = [ctypes.c_int, P, P, P, P, ctypes.POINTER(ctypes.c_int),
                                              ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong, P]
        lib.joint_first_violation.restype = ctypes.c_int
        lib.joint_lhs.argtypes = [ctypes.c_int, P, P, P, P, ctypes.POINTER(ctypes.c_int),
                                  ctypes.c_longlong, ctypes.c_longlong]
        lib.joint_lhs.restype = ctypes.c_longlong
        lib.joint_t_violation.argtypes = [ctypes.c_int, P, P, P, P, ctypes.POINTER(ctypes.c_int),
                                          ctypes.c_longlong, ctypes.c_longlong, P]
        lib.joint_t_violation.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def _arr(x):
    return np.ascontiguousarray(np.asarray(x, dtype=np.int64))


def _ptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong))


class JointTest:
    """Easwaran's joint test for one task set; virtual deadlines are supplied per call."""

    def __init__(self, ts: Sequence[Task], budget: int = DEFAULT_BUDGET):
        for t in ts:
            if not all(float(v).is_integer() for v in (t.T, t.c_lc, t.c_hc)):
                raise ValueError("the joint test requires integer task parameters")
        self.ts = list(ts)
        self.n = len(ts)
        self.T = _arr([int(t.T) for t in ts])
        self.CL = _arr([int(t.c_lc) for t in ts])
        self.CH = _arr([int(t.c_hc) if t.is_hc else int(t.c_lc) for t in ts])
        self.hc = np.ascontiguousarray(np.array([1 if t.is_hc else 0 for t in ts], dtype=np.int32))
        self.budget = budget
        u_lo = sum(Fraction(int(t.c_lc), int(t.T)) for t in ts)
        u_hh = sum(Fraction(int(t.c_hc), int(t.T)) for t in ts if t.is_hc)
        k_h = sum(int(t.c_hc) for t in ts if t.is_hc)
        k_l = sum(int(t.c_lc) for t in ts) + max(int(t.T) for t in ts)
        self.applicable = u_lo < 1 and u_hh < 1
        if self.applicable:
            self.Ht = ceil(Fraction(k_h) / (1 - u_hh)) if k_h else 0
            self.H1 = ceil(Fraction(k_l + k_h) / (1 - u_lo))
        else:
            self.Ht = self.H1 = 0
        self.pairs_upper = self.Ht * self.H1
        self.backend = os.environ.get("EVD_JOINT_BACKEND", "c")
        self._xp = None
        self.xp_min_pairs = int(float(os.environ.get("EVD_JOINT_GPU_MIN",
                                                     "0" if self.backend == "numpy" else "4e6")))
        if self.backend != "c" and self.applicable:
            from .joint_xp import XPJoint, get_xp
            self._xp = XPJoint(get_xp(self.backend), self.T, self.CL, self.CH, self.hc,
                               self.H1, self.Ht, self.budget)

    def _dl(self, DL):
        DL = [int(round(d)) for d in DL]
        for d, t, c in zip(DL, self.T, self.CL):
            if not (c <= d <= t):
                raise ValueError("virtual deadline outside [C_i(LC), T_i]")
        return _arr(DL)

    def first_violation(self, DL) -> Optional[tuple]:
        """None if the joint condition holds for the virtual deadlines DL,
        (t1, t2, lhs) for the first violated pair, or ('budget',) if not applicable."""
        if not self.applicable:
            return ("budget",)
        dl = self._dl(DL)
        if self._xp is not None and self.H1 * self.Ht >= self.xp_min_pairs:
            return self._xp.first_violation(list(dl))
        out = _arr([0, 0, 0])
        r = _lib().joint_first_violation(self.n, _ptr(self.T), _ptr(dl), _ptr(self.CL), _ptr(self.CH),
                                         self.hc.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                                         self.H1, self.Ht, self.budget, _ptr(out))
        if r == 0:
            return None
        if r == 2:
            return ("budget",)
        return (int(out[0]), int(out[1]), int(out[2]))

    def holds(self, DL) -> bool:
        return self.first_violation(DL) is None

    def lhs(self, DL, t1: int, t2: int) -> int:
        dl = self._dl(DL)
        return int(_lib().joint_lhs(self.n, _ptr(self.T), _ptr(dl), _ptr(self.CL), _ptr(self.CH),
                                    self.hc.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), t1, t2))

    def t_violation(self, DL, t: int) -> Optional[tuple]:
        """First violated pair with t2 - t1 = t (None if all such pairs hold)."""
        dl = self._dl(DL)
        out = _arr([0, 0, 0])
        r = _lib().joint_t_violation(self.n, _ptr(self.T), _ptr(dl), _ptr(self.CL), _ptr(self.CH),
                                     self.hc.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), t, self.H1, _ptr(out))
        return (int(out[0]), int(out[1]), int(out[2])) if r else None
