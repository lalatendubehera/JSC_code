# created by Dr. Lalatendu Behera
"""Task model of Section 3 of the paper.

A task is the 4-tuple tau_i = (T_i, chi_i, C_i(LC), C_i(HC)) with implicit
deadline T_i.  All parameters are positive integers and C_i(LC) <= C_i(HC).
For LC tasks C_i(HC) is irrelevant; we store C_i(HC) = C_i(LC).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from typing import Iterable, List, Sequence

LC = "LC"
HC = "HC"


@dataclass(frozen=True)
class Task:
    T: int
    crit: str
    c_lc: int
    c_hc: int

    def __post_init__(self):
        if self.crit not in (LC, HC):
            raise ValueError(f"criticality must be 'LC' or 'HC', got {self.crit!r}")
        if not (self.T > 0 and self.c_lc > 0 and self.c_hc >= self.c_lc):
            raise ValueError(f"invalid task parameters {self}")

    @property
    def is_hc(self) -> bool:
        return self.crit == HC

    @property
    def u_lc(self) -> float:
        """C_i(LC) / T_i"""
        return self.c_lc / self.T

    @property
    def u_hc(self) -> float:
        """C_i(HC) / T_i"""
        return self.c_hc / self.T


TaskSet = List[Task]



def _select(ts: Sequence[Task], idx: Iterable[int] | None):
    if idx is None:
        return ts
    return [ts[i] for i in idx]


def U_LC_LC(ts: Sequence[Task], idx=None) -> float:
    """U_{LC}^{LC}: LC-scenario utilization of the LC tasks."""
    return sum(t.u_lc for t in _select(ts, idx) if not t.is_hc)


def U_HC_LC(ts: Sequence[Task], idx=None) -> float:
    """U_{HC}^{LC}: LC-scenario utilization of the HC tasks."""
    return sum(t.u_lc for t in _select(ts, idx) if t.is_hc)


def U_HC_HC(ts: Sequence[Task], idx=None) -> float:
    """U_{HC}^{HC}: HC-scenario utilization of the HC tasks."""
    return sum(t.u_hc for t in _select(ts, idx) if t.is_hc)


def U_LC_scenario(ts: Sequence[Task]) -> float:
    """U_{LC}^{LC}(Gamma) + U_{HC}^{LC}(Gamma)."""
    return U_LC_LC(ts) + U_HC_LC(ts)


def U_B(ts: Sequence[Task]) -> float:
    """Normalized utilization max(U_LC^LC + U_HC^LC, U_HC^HC) used on the x-axes."""
    return max(U_LC_scenario(ts), U_HC_HC(ts))


def hc_indices(ts: Sequence[Task]) -> List[int]:
    return [i for i, t in enumerate(ts) if t.is_hc]


def lc_indices(ts: Sequence[Task]) -> List[int]:
    return [i for i, t in enumerate(ts) if not t.is_hc]


def hyperperiod(ts: Sequence[Task]) -> int:
    h = 1
    for t in ts:
        h = h * t.T // gcd(h, t.T)
    return h


def describe(ts: Sequence[Task]) -> str:
    rows = [f"{'i':>3} {'chi':>3} {'T':>9} {'C(LC)':>9} {'C(HC)':>9}"]
    for i, t in enumerate(ts, 1):
        rows.append(f"{i:>3} {t.crit:>3} {t.T:>9} {t.c_lc:>9} {t.c_hc:>9}")
    rows.append(f"U_LC^LC={U_LC_LC(ts):.4f}  U_HC^LC={U_HC_LC(ts):.4f}  "
                f"U_HC^HC={U_HC_HC(ts):.4f}  U_B={U_B(ts):.4f}")
    return "\n".join(rows)
