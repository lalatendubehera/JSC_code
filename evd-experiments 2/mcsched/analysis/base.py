# created by Dr. Lalatendu Behera
"""Common result type for all offline admission tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence

from ..model import Task

EPS = 1e-12


@dataclass
class AdmissionResult:
    """Outcome of an offline admission test.

    Attributes
    ----------
    accepted : whether the task set is admitted.
    algorithm: name of the algorithm (e.g. "EVD", "EDF-VD").
    test     : which sub-test admitted the set (e.g. "A", "B", "V0", "V1").
    alpha    : per-task scaling factors alpha_i (virtual deadline T'_i =
               alpha_i T_i in the LC scenario); 1.0 for LC tasks.
    fixed    : indices of fixed-mode HC tasks (budget C(HC), deadline T_i,
               never trigger a scenario switch).
    info     : diagnostic data (candidate scaling factor, number of DBF
               points inspected, ...).
    """
    accepted: bool
    algorithm: str
    test: Optional[str] = None
    alpha: Optional[List[float]] = None
    fixed: FrozenSet[int] = frozenset()
    info: Dict = field(default_factory=dict)

    def virtual_deadlines(self, ts: Sequence[Task]) -> List[float]:
        """Relative deadlines T'_i used in the LC scenario."""
        if self.alpha is None:
            raise ValueError("no configuration: task set was rejected")
        return [a * t.T for a, t in zip(self.alpha, ts)]


def reject(algorithm: str, **info) -> AdmissionResult:
    return AdmissionResult(False, algorithm, info=info)


def uniform_config(ts: Sequence[Task], x: float) -> List[float]:
    """alpha_i = x for HC tasks and 1 for LC tasks."""
    return [x if t.is_hc else 1.0 for t in ts]
