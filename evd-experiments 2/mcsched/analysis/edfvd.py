# created by Dr. Lalatendu Behera
"""EDF-VD (Baruah et al., ECRTS 2012), Eqs. (1)-(2) of the paper.

Admits Gamma iff
  (V0) U_LC^LC + U_HC^HC <= 1                        (plain EDF, x = 1), or
  (V1) U_LC^LC < 1 and x U_LC^LC + U_HC^HC <= 1,  x = U_HC^LC / (1 - U_LC^LC).
"""

from __future__ import annotations

from ..model import U_HC_HC, U_HC_LC, U_LC_LC
from .base import EPS, AdmissionResult, reject, uniform_config

NAME = "EDF-VD"


def edf_vd_factor(ts) -> float | None:
    """The EDF-VD scaling factor x of Eq. (2), or None if undefined."""
    ull = U_LC_LC(ts)
    if ull >= 1.0:
        return None
    return U_HC_LC(ts) / (1.0 - ull)


def edf_vd(ts) -> AdmissionResult:
    ull, uhl, uhh = U_LC_LC(ts), U_HC_LC(ts), U_HC_HC(ts)
    if ull + uhh <= 1.0 + EPS:
        return AdmissionResult(True, NAME, "V0", uniform_config(ts, 1.0),
                               info={"x": 1.0})
    x = edf_vd_factor(ts)
    if x is None or not (0.0 < x <= 1.0 + EPS):
        return reject(NAME, x=x)
    x = min(x, 1.0)
    if x * ull + uhh <= 1.0 + EPS:
        return AdmissionResult(True, NAME, "V1", uniform_config(ts, x), info={"x": x})
    return reject(NAME, x=x)
