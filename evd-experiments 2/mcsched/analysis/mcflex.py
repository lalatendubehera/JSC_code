# created by Dr. Lalatendu Behera
"""MC-Flex offline tests (Lee and Lee, IEEE TC 2022, Theorems 2 and 3).

x_M = min{1, (1 - U_HC^HC) / U_LC^LC}  (x_M = 1 if U_LC^LC = 0)
F   = {HC tasks tau_i : C_i(LC)/(x_M T_i) > C_i(HC)/T_i}   (fixed-mode tasks)

basic   : U_LC^LC + U_HC^LC / x_M <= 1        and  x_M U_LC^LC + U_HC^HC <= 1
advanced: U_LC^LC + sum_{HC\\F} C_i(LC)/(x_M T_i) + sum_F C_i(HC)/T_i <= 1
                                               and  x_M U_LC^LC + U_HC^HC <= 1
MC-Flex admits Gamma if either test succeeds.
"""

from __future__ import annotations

from ..model import U_HC_HC, U_HC_LC, U_LC_LC
from .base import EPS, AdmissionResult, reject

NAME = "MC-Flex"


def mcflex_factor(ts) -> float:
    ull, uhh = U_LC_LC(ts), U_HC_HC(ts)
    if ull <= 0.0:
        return 1.0
    return min(1.0, (1.0 - uhh) / ull)


def fixed_mode_set(ts, x: float) -> frozenset:
    return frozenset(i for i, t in enumerate(ts) if t.is_hc and t.c_lc > x * t.c_hc)


def mc_flex(ts, variant: str = "either") -> AdmissionResult:
    ull, uhl, uhh = U_LC_LC(ts), U_HC_LC(ts), U_HC_HC(ts)
    x = mcflex_factor(ts)
    if x <= 0.0:
        return reject(NAME, x=x)
    hi_ok = x * ull + uhh <= 1.0 + EPS
    if not hi_ok:
        return reject(NAME, x=x)
    alpha_all = [x if t.is_hc else 1.0 for t in ts]
    if variant in ("basic", "either") and ull + uhl / x <= 1.0 + EPS:
        return AdmissionResult(True, NAME, "basic", alpha_all, frozenset(), {"x": x})
    if variant in ("advanced", "either"):
        F = fixed_mode_set(ts, x)
        lhs = ull + sum((t.u_hc if i in F else t.u_lc / x)
                        for i, t in enumerate(ts) if t.is_hc)
        if lhs <= 1.0 + EPS:
            alpha = [1.0 if (i in F or not t.is_hc) else x for i, t in enumerate(ts)]
            return AdmissionResult(True, NAME, "advanced", alpha, F, {"x": x})
    return reject(NAME, x=x)
