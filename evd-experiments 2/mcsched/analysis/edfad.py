# created by Dr. Lalatendu Behera
"""EDF-AD and EDF-AD-E offline tests (Lee et al., MC-ADAPT, ACM TECS 2017).

EDF-AD (Theorem 5.10), with the EDF-VD factor x = U_HC^LC / (1 - U_LC^LC):
  (6)  U_LC^LC + U_HC^LC / x <= 1
  (7)  x U_LC^LC + sum_{HC} max(C_i(LC)/(x T_i), C_i(HC)/T_i) <= 1

EDF-AD-E (Theorem 6.5), with x = min(1, (1 - U_HC^HC) / U_LC^LC) and the
HI-mode-preferred set F = {HC tasks : C_i(LC)/(x T_i) > C_i(HC)/T_i}:
  (10) U_LC^LC + sum_{HC} min(C_i(LC)/(x T_i), C_i(HC)/T_i) <= 1
  (11) x U_LC^LC + U_HC^HC <= 1

Note: condition (7) implies the EDF-VD condition x U_LC^LC + U_HC^HC <= 1,
hence every set admitted by EDF-AD is admitted by EDF-VD (cf. Example 6.1 of
MC-ADAPT).  EDF-AD-E coincides with Test A of EVD.
"""

from __future__ import annotations

from ..model import U_HC_HC, U_HC_LC, U_LC_LC
from .base import EPS, AdmissionResult, reject

NAME = "EDF-AD"
NAME_E = "EDF-AD-E"


def edf_ad(ts) -> AdmissionResult:
    ull, uhl = U_LC_LC(ts), U_HC_LC(ts)
    if ull >= 1.0:
        return reject(NAME)
    x = uhl / (1.0 - ull)
    if not (0.0 < x <= 1.0 + EPS):
        return reject(NAME, x=x)
    x = min(x, 1.0)
    c6 = ull + uhl / x <= 1.0 + EPS
    c7 = x * ull + sum(max(t.u_lc / x, t.u_hc) for t in ts if t.is_hc) <= 1.0 + EPS
    if c6 and c7:
        return AdmissionResult(True, NAME, "Thm5.10",
                               [x if t.is_hc else 1.0 for t in ts], frozenset(), {"x": x})
    return reject(NAME, x=x)


def edf_ad_e(ts) -> AdmissionResult:
    ull, uhh = U_LC_LC(ts), U_HC_HC(ts)
    x = 1.0 if ull <= 0.0 else min(1.0, (1.0 - uhh) / ull)
    if x <= 0.0:
        return reject(NAME_E, x=x)
    c10 = ull + sum(min(t.u_lc / x, t.u_hc) for t in ts if t.is_hc) <= 1.0 + EPS
    c11 = x * ull + uhh <= 1.0 + EPS
    if c10 and c11:
        F = frozenset(i for i, t in enumerate(ts) if t.is_hc and t.u_lc / x > t.u_hc)
        alpha = [1.0 if (i in F or not t.is_hc) else x for i, t in enumerate(ts)]
        return AdmissionResult(True, NAME_E, "Thm6.5", alpha, F, {"x": x})
    return reject(NAME_E, x=x)
