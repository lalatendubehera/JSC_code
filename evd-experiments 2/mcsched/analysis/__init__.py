# created by Dr. Lalatendu Behera
"""Offline admission tests and the algorithm registry."""

from functools import partial

from .base import AdmissionResult
from .edfad import edf_ad, edf_ad_e
from .edfvd import edf_vd, edf_vd_factor
from .evd import evd
from .mcflex import mc_flex

MAIN_ALGORITHMS = {
    "EVD": evd,
    "MC-Flex": mc_flex,
    "EDF-AD": edf_ad,
    "EDF-VD": edf_vd,
}

EXTRA_ALGORITHMS = {
    "EDF-AD-E": edf_ad_e,
}

ABLATION_VARIANTS = {
    "EVD": partial(evd),
    "EVD (Test A only)": partial(evd, use_b=False),
    "EVD (Test B only)": partial(evd, use_a=False),
    "EVD (alpha_1-3 only)": partial(evd, candidates="util"),
}


def k_variant(K: int):
    return partial(evd, K=K)


__all__ = ["AdmissionResult", "evd", "edf_vd", "edf_vd_factor", "mc_flex",
           "edf_ad", "edf_ad_e", "MAIN_ALGORITHMS", "EXTRA_ALGORITHMS",
           "ABLATION_VARIANTS", "k_variant"]
