# created by Dr. Lalatendu Behera
"""Unit tests of the admission tests against the examples of the papers."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcsched.analysis import edf_ad, edf_ad_e, edf_vd, evd, mc_flex
from mcsched.analysis.dbf import DemandAnalyzer, dbf_hc_task, dbf_lc_task
from mcsched.analysis.evd import candidate_factors
from mcsched.generator import GenParams, generate_taskset, rng_for
from mcsched.model import Task

TABLE1 = [Task(4, "LC", 1, 1), Task(3, "HC", 1, 2), Task(6, "HC", 1, 2)]


def mcadapt(u1h):
    """Table 1 of MC-ADAPT (T = 100); u1h = 0.35 (Ex. 5.11) or 0.45 (Ex. 6.1)."""
    return [Task(100, "HC", 10, int(round(100 * u1h))), Task(100, "HC", 20, 30),
            Task(100, "LC", 18, 18), Task(100, "LC", 12, 12), Task(100, "LC", 10, 10)]


def test_table1_rejected_by_competitors():
    for f in (edf_vd, mc_flex, edf_ad, edf_ad_e):
        assert not f(TABLE1).accepted


def test_table1_accepted_by_evd_test_b():
    r = evd(TABLE1, c_step=1.0)
    assert r.accepted and r.test == "B"
    assert r.info["alpha_star"] == pytest.approx(1 / 3)
    assert r.virtual_deadlines(TABLE1) == pytest.approx([4, 1, 2])


def test_table1_dbf_values_of_paper_table2():
    """Table 2 of the paper (alpha* = 1/3)."""
    lo = [1, 2, 2, 4, 4, 4, 5, 7, 7, 8, 8, 9]
    hi = [0, 1, 2, 3, 5, 6, 6, 7, 8, 9, 11, 12]
    for l in range(1, 13):
        assert sum(dbf_lc_task(t, 1 / 3, l) for t in TABLE1) == pytest.approx(lo[l - 1])
        assert sum(dbf_hc_task(t, 1 / 3, l) for t in TABLE1 if t.is_hc) == pytest.approx(hi[l - 1])


def test_table1_other_candidates_fail():
    an = DemandAnalyzer(TABLE1)
    assert not an.check_lc(1 / 4).ok
    assert not an.check_hc(1 / 2).ok
    assert not an.check_hc(2 / 3).ok


def test_mcadapt_example_5_11():
    ts = mcadapt(0.35)
    assert edf_ad(ts).accepted and edf_vd(ts).accepted


def test_mcadapt_example_6_1_edf_ad_loses_to_edf_vd():
    ts = mcadapt(0.45)
    assert edf_vd(ts).accepted and not edf_ad(ts).accepted and edf_ad_e(ts).accepted


def test_candidate_set_contains_alphas_and_grid():
    S = candidate_factors(TABLE1, K=120)
    assert S == sorted(S) and S[-1] == 1.0
    for a in (0.25, 0.5, 2 / 3, 1 / 3):
        assert any(abs(a - s) < 1e-12 for s in S)


@pytest.mark.parametrize("u", [0.5, 0.7, 0.8, 0.9, 0.95])
def test_dominance_on_random_sets(u):
    """Dominance theorem: EDF-VD, MC-Flex, EDF-AD, Ekberg-Yi admitted => EVD admitted;
    EDF-AD => EDF-VD; EDF-AD-E == Test A."""
    for i in range(80):
        ts = generate_taskset(GenParams(n=10, u_b=u), rng_for(1, int(u * 100), i))
        e = evd(ts)
        for f in (edf_vd, mc_flex, edf_ad, edf_ad_e):
            if f(ts).accepted:
                assert e.accepted
        if i % 4 == 0:
            from mcsched.analysis.ekberg_yi import ekberg_yi
            if ekberg_yi(ts, step=1000.0).accepted:
                assert e.accepted
        if edf_ad(ts).accepted:
            assert edf_vd(ts).accepted
        assert edf_ad_e(ts).accepted == (e.accepted and e.test == "A")


@pytest.mark.parametrize("u", [0.6, 0.9])
def test_monotonicity_lemmas(u):
    """Lemmas 2-3: (B1) upward closed, (B2) downward closed in alpha."""
    grid = [j / 24 for j in range(1, 25)]
    for i in range(15):
        ts = generate_taskset(GenParams(n=6, u_b=u, period_range=(10, 100), resolution=1),
                              rng_for(3, i))
        an = DemandAnalyzer(ts)
        lo = [an.check_lc(a).ok for a in grid]
        hi = [an.check_hc(a).ok for a in grid]
        assert all(not (lo[j] and not lo[j + 1]) for j in range(23))
        assert all(not (hi[j + 1] and not hi[j]) for j in range(23))


def test_ekberg_yi_greedy_tuning():
    """Ekberg-Yi greedy tuning: accepts Table 1 (integer time, step 1) and
    returns virtual deadlines that satisfy (B1)/(B2)."""
    from mcsched.analysis.ekberg_yi import _PerTaskDBF, ekberg_yi
    import numpy as np
    r = ekberg_yi(TABLE1, step=1)
    assert r.accepted
    an = _PerTaskDBF(TABLE1, 10 ** 6)
    D = np.array(r.virtual_deadlines(TABLE1))
    assert an.lo_ok(D) and an.first_hi_violation(D) is None


WITNESS = [Task(2, "LC", 1, 1), Task(10, "HC", 1, 2), Task(6, "HC", 2, 4)]


def test_witness_admitted_only_by_evd():
    from mcsched.analysis.ekberg_yi import ekberg_yi
    for f in (edf_vd, mc_flex, edf_ad, edf_ad_e):
        assert not f(WITNESS).accepted
    assert not ekberg_yi(WITNESS, step=1.0).accepted
    r = evd(WITNESS, c_step=1.0)
    assert r.accepted and r.test == "B"
    assert r.info["alpha_star"] == pytest.approx(0.5)
    assert r.virtual_deadlines(WITNESS) == pytest.approx([2, 5, 3])


def _rand_int_set(rng, n_max=5, t_max=20):
    from mcsched.model import Task as _T
    n = rng.randint(2, n_max); ts = []
    for i in range(n):
        T = rng.randint(3, t_max); cl = rng.randint(1, max(1, T // 4))
        if i == 0 or rng.random() < 0.5:
            ts.append(_T(T, "HC", cl, min(T, cl * rng.randint(2, 4))))
        else:
            ts.append(_T(T, "LC", cl, cl))
    return ts


def test_joint_dominates_b2_and_horizon():
    """Easwaran's Theorem 3: (B2) => (J) for the same virtual deadlines; and no
    violation beyond the horizon of Lemma 'joint horizon'."""
    import random
    import numpy as np
    from mcsched.analysis.joint import JointTest
    from mcsched.analysis.ekberg_yi import _PerTaskDBF
    rng = random.Random(5)
    checked = 0
    for k in range(400):
        ts = _rand_int_set(rng)
        jt = JointTest(ts)
        if not jt.applicable:
            continue
        DL = [rng.randint(t.c_lc, t.T) if t.is_hc else t.T for t in ts]
        an = _PerTaskDBF(ts, 10 ** 7)
        if an.first_hi_violation(np.array(DL, float)) is None:
            assert jt.holds(DL)
            checked += 1
        if k % 20 == 0:
            ming = min(t.T - d for t, d in zip(ts, DL) if t.is_hc)
            for t1 in range(0, 2 * jt.H1 + 2):
                for t in range(ming + 1, 2 * jt.Ht + 2):
                    if t1 >= jt.H1 or t >= jt.Ht:
                        assert jt.lhs(DL, t1, t1 + t) <= t1 + t
    assert checked > 50


def test_joint_tunings_certified_and_included():
    """ECDF and Gu-Easwaran accept only certified configurations; EVD (full) admits
    everything they admit (Lemma lem:eDE)."""
    import random
    import numpy as np
    from mcsched.analysis.easwaran import ecdf, gu_easwaran
    from mcsched.analysis.joint import JointTest
    from mcsched.analysis.ekberg_yi import _PerTaskDBF
    rng = random.Random(9)
    for _ in range(150):
        ts = _rand_int_set(rng, 4, 16)
        e = evd(ts, c_step=1.0, use_joint=True)
        for f in (ecdf, gu_easwaran):
            r = f(ts)
            if r.accepted:
                DL = list(r.info["vd"])
                assert _PerTaskDBF(ts, 10 ** 7).lo_ok(np.array(DL, float))
                assert JointTest(ts).holds(DL)
                assert e.accepted


W1 = [Task(4, "LC", 2, 2), Task(15, "HC", 3, 10), Task(8, "HC", 1, 2)]


def test_w1_only_common_factor():
    from mcsched.analysis.easwaran import ecdf
    from mcsched.analysis.ekberg_yi import ekberg_yi
    r = evd(W1, c_step=1.0, use_joint=True)
    assert r.accepted and r.test == "B" and r.info.get("joint")
    assert not ecdf(W1).accepted
    assert not ekberg_yi(W1, step=1.0).accepted
    for f in (edf_vd, mc_flex, edf_ad):
        assert not f(W1).accepted


def test_seeded_tuning_test_f_certified():
    """Test F (tunings seeded with common scaling factors) accepts only configurations
    for which (B1) and (J) hold, with C(LC) <= T' <= T; EVD runs it after Tests D and E."""
    import random
    import numpy as np
    from mcsched.analysis.evd_ext import test_f
    from mcsched.analysis.joint import JointTest
    from mcsched.analysis.ekberg_yi import _PerTaskDBF
    rng = random.Random(11)
    hits = 0
    for _ in range(150):
        ts = _rand_int_set(rng, 4, 16)
        r = test_f(ts)
        if r.accepted:
            hits += 1
            DL = list(r.info["vd"])
            assert all(t.c_lc <= d <= t.T for d, t in zip(DL, ts))
            assert _PerTaskDBF(ts, 10 ** 7).lo_ok(np.array(DL, float))
            assert JointTest(ts).holds(DL)
            assert evd(ts, c_step=1.0, use_joint=True).accepted
    assert hits > 0
