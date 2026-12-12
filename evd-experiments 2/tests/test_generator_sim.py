# created by Dr. Lalatendu Behera
"""Tests of the generator and of the runtime simulator."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcsched.analysis import evd
from mcsched.generator import GenParams, generate_taskset, rng_for, uunifast
from mcsched.model import U_B, Task, hyperperiod
from mcsched.sim import Job, generate_jobs, simulate


def test_uunifast_sums_to_total():
    u = uunifast(10, 0.7, rng_for(0))
    assert u.sum() == pytest.approx(0.7) and (u >= 0).all()


@pytest.mark.parametrize("u", [0.05, 0.5, 0.95])
@pytest.mark.parametrize("p_hc", [0.4, 0.9])
def test_generator_hits_target(u, p_hc):
    for i in range(30):
        ts = generate_taskset(GenParams(n=10, u_b=u, p_hc=p_hc), rng_for(5, i))
        assert len(ts) == 10
        assert U_B(ts) == pytest.approx(u, abs=0.005)
        n_hc = sum(t.is_hc for t in ts)
        assert n_hc == min(max(round(p_hc * 10), 1), 9)
        assert all(1 <= t.c_lc <= t.c_hc <= t.T for t in ts)


def test_generator_is_deterministic():
    a = generate_taskset(GenParams(), rng_for(9, 9))
    b = generate_taskset(GenParams(), rng_for(9, 9))
    assert a == b


def _manual_jobs(ts, horizon, overrun):
    jobs = []
    for i, t in enumerate(ts):
        a = 0
        while a < horizon:
            d = t.c_hc if overrun(i, a) else t.c_lc
            jobs.append(Job(i, a, a + t.T, float(d)))
            a += t.T
    jobs.sort(key=lambda j: (j.release, j.task))
    return jobs


def test_simulator_detects_known_counterexample():
    """Task set accepted by the flawed bound of the original manuscript
    (alpha = 3/4): HC deadline miss at t = 12."""
    ts = [Task(3, "HC", 1, 2), Task(6, "LC", 2, 2), Task(12, "HC", 2, 4)]
    jobs = _manual_jobs(ts, 12, lambda i, a: (i == 0 and a >= 3) or i == 2)
    r = simulate(ts, [0.75, 1.0, 0.75], frozenset(), jobs)
    assert r.hc_misses == 1 and r.switch_time == pytest.approx(4)


def test_simulator_table1_evd_no_miss_any_switch():
    ts = [Task(4, "LC", 1, 1), Task(3, "HC", 1, 2), Task(6, "HC", 1, 2)]
    adm = evd(ts)
    for first in range(12):
        jobs = _manual_jobs(ts, 24, lambda i, a: ts[i].is_hc and a >= first)
        r = simulate(ts, adm.alpha, adm.fixed, jobs)
        assert r.hc_misses == 0 and r.lc_misses == 0


@pytest.mark.parametrize("u", [0.8, 0.95])
def test_admitted_sets_never_miss_hc_deadlines(u):
    for i in range(15):
        ts = generate_taskset(GenParams(n=8, u_b=u), rng_for(11, int(100 * u), i))
        adm = evd(ts)
        if not adm.accepted:
            continue
        hor = min(hyperperiod(ts), 10 * max(t.T for t in ts))
        for k, (rel, exe, p) in enumerate([("periodic", "worst", 0.5), ("sporadic", "worst", 0.2),
                                           ("sporadic", "random", 1.0)]):
            jobs = generate_jobs(ts, hor, rng_for(12, i, k), release=rel, execution=exe, p_overrun=p)
            for sb in (False, True):
                r = simulate(ts, adm.alpha, adm.fixed, [Job(j.task, j.release, j.deadline, j.demand)
                                                        for j in jobs], switch_back=sb)
                assert r.hc_misses == 0 and r.lc_misses == 0
