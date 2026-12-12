# created by Dr. Lalatendu Behera
"""Check that a joint-test backend gives exactly the same answers as the C reference.

    EVD_JOINT_BACKEND=cupy  python validation/check_backend.py      (GPU)
    EVD_JOINT_BACKEND=numpy python validation/check_backend.py      (CPU arrays)

Compares, on random integer task sets with random virtual deadlines:
first violated pair (or None/budget), the fixed-t scan, single LHS values, and the
final verdicts of ECDF, Gu-Easwaran and EVD (Tests A-E).  Any difference is printed
and the script exits with status 1.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

os.environ["EVD_JOINT_GPU_MIN"] = "0"
backend = os.environ.get("EVD_JOINT_BACKEND", "numpy")
if backend == "c":
    sys.exit("set EVD_JOINT_BACKEND to numpy or cupy")

from mcsched.model import Task
from mcsched.analysis import joint as J
from mcsched.analysis.easwaran import ecdf, gu_easwaran
from mcsched.analysis.evd import evd
from mcsched.generator import GenParams, generate_taskset, rng_for


def rand_set(rng):
    n = rng.randint(2, 7)
    ts = []
    for i in range(n):
        T = rng.randint(3, 60)
        cl = rng.randint(1, max(1, T // 4))
        if i == 0 or rng.random() < 0.55:
            ts.append(Task(T, "HC", cl, min(T, cl * rng.randint(2, 4))))
        else:
            ts.append(Task(T, "LC", cl, cl))
    return ts


def run(ts_list, n_vd=3):
    bad = 0
    rng = random.Random(2)
    for ts in ts_list:
        os.environ["EVD_JOINT_BACKEND"] = "c"
        ref = J.JointTest(ts)
        os.environ["EVD_JOINT_BACKEND"] = backend
        alt = J.JointTest(ts)
        if not ref.applicable:
            continue
        for _ in range(n_vd):
            DL = [rng.randint(t.c_lc, t.T) if t.is_hc else t.T for t in ts]
            a, b = ref.first_violation(DL), alt.first_violation(DL)
            if a != b:
                bad += 1; print("first_violation differs", ts, DL, a, b)
            for t in (1, 2, 5, max(1, ref.Ht // 2), max(1, ref.Ht - 1)):
                a, b = ref.t_violation(DL, t), alt.t_violation(DL, t)
                if a != b:
                    bad += 1; print("t_violation differs", ts, DL, t, a, b)
            for _ in range(5):
                t1 = rng.randint(0, ref.H1); t2 = t1 + rng.randint(1, ref.Ht + 5)
                if ref.lhs(DL, t1, t2) != alt.lhs(DL, t1, t2):
                    bad += 1; print("lhs differs", ts, DL, t1, t2)
    return bad


def verdicts(ts_list):
    bad = 0
    for ts in ts_list:
        out = {}
        for be in ("c", backend):
            os.environ["EVD_JOINT_BACKEND"] = be
            out[be] = (ecdf(ts).accepted, gu_easwaran(ts).accepted, evd(ts, c_step=1.0, use_joint=True).accepted)
        if out["c"] != out[backend]:
            bad += 1; print("verdicts differ", ts, out)
    return bad


if __name__ == "__main__":
    if backend == "cupy":
        from mcsched.analysis.joint_xp import set_device
        set_device(0)
    rng = random.Random(1)
    small = [rand_set(rng) for _ in range(300)]
    big = [generate_taskset(GenParams(n=10, u_b=u, resolution=1), rng_for(9, int(u * 100), k))
           for u in (0.85, 0.9, 0.95) for k in range(4)]
    b1 = run(small)
    b2 = run(big, n_vd=1)
    b3 = verdicts(small[:120] + big[:4])
    total = b1 + b2 + b3
    print(f"backend={backend}: {len(small)} small and {len(big)} large task sets checked, differences: {total}")
    sys.exit(1 if total else 0)
