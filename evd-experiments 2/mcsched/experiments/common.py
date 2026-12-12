# created by Dr. Lalatendu Behera
"""Shared infrastructure of the experiments: configuration, deterministic
seeding, parallel evaluation of task sets, caching of raw results."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
import zlib
from dataclasses import asdict, dataclass, field
from functools import partial
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..analysis import EXTRA_ALGORITHMS, MAIN_ALGORITHMS, evd
from ..analysis.base import AdmissionResult
from ..generator import GenParams, generate_taskset, generate_taskset_split, rng_for
from ..model import U_B, U_HC_HC, U_LC_scenario
from ..output import csvio

U_GRID = [round(0.05 * k, 2) for k in range(1, 20)]
MAIN = list(MAIN_ALGORITHMS)
ALL = MAIN + list(EXTRA_ALGORITHMS)


@dataclass
class RunConfig:
    n_sets: int = 1000
    jobs: int = 1
    seed: int = 2026
    out_dir: str = "results"
    K: int = 120
    max_points: int = 2_000_000
    png: bool = True
    sim_sets: int = 100
    sim_runs: int = 5
    verbose: bool = True

    def path(self, *parts: str) -> str:
        p = os.path.join(self.out_dir, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p


def log(cfg: RunConfig, msg: str):
    if cfg.verbose:
        print(time.strftime("[%H:%M:%S] ") + msg, flush=True)



def get_algorithm(name: str, K: int, max_points: int,
                  resolution: int = 1000) -> Callable[..., AdmissionResult]:
    """Resolve an algorithm by name.

    The time unit of Test C and of Ekberg-Yi is 1 ms = `resolution` ticks
    (the granularity of the generated periods), unless given explicitly as
    'Ekberg-Yi@<step>'.

    EVD variants (ablation):
      'EVD'       Tests A, B, C (Algorithm 1)
      'EVD-AB'    Tests A and B only
      'EVD-A'     Test A only           'EVD-B'  Test B only
      'EVD-C'     Test C only (= Ekberg-Yi greedy tuning behind the necessary conditions)
      'EVD-util'  Tests A, B, C with B restricted to alpha_1..alpha_3
      'EVD-K=<k>' Tests A, B, C with grid resolution k
      'EVD-full'  Tests A-E with the joint test (integer task parameters; E14)
      'EVD-ABC+J' Tests A-C with the joint check in Test B (no Tests D, E)
    Baselines with the joint test of Easwaran (integer parameters only):
      'ECDF'        Easwaran, RTSS 2013          'Gu-Easwaran'  Gu and Easwaran, TECS 2017
    """
    step = float(resolution)
    base = dict(K=K, max_points=max_points, use_c=True, c_step=step)
    variants = {
        "EVD": {},
        "EVD-AB": dict(use_c=False),
        "EVD-A": dict(use_b=False, use_c=False),
        "EVD-B": dict(use_a=False, use_c=False),
        "EVD-C": dict(use_a=False, use_b=False),
        "EVD-util": dict(candidates="util"),
        "EVD-full": dict(use_joint=True),
        "EVD-ABC+J": dict(use_joint=True, use_c=True),
    }
    if name in variants and name != "EVD-ABC+J":
        return partial(evd, **{**base, **variants[name]})
    if name.startswith("EVD-K="):
        return partial(evd, **{**base, "K": int(name.split("=")[1])})
    if name == "EVD-ABC+J":
        import importlib
        _e = importlib.import_module("mcsched.analysis.evd")
        def _abcj(ts, **kw):
            r = _e.evd(ts, **{**base, "use_joint": False})
            if r.accepted:
                return r
            rb = _e.test_b(ts, K, "full", max_points, use_joint=True)
            return rb if rb.accepted else r
        return _abcj
    if name == "ECDF":
        from ..analysis.easwaran import ecdf
        return partial(ecdf, max_points=max_points)
    if name == "Gu-Easwaran":
        from ..analysis.easwaran import gu_easwaran
        return partial(gu_easwaran, max_points=max_points)
    if name.startswith("Ekberg-Yi"):
        from ..analysis.ekberg_yi import ekberg_yi
        st = float(name.split("@")[1]) if "@" in name else step
        return partial(ekberg_yi, step=st, max_points=max_points)
    if name in MAIN_ALGORITHMS:
        return MAIN_ALGORITHMS[name]
    if name in EXTRA_ALGORITHMS:
        return EXTRA_ALGORITHMS[name]
    raise KeyError(name)



@dataclass(frozen=True)
class Point:
    """One data point = one task-set population.

    kind 'std'  : generate_taskset(gen)
    kind 'split': generate_taskset_split(gen.n, u_lc, u_hh, gen)
    kind 'inc'  : generate_taskset_incremental(gen.u_b, ...) (integer setting, E14)
    """
    gen: GenParams
    kind: str = "std"
    u_lc: float = 0.0
    u_hh: float = 0.0

    def key(self) -> int:
        d = asdict(self)
        return zlib.crc32(json.dumps(d, sort_keys=True, default=str).encode())

    def make(self, rng):
        if self.kind == "split":
            return generate_taskset_split(self.gen.n, self.u_lc, self.u_hh, self.gen, rng)
        if self.kind == "inc":
            from ..generator import generate_taskset_incremental
            return generate_taskset_incremental(self.gen.u_b, rng, period_range=self.gen.period_range,
                                                p_hc=self.gen.p_hc, cf=self.gen.cf)
        return generate_taskset(self.gen, rng)


def _eval_one(args):
    point, idx, seed, algos, K, max_points = args
    ts = point.make(rng_for(seed, point.key(), idx))
    row = {"set": idx, "n": len(ts), "u_b": round(U_B(ts), 6),
           "u_lc": round(U_LC_scenario(ts), 6), "u_hh": round(U_HC_HC(ts), 6)}
    for a in algos:
        t0 = time.perf_counter()
        r = get_algorithm(a, K, max_points, point.gen.resolution)(ts)
        row[a] = int(r.accepted)
        row[a + ":test"] = r.test or ""
        row[a + ":time"] = round(time.perf_counter() - t0, 6)
        if a.startswith("EVD") or a.startswith("Ekberg-Yi"):
            row[a + ":alpha"] = r.info.get("alpha_star", r.info.get("alpha_A", ""))
            row[a + ":points"] = r.info.get("points", 0)
            row[a + ":budget"] = int(bool(r.info.get("budget", False)))
            row[a + ":reached"] = r.info.get("reached", "")
    return row


def evaluate_point(cfg: RunConfig, point: Point, algos: Sequence[str],
                   n_sets: Optional[int] = None, pool=None) -> List[Dict]:
    """Evaluate `n_sets` task sets of a data point (cached on disk)."""
    n_sets = n_sets or cfg.n_sets
    tag = zlib.crc32(("|".join(algos) + f"|{cfg.K}|{cfg.max_points}").encode())
    cache = cfg.path("cache", f"p{point.key()}_s{cfg.seed}_n{n_sets}_a{tag}.csv")
    if os.path.exists(cache):
        rows = csvio.read_rows(cache)
        for r in rows:
            for a in algos:
                r[a] = int(r[a])
        return rows
    tasks = [(point, i, cfg.seed, tuple(algos), cfg.K, cfg.max_points) for i in range(n_sets)]
    if pool is not None:
        rows = list(pool.imap(_eval_one, tasks, chunksize=max(1, n_sets // (8 * cfg.jobs))))
    else:
        rows = [_eval_one(t) for t in tasks]
    csvio.write_rows(cache, rows)
    return rows


def sweep(cfg: RunConfig, points: Dict, algos: Sequence[str], pool=None,
          n_sets: Optional[int] = None) -> Dict:
    """Evaluate several labelled points; returns {label: rows}."""
    out = {}
    for label, p in points.items():
        t0 = time.time()
        out[label] = evaluate_point(cfg, p, algos, n_sets, pool)
        acc = {a: sum(r[a] for r in out[label]) for a in algos}
        log(cfg, f"  {label}: {acc}  ({time.time() - t0:.1f}s)")
    return out


def counts(rows_by_label: Dict, algos: Sequence[str]) -> Dict[str, Dict]:
    return {lab: {a: sum(int(r[a]) for r in rows) for a in algos}
            for lab, rows in rows_by_label.items()}


def weighted_schedulability(xs: Sequence[float], accepted: Sequence[float]) -> float:
    """sum_U U * S(U) / sum_U U  (Bastoni et al.)."""
    num = sum(x * a for x, a in zip(xs, accepted))
    den = sum(xs)
    return num / den if den else 0.0


def _gpu_worker_init(counter):
    """Assign a GPU to each worker process (round robin over the visible devices)."""
    with counter.get_lock():
        idx = counter.value
        counter.value += 1
    from ..analysis.joint_xp import set_device
    set_device(idx)


def make_pool(cfg: RunConfig):
    gpu = os.environ.get("EVD_JOINT_BACKEND", "c") == "cupy"
    if cfg.jobs <= 1:
        if gpu:
            from ..analysis.joint_xp import set_device
            set_device(0)
        return None
    if gpu:
        ctx = mp.get_context("spawn")
        counter = ctx.Value("i", 0)
        return ctx.Pool(cfg.jobs, initializer=_gpu_worker_init, initargs=(counter,))
    import sys
    return mp.get_context("fork" if sys.platform.startswith("linux") else "spawn").Pool(cfg.jobs)


def evaluate_point_chunked(cfg: RunConfig, point: Point, algos: Sequence[str], n_sets: int,
                           pool=None, chunk: int = 50, label: str = "") -> List[Dict]:
    """Like evaluate_point, but caches every `chunk` task sets separately, so an
    interrupted run resumes where it stopped, and logs progress with an ETA."""
    tag = zlib.crc32(("|".join(algos) + f"|{cfg.K}|{cfg.max_points}").encode())
    rows: List[Dict] = []
    t0 = time.time()
    done_new = 0
    for start in range(0, n_sets, chunk):
        end = min(n_sets, start + chunk)
        cache = cfg.path("cache", f"p{point.key()}_s{cfg.seed}_c{start}-{end}_a{tag}.csv")
        if os.path.exists(cache):
            part = csvio.read_rows(cache)
            for r in part:
                for a in algos:
                    r[a] = int(r[a])
        else:
            tasks = [(point, i, cfg.seed, tuple(algos), cfg.K, cfg.max_points) for i in range(start, end)]
            part = list(pool.imap_unordered(_eval_one, tasks, chunksize=1)) if pool is not None \
                else [_eval_one(t) for t in tasks]
            part.sort(key=lambda r: int(r["set"]))
            csvio.write_rows(cache, part)
            done_new += end - start
            el = time.time() - t0
            eta = el / done_new * (n_sets - end) if done_new else 0
            log(cfg, f"    {label} sets {end}/{n_sets}  elapsed {el / 60:.1f} min  ETA for this point {eta / 60:.1f} min")
        rows.extend(part)
    return rows
