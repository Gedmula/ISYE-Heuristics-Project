"""TJIT-ABAC as a whole: the frozen settings reproduce the stored reference runs, every run is feasible, deterministic
and exact to its budget, the memory stays MAX-MIN bounded, the ant rebuild is exact, and the parameters are checked."""
import glob
import hashlib
import json
import os
import random
import re

from abac import ABACParams, TUNED, load_instance, run_abac
from abac.ant import construct, pick_window
from abac.colony import _init_sources, Context
from abac.decoder import decode
from abac.instance import generate_instance
from abac.memory import HiveMemory
from abac.paths import CODE, INSTANCES
from abac.pheromone import Pheromone
from abac.plan import validate
from abac.pruning import PlanView
from abac import repack as RP
from abac.verify import verify_plan

HERE = os.path.dirname(os.path.abspath(__file__))


def test_reproduces_reference_runs():
    """The frozen settings give exactly the stored reference runs (fronts, plans, evaluations and cycles).  The
    reference runs were made with a fixed abandonment limit, so they use limit_factor = 0 (the size-dependent limit
    is tested in test_limit_rule)."""
    ref = json.load(open(os.path.join(HERE, "reference_runs.json")))
    for case in ref["runs"]:
        inst = load_instance(os.path.join(INSTANCES, case["instance"]))
        r = run_abac(inst, ABACParams(budget=case["budget"], seed=case["seed"], limit_factor=0.0))
        assert r["front"] == case["front"], case["instance"]
        assert (r["evals"], r["cycles"]) == (case["evals"], case["cycles"]), case["instance"]
        assert hashlib.sha256(json.dumps(r["plans"]).encode()).hexdigest() == case["plans_sha256"], case["instance"]


def test_tuned_values():
    """The defaults are the values frozen by the designed experiment."""
    want = dict(SN=15, onlooker_ratio=0.5, Lc=4, employed_best_of=3, limit_trials=40, limit_factor=2.0, eps_r=0.25, p_rand=0.1,
                c_extra=0.15, p_repack=0.2, rp_hi=0.6, mem_rho=0.3, hives=3, onlooker_best_of=2, p_queen_start=0.3,
                p_queen_end=0.7, mating_every=5, drones=2, worker_steps=5, filter_p=1.0, rp_lo=0.15, rp_beta=4.0,
                rp_k=2, mem_move_weight=0.2, budget=200_000)
    assert {k: TUNED[k] for k in want} == want


def test_limit_rule():
    """The abandonment limit is max(limit_trials, ceil(limit_factor * n)): 40 up to 20 jobs, 2n above; fixed at 0."""
    p = ABACParams()
    assert [p.limit(n) for n in (10, 20, 21, 50, 100, 200)] == [40, 40, 42, 100, 200, 400]
    assert p.limit() == 40
    assert [ABACParams(limit_factor=0.0).limit(n) for n in (10, 200)] == [40, 40]
    assert ABACParams(limit_trials=10, limit_factor=1.5).limit(7) == 11
    for n in (12, 60):
        inst = generate_instance(n, 2, "Moderate", 1, seed=n)
        r = run_abac(inst, ABACParams(budget=600, seed=1))
        assert r["limit"] == p.limit(n)
    for bad in (dict(limit_factor=-1.0), dict(limit_trials=0)):
        try:
            ABACParams(**bad).check()
        except ValueError:
            continue
        raise AssertionError(bad)


def test_feasible_deterministic_exact_budget():
    for n, m, sc in ((12, 2, "Tight"), (40, 3, "Moderate"), (90, 3, "Loose")):
        inst = generate_instance(n, m, sc, 1, seed=n)
        a = run_abac(inst, ABACParams(budget=2500, seed=5))
        b = run_abac(inst, ABACParams(budget=2500, seed=5))
        assert a["front"] == b["front"] and a["plans"] == b["plans"] and a["cycles"] == b["cycles"]
        assert a["evals"] == 2500 and a["verified"] == len(a["front"]) > 0
        for obj, plan in zip(a["front"], a["plans"]):
            pl = tuple(tuple(tuple(x) for x in b_) for b_ in plan)
            assert verify_plan(inst, pl, tuple(obj)) == []
        st = a["stats"]
        assert st["repack"]["tried"] > 0 and st["memory"]["archive_deposits"] > 0 and st["memory"]["move_deposits"] > 0


def test_short_budget_and_time_limit():
    inst = generate_instance(20, 2, "Moderate", 1, seed=3)
    for budget in (1, 7, 40):
        assert run_abac(inst, ABACParams(budget=budget))["evals"] == budget
    r = run_abac(inst, ABACParams(budget=10_000_000, time_limit=0.05))
    assert r["evals"] < 10_000_000 and r["seconds"] < 5


def test_memory_bounds_and_learning():
    inst = generate_instance(30, 3, "Tight", 2, seed=9)
    p = ABACParams(budget=3000, seed=1)
    mem = HiveMemory(inst, 3, p)
    ctx = Context(inst, p)
    sources = _init_sources(ctx, random.Random(1))
    for s in sources[:4]:
        mem.moved(0, (), s.sched)                    # every batch of the plan is new: it deposits
    mem.end_of_cycle(ctx.archive)
    for ph in mem.ph:
        for X in ph.batch + ph.seq:
            assert X.min() >= ph.tau_min - 1e-12 and X.max() <= ph.tau_max + 1e-12
    assert mem.stats["move_deposits"] == 4 and mem.stats["archive_deposits"] == len(ctx.archive)
    B = mem.blended(0, 1.0)
    pairs = [(i, j) for b in sources[0].plan for i, _ in b for j, _ in b if i < j]
    if pairs:
        assert max(B[i, j] for i, j in pairs) > B.mean()


def test_partial_rebuilds_exact():
    """The ant rebuild keeps the prefix and the tail, rebuilds exactly the window's jobs, and its objectives and
    start times equal a full decode."""
    rng = random.Random(4)
    ap = RP.ant_params(ABACParams())
    for n, m, sc in ((25, 2, "Tight"), (60, 3, "Moderate"), (120, 2, "Loose")):
        inst = generate_instance(n, m, sc, 1, seed=n + m)
        ph = Pheromone(n, 10, 0.5, rho=0.3)
        donors = [construct(inst, ph, rng.random(), rng, ap, inst["LB_C"] * 1.3).plan for _ in range(4)]
        for t in range(30):
            D = rng.choice(donors)
            k0, k1 = pick_window(D, n, rng, ("window", "suffix")[t % 2], 0.15, 0.6)
            r = construct(inst, ph, 1.0, rng, ap, inst["LB_C"] * 1.3, (D, k0, k1))
            jobs = lambda bs: sorted(j for b in bs for j, _ in b)
            tail = len(D) - k1
            assert r.plan[:k0] == D[:k0] and r.rebuilt == len(jobs(D[k0:k1]))
            assert (r.plan[len(r.plan) - tail:] if tail else ()) == D[k1:]
            assert jobs(r.plan[k0:len(r.plan) - tail]) == jobs(D[k0:k1])
            validate(inst, r.plan)
            ref = decode(inst, r.plan)
            assert (ref.Cmax, ref.Tmax) == r.obj() and ref.feasible and r.feasible
            assert list(ref.t) == r.starts and verify_plan(inst, r.plan, r.obj()) == []


def test_repack_window_holds_a_critical_batch():
    rng = random.Random(2)
    inst = generate_instance(50, 3, "Moderate", 1, seed=11)
    p = ABACParams(budget=500, seed=2)
    ctx = Context(inst, p)
    for s in _init_sources(ctx, rng):
        view = PlanView(inst, decode(inst, s.plan))
        k0, k1 = RP.window(inst, view, rng, p.rp_lo, p.rp_hi)
        path = view.pc["Pbatch"]
        assert 0 <= k0 < k1 <= len(view.plan) and (not path or any(k0 <= k < k1 for k in path))


def test_parameters_checked():
    for bad in (dict(SN=1), dict(rp_lo=0.7, rp_hi=0.6), dict(mem_rho=0), dict(budget=0)):
        try:
            ABACParams(**bad).check()
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
    try:
        ABACParams.from_dict(dict(memory="both"))
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown parameter was accepted")


def test_standalone_no_argparse():
    """The code needs no other project: it does not import argparse, reads no sys.argv and has no absolute path."""
    bad = re.compile(r"^\s*(from|import)\s+argparse\b", re.M)
    drive = re.compile(r"\b[A-Za-z]:[\\/]")
    for p in glob.glob(os.path.join(CODE, "**", "*.py"), recursive=True):
        if p.endswith("test_abac.py"):
            continue
        src = open(p, encoding="utf-8").read()
        assert not bad.search(src), p
        assert "sys.argv" not in src, p
        assert not drive.search(src), p
