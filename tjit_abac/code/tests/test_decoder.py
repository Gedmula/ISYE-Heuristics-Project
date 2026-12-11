"""TJIT decoder: worked example, incremental = full sweep, waits within W, critical-path lengths."""
import random

from abac.construct import random_plan, deterministic_set
from abac.decoder import decode, critical_path, critical_tardy, job_times
from abac.instance import worked_example, generate_instance
from abac.moves import apply, generate
from abac.pruning import PlanView


def test_worked_example():
    inst, plan = worked_example()
    s = decode(inst, plan)
    assert (s.Cmax, s.Tmax) == (15, 1) and s.feasible
    jt = {r["job"]: r for r in job_times(inst, s)}
    assert jt[3]["s1"] == 5 and jt[3]["c1"] == 7 and jt[3]["wait"] == 2      # J4 runs 5-7 and waits 2 <= W = 2


def test_incremental_and_paths():
    rng = random.Random(3)
    for scen in ("Loose", "Moderate", "Tight"):
        inst = generate_instance(25, 3, scen, 1, seed=7)
        plan = deterministic_set(inst)[0][0]
        s = decode(inst, plan)
        for _ in range(300):
            c = generate(PlanView(inst, s), rng.choice("CTR"), rng)
            if not c:
                continue
            new = apply(plan, c)
            full, inc = decode(inst, new), decode(inst, new, base=s, kmin=c["kmin"])
            assert abs(full.Cmax - inc.Cmax) < 1e-9 and abs(full.Tmax - inc.Tmax) < 1e-9
            assert full.feasible, c                     # every generated move keeps the plan feasible
            for r in job_times(inst, full):
                assert r["wait"] <= r["W"] + 1e-9
            assert abs(critical_path(full)["length"] - full.Cmax) < 1e-6
            ks, _ = critical_tardy(inst, full)
            if ks is not None:
                assert abs(critical_path(full, ks)["length"] - full.A[ks]) < 1e-6
            plan, s = new, full


def test_random_plans_feasible():
    rng = random.Random(1)
    inst = generate_instance(30, 3, "Tight", 2, seed=2)
    for _ in range(50):
        plan, _ = random_plan(inst, rng)
        assert decode(inst, plan).feasible
