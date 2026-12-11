"""Brute-force check that rules 3-6 never discard a move that could be accepted.

For random feasible plans, every capacity- and slack-feasible swap / relocation is decoded.  A move
pruned by rules 3-6 must give a point weakly dominated by the source (Cmax and Tmax both >=), and
every move that passes rules 1-2 must decode as feasible.
"""
import random

from abac.construct import random_plan, randomized
from abac.decoder import decode
from abac.instance import generate_instance
from abac.moves import apply
from abac.pruning import PlanView, check_swap, check_relocate

EPS = 1e-9


def _check_plan(inst, plan):
    s = decode(inst, plan)
    v = PlanView(inst, s)
    n, K = inst["n"], len(plan)
    pruned = kept = 0
    for i in range(n):
        for j in range(i + 1, n):
            base = check_swap(v, i, j, pruning=False)
            if base is None:
                continue
            new = decode(inst, apply(plan, base))
            assert new.feasible
            if check_swap(v, i, j, pruning=True) is None:
                pruned += 1
                assert new.Cmax >= s.Cmax - EPS and new.Tmax >= s.Tmax - EPS, (i, j)
            else:
                kept += 1
        for b in range(K):
            base = check_relocate(v, i, b, pruning=False)
            if base is None:
                continue
            new = decode(inst, apply(plan, base))
            assert new.feasible
            if check_relocate(v, i, b, pruning=True) is None:
                pruned += 1
                assert new.Cmax >= s.Cmax - EPS and new.Tmax >= s.Tmax - EPS, (i, b)
            else:
                kept += 1
    return pruned, kept


def test_pruning_is_lossless():
    rng = random.Random(11)
    tot_p = tot_k = 0
    for trial in range(150):
        scen = ("Loose", "Moderate", "Tight")[trial % 3]
        inst = generate_instance(rng.choice((8, 12, 16, 20, 30)), rng.choice((2, 3)), scen, trial, seed=trial)
        plan = (random_plan(inst, rng) if trial % 2 else randomized(inst, rng))[0]
        p, k = _check_plan(inst, plan)
        tot_p += p
        tot_k += k
    assert tot_p > 0 and tot_k > 0
    print(f"pruned {tot_p} moves, kept {tot_k}; no pruned move could have improved Cmax or Tmax")
