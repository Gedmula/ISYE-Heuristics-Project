"""Correctness tests for the search engine.   Run:  python tests.py"""
import glob
import math
import os
import random
import time

from common.evaluator import EPS, critical, evaluate_incremental, plan_feasible, prepare, sweep
from common.instances import generate, load
from common.moves import gen_candidates
from common.pareto import Archive, hypervolume, nondominated
from common.stbc import deterministic_set, perturb, random_plan, randomized
from common.tjit import decode

from common.paths import CALIBRATION
CAL = sorted(glob.glob(os.path.join(CALIBRATION, "*.json")))


def bellman_ford(inst, plan):
    """Least solution of the difference-constraint system (independent reference)."""
    nodes, edges, last = ["src"], [], {}
    for k, b in enumerate(plan):
        bn = ("B", k)
        nodes.append(bn)
        edges.append(("src", bn, 0.0))
        if k:
            edges.append((("B", k - 1), bn, max(inst["p2"][j] for j, _ in plan[k - 1])))
        cells = {}
        for j, mm in b:
            cells.setdefault(mm, []).append(j)
        for mm, js in cells.items():
            for j in sorted(js, key=lambda j: -(inst["W"][j] + inst["p1"][j][mm])):
                jn, p = ("S", j), inst["p1"][j][mm]
                nodes.append(jn)
                edges.append(("src", jn, 0.0))
                if mm in last:
                    edges.append((("S", last[mm][0]), jn, last[mm][1]))
                edges.append((jn, bn, p))
                edges.append((bn, jn, -(inst["W"][j] + p)))
                last[mm] = (j, p)
    dist = {v: (0.0 if v == "src" else -math.inf) for v in nodes}
    for _ in range(len(nodes)):
        ch = False
        for u, v, w in edges:
            if dist[u] + w > dist[v] + 1e-9:
                dist[v], ch = dist[u] + w, True
        if not ch:
            break
    K = len(plan)
    cmax = dist[("B", K - 1)] + max(inst["p2"][j] for j, _ in plan[-1])
    tmax = max(dist[("B", k)] + max(inst["p2"][j] for j, _ in b) - inst["d"][j]
               for k, b in enumerate(plan) for j, _ in b)
    return cmax, max(0.0, tmax)


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        raise SystemExit(1)


def main():
    rng = random.Random(3)
    insts = [prepare(load(p)) for p in CAL]
    small = [prepare(generate(f"t{i}", rng.randint(6, 25), rng.randint(2, 3),
                              rng.choice(["loose", "moderate", "tight"]), rng.choice(["Q4", "Q8"]),
                              0.5, 0.6, seed=900 + i)) for i in range(20)]
    print("1. decoder")
    bad = 0
    for inst in small:
        for _ in range(15):
            plan = randomized(inst, rng)
            S = sweep(inst, plan)
            c, t = bellman_ford(inst, plan)
            d = decode([list(b) for b in plan], inst)
            bad += not (abs(S.cmax - c) < 1e-6 and abs(S.tmax - t) < 1e-6
                        and abs(d["cmax"] - c) < 1e-6 and S.feasible)
    check("sweep == Bellman-Ford == tjit.decode (300 plans)", bad == 0, f"mismatches={bad}")

    print("2. constructions")
    ok = all(plan_feasible(i, p) for i in insts + small for p in deterministic_set(i))
    check("deterministic STBC plans feasible", ok)
    ok = all(plan_feasible(i, randomized(i, rng)) and plan_feasible(i, random_plan(i, rng))
             for i in insts + small for _ in range(5))
    check("randomised / random plans feasible", ok)
    ok = all(plan_feasible(i, perturb(i, randomized(i, rng), rng)) for i in insts for _ in range(5))
    check("perturbed plans feasible", ok)

    print("3. neighbourhood + incremental evaluation")
    n_c = n_bad_f = n_bad_inc = 0
    kinds = {}
    for inst in insts + small:
        for _ in range(6):
            S = sweep(inst, randomized(inst, rng))
            for _ in range(5):
                cands = gen_candidates(inst, S, 16, rng.random(), rng)
                for c in cands:
                    n_c += 1
                    kinds[c.kind] = kinds.get(c.kind, 0) + 1
                    if not plan_feasible(inst, c.plan):
                        n_bad_f += 1
                        continue
                    f, w, okf = evaluate_incremental(inst, S, c.plan)
                    full = sweep(inst, c.plan)
                    if f != full.f or abs(w - full.wait) > 1e-6 or not okf:
                        n_bad_inc += 1
                if cands:
                    S = sweep(inst, rng.choice(cands).plan)
    check(f"all {n_c} candidates feasible", n_bad_f == 0, f"infeasible={n_bad_f}")
    check("incremental == full sweep", n_bad_inc == 0, f"mismatches={n_bad_inc}")
    print("     move kinds generated:", dict(sorted(kinds.items())))

    print("4. critical path decomposition (18b)")
    bad = 0
    for inst in insts + small:
        for _ in range(5):
            S = sweep(inst, randomized(inst, rng))
            PiP, PiW, Pis = critical(S, S.K - 1)
            val = sum(S.P[k] for k in PiP) + sum(S.cells[k][mm][0] - S.Rb[k][mm] for k, mm in PiW) \
                - sum(S.cells[k][mm][1] for k, mm in Pis)
            bad += abs(val - S.cmax) > 1e-6
    check("C_max = sum P + sum w - sum sigma on the path", bad == 0, f"mismatches={bad}")

    print("5. BPX feasibility")
    from tjitma.algorithm import bpx
    bad = 0
    for inst in insts + small:
        for _ in range(10):
            p1, p2 = sweep(inst, randomized(inst, rng)), sweep(inst, randomized(inst, rng))
            child, merged = bpx(inst, p1, p2, rng)
            bad += not plan_feasible(inst, child)
            bad += merged is not None and not plan_feasible(inst, merged)
    check("BPX children (and merged variants) feasible", bad == 0, f"bad={bad}")

    print("6. archive and hypervolume")
    A = Archive()
    pts = [(rng.randint(10, 30), rng.randint(0, 20)) for _ in range(300)]
    for p in pts:
        A.offer(p, 0.0, None)
    check("archive == non-dominated set", sorted(A.front()) == nondominated(pts))
    hv = hypervolume([(1, 3), (2, 1)], (1, 1), (2, 3), ref=1.1)
    expected = (1.1 - 0) * (1.1 - 1) + (1.1 - 1) * (1.1 - 0) - (1.1 - 1) * (1.1 - 1)
    check("2-D hypervolume formula", abs(hv - expected) < 1e-9, f"{hv:.4f} vs {expected:.4f}")

    print("7. algorithm smoke runs (all switch settings, small budget)")
    import tjitma.algorithm as tjitma
    inst = insts[2]
    for sw in (dict(ls_mode="tabu"), dict(ls_mode="descent"), dict(ls_mode="none"),
               dict(intensify_mode="off")):
        t0 = time.perf_counter()
        ctx = tjitma.run(inst, 3000, 1, N=20, **sw)
        check(f"TJIT-MA {sw}", ctx.evals == 3000 and len(ctx.archive) > 0,
              f"front={len(ctx.archive)} gens={ctx.stats.get('generations', 0)} "
              f"{time.perf_counter() - t0:.1f}s")
    print("all tests passed")


if __name__ == "__main__":
    main()
