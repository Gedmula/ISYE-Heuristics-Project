"""Exact Pareto front of one instance by the epsilon-constraint method on the MILP (milp/model.py).

The front is traced from the C_max end to the T_max end.  With eps = +inf at the start:

    stage 1   C* = min C_max          s.t.  T_max <= eps
    stage 2   T* = min T_max          s.t.  C_max <= C*,  T_max <= eps
              (C*, T*) is a Pareto point (stage 2 removes weakly dominated solutions)
    eps = T* - step, repeat until stage 1 is infeasible or T* reaches the lower bound of T_max.

Every point is re-evaluated with the TJIT decoder (common/evaluator.sweep), which is the objective
the metaheuristics optimise; the model's own values are kept for checking.  If every solve ends
optimal (gap within tolerance) and the loop ends by infeasibility or the bound, the front is
proven: every Pareto point of the batch-plan problem is found.  When the time limit stops a solve,
the points found so far are kept and the front is reported as unproven.

Warm starts: before each solve, the best known plan that satisfies the solve's bounds (from the
``starts`` given, e.g. the TJIT-MA archive, and from the points already found) is passed to HiGHS."""
import math
import time

from common.evaluator import plan_feasible, sweep
from common.pareto import nondominated
from milp.model import Model

TOL = 1e-6


def as_plan(plan):
    """JSON plan ([[[j, m], ...], ...]) -> tuple of batches of (job, machine) tuples."""
    return tuple(tuple((int(j), int(m)) for j, m in b) for b in plan)


def pareto_front(inst, time_limit, point_limit=None, step=1e-3, rel_gap=1e-6, abs_gap=1e-6, threads=1,
                 starts=(), log=print):
    """inst must be prepared (common.evaluator.prepare).  Returns a dict with the points (increasing
    C_max, decreasing T_max), the non-dominated front, a record of every solve and the status."""
    t_start = time.perf_counter()
    model = Model(inst)
    pool = []                                             # (C, T, plan) of feasible known plans

    def remember(plan):
        if not plan_feasible(inst, plan):
            return None
        S = sweep(inst, plan)
        pool.append((S.cmax, S.tmax, plan, S.wait))
        return S

    for p in starts:
        remember(as_plan(p))

    def best_start(c_ub, t_ub, key):
        ok = [e for e in pool if e[0] <= c_ub + TOL and e[1] <= t_ub + TOL]
        return min(ok, key=key)[2] if ok else None

    def run(c_ub, t_ub, wc, wt, start):
        left = time_limit - (time.perf_counter() - t_start)
        lim = left if point_limit is None else min(left, point_limit)
        if lim <= 0.5:
            return None
        model.set_bounds(cmax_ub=c_ub, tmax_ub=t_ub)
        model.set_objective(wc, wt)
        if start is not None:
            model.set_start(start)
        r = model.solve(lim, rel_gap=rel_gap, abs_gap=abs_gap, threads=threads)
        r["optimal"] = r["status"] == "Optimal"
        solves.append({k: r[k] for k in ("status", "seconds", "nodes", "bound", "has_solution")}
                      | dict(stage="min C_max" if wc else "min T_max", C_ub=None if math.isinf(c_ub) else c_ub,
                             T_ub=None if math.isinf(t_ub) else t_ub, objective=r.get("objective"),
                             gap=r.get("gap"), warm_start=start is not None))
        return r

    points, solves = [], []
    eps, ended, proven = math.inf, "time limit", True
    while True:
        # stage 1: smallest C_max with T_max <= eps
        r1 = run(math.inf, eps, 1, 0, best_start(math.inf, eps, key=lambda e: (e[0], e[1])))
        if r1 is None:
            break
        if not r1["has_solution"]:
            if r1["status"] == "Infeasible":
                ended = "complete"
            else:
                proven = False
            break
        S1 = remember(r1["plan"])
        c_star = r1["objective"] if S1 is None else min(S1.cmax, r1["objective"] + TOL)
        # stage 2: smallest T_max with C_max <= C*
        r2 = run(c_star, eps, 0, 1, best_start(c_star, eps, key=lambda e: (e[1], e[0])))
        r = r2 if r2 is not None and r2["has_solution"] else r1
        S = remember(r["plan"])
        if S is None:                                     # cannot happen for a correct model
            raise RuntimeError(f"{inst['name']}: MILP plan is not feasible under the TJIT decoder")
        ok = r1["optimal"] and r2 is not None and r2["optimal"]
        proven &= ok
        points.append(dict(C=round(S.cmax, 6), T=round(S.tmax, 6), wait=S.wait,
                           model_C=r1["objective"], model_T=r2["objective"] if r is r2 else None,
                           optimal=ok, C_bound=r1["bound"], T_bound=r2["bound"] if r2 else None,
                           plan=[[list(x) for x in b] for b in r["plan"]]))
        log(f"    {inst['name']}: point {len(points)}  C_max {S.cmax:g}  T_max {S.tmax:g}"
            f"{'' if ok else '  (not proven optimal)'}  [{time.perf_counter() - t_start:.1f}s]")
        if r2 is None:                                    # time ran out during stage 2
            break
        if S.tmax <= model.tmax_lb + TOL:
            ended = "complete"
            break
        eps = S.tmax - step
    model.set_bounds()
    front = nondominated([(p["C"], p["T"]) for p in points])
    return dict(points=points, front=front, solves=solves, ended=ended,
                proven=bool(ended == "complete" and proven and points),
                seconds=round(time.perf_counter() - t_start, 3), binaries=len(model.z), batches=model.K)
