"""Thermal Just-in-Time (TJIT) sweep decoder for batch plans (Algorithm_Design.md, Eqs. 5-12).

A plan is a list of batches; a batch is a list of (job, machine) pairs.
"""
import math


def cell_order(jobs, mach, inst):
    """Thermal-release (ERD) order: decreasing W_j + p_jm (Eq. 15)."""
    return sorted(jobs, key=lambda j: -(inst["W"][j] + inst["p1"][j][mach]))


def cell_slack(jobs, mach, inst):
    """Cell slack sigma_km (Eq. 6) and the ERD order of the cell."""
    order = cell_order(jobs, mach, inst)
    after, slack = 0.0, math.inf
    for j in reversed(order):
        slack = min(slack, inst["W"][j] - after)
        after += inst["p1"][j][mach]
    return slack, order


def decode(plan, inst, jit=True):
    """Return C_max, T_max, feasibility and per-job times for a batch plan.

    jit=True  : exact earliest feasible timing (Eqs. 7-11).
    jit=False : Stage 1 as soon as possible (ASAP), waits checked afterwards.
    """
    R = [0.0] * inst["m"]
    A = 0.0
    C, C1, wait = {}, {}, {}
    feasible, violation = True, 0.0
    for batch in plan:
        cells = {}
        for j, mach in batch:
            cells.setdefault(mach, []).append(j)
        E, info = {}, {}
        for mach, jobs in cells.items():
            sl, order = cell_slack(jobs, mach, inst)
            E[mach] = R[mach] + sum(inst["p1"][j][mach] for j in jobs)
            info[mach] = (sl, order)
        t = max([A] + list(E.values()))
        P = max(inst["p2"][j] for j, _ in batch)
        for mach, (sl, order) in info.items():
            end = max(E[mach], t - sl) if jit else E[mach]
            if jit and sl < 0:
                feasible, violation = False, violation - sl
            c = end
            for j in reversed(order):
                C1[j], wait[j] = c, t - c
                c -= inst["p1"][j][mach]
            if not jit:
                for j in order:
                    if wait[j] > inst["W"][j] + 1e-9:
                        feasible, violation = False, violation + wait[j] - inst["W"][j]
            R[mach] = end
        for j, _ in batch:
            C[j] = t + P
        A = t + P
    tmax = max(max(0.0, C[j] - inst["d"][j]) for j in C)
    return dict(cmax=A, tmax=tmax, feasible=feasible, violation=violation, C=C, C1=C1, wait=wait)
