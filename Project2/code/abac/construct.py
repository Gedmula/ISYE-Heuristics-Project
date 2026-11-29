"""STBC construction heuristic (Algorithm_Design.md, Section 4.3) and random feasible plans.

STBC builds a plan batch by batch while simulating the TJIT timeline (machine-free times R, chamber-free
time A), so every decision sees real times.  A final merge pass is left to the colony's
merge move, which is evaluated and budgeted like any other move.
"""
from .decoder import cell_slack
from .plan import make_batch

VIEWS = ("EDD", "LPT", "TIGHT", "BLEND")


def view_order(inst, view, omega=0.5):
    n, d, p2, W = inst["n"], inst["d"], inst["p2"], inst["W"]
    if view == "EDD":
        return sorted(range(n), key=lambda j: (d[j], j))
    if view == "LPT":
        return sorted(range(n), key=lambda j: (-p2[j], j))
    if view == "TIGHT":
        return sorted(range(n), key=lambda j: (W[j], j))
    r_lpt = {j: r for r, j in enumerate(view_order(inst, "LPT"))}
    r_edd = {j: r for r, j in enumerate(view_order(inst, "EDD"))}
    return sorted(range(n), key=lambda j: (omega * r_lpt[j] + (1 - omega) * r_edd[j], j))


class _Batch:
    """An open batch during construction, with its cells and ready time on the current timeline."""

    def __init__(self, inst, R, A):
        self.inst, self.R, self.A = inst, R, A
        self.jobs, self.cells, self.size = [], {}, 0
        self.work = {}                 # machine -> sum of the cell's Stage 1 times (built with sum(), as before)

    def eval_with(self, j, m):
        """(feasible, ready time r, P, D) of the batch with j added on m.  Only the cell on m changes, so only
        its work is recomputed; the others come from self.work (same sum() over the same list, so identical)."""
        inst = self.inst
        p1 = inst["p1"]
        cell = self.cells.get(m, []) + [j]
        if cell_slack(inst, cell, m)[0] < -1e-9:
            return False, None, None, None
        R, work = self.R, self.work
        wm = sum(p1[x][m] for x in cell)
        r = max([self.A] + [R[mm] + (wm if mm == m else work[mm]) for mm in self.cells]
                + ([] if m in self.cells else [R[m] + wm]))
        p2, d = inst["p2"], inst["d"]
        P = max(p2[j], max((p2[x] for x in self.jobs), default=p2[j]))
        D = min(d[j], min((d[x] for x in self.jobs), default=d[j]))
        return True, r, P, D

    def ready(self):
        if not self.jobs:
            return self.A
        return max([self.A] + [self.R[mm] + self.work[mm] for mm in self.cells])

    def add(self, j, m):
        self.jobs.append(j)
        self.cells.setdefault(m, []).append(j)
        self.size += self.inst["s"][j]
        self.work[m] = sum(self.inst["p1"][x][m] for x in self.cells[m])


def _best_machine(inst, batch, j, rng=None, topr=1):
    opts = []
    for m in range(inst["m"]):
        ok, r, _, _ = batch.eval_with(j, m)
        if ok:
            # lexicographic: do not delay the batch, then free the machine early
            free = batch.R[m] + batch.work.get(m, 0) + inst["p1"][j][m]
            opts.append((r, free, m))
    if not opts:
        return None
    opts.sort()
    return (rng.choice(opts[:topr]) if rng and topr > 1 else opts[0])[2]


def _close(inst, batch, R):
    """One TJIT step: returns new R list and A."""
    t = batch.ready()
    newR = list(R)
    for m, js in batch.cells.items():
        sigma, work, _ = cell_slack(inst, js, m)
        E = R[m] + work
        newR[m] = max(E, t - sigma)
    return newR, t + max(inst["p2"][x] for x in batch.jobs)


def stbc(inst, view="EDD", gamma=1.0, omega=0.5, rng=None, topr=1):
    """One STBC plan.  rng + topr > 1 gives the randomised variant (top-r seed / job / machine)."""
    n, Q, p1, p2 = inst["n"], inst["Q"], inst["p1"], inst["p2"]
    t_view = view in ("EDD", "BLEND")
    U = view_order(inst, view, omega)
    mean_p1 = sum(sum(r) / len(r) for r in p1) / n
    R, A = [0.0] * inst["m"], 0.0
    plan = []
    while U:
        e = {j: min(R[m] + p1[j][m] for m in range(inst["m"])) for j in U}
        ready = [j for j in U if e[j] <= A + mean_p1]
        pool = ready[:topr] if ready else sorted(U, key=lambda j: e[j])[:topr]
        seed = rng.choice(pool) if rng and topr > 1 else pool[0]
        batch = _Batch(inst, R, A)
        batch.add(seed, _best_machine(inst, batch, seed, rng, 2 if topr > 1 else 1))
        U.remove(seed)
        while True:
            r0 = batch.ready()
            P0 = max(p2[x] for x in batch.jobs)
            D0 = min(inst["d"][x] for x in batch.jobs)
            L0 = max(0.0, r0 + P0 - D0)
            scored = []
            for j in U[:2 * Q]:
                if batch.size + inst["s"][j] > Q:
                    continue
                m = _best_machine(inst, batch, j)
                if m is None:
                    continue
                _, r1, P1, D1 = batch.eval_with(j, m)
                c = (r1 - r0) + max(0.0, p2[j] - P0)
                if t_view:
                    c += max(0.0, r1 + P1 - D1) - L0
                if c <= gamma * p2[j]:
                    scored.append((c, j, m))
            if not scored:
                break
            scored.sort()
            c, j, m = rng.choice(scored[:topr]) if rng and topr > 1 else scored[0]
            batch.add(j, m)
            U.remove(j)
        plan.append(make_batch([(j, m) for m, js in batch.cells.items() for j in js]))
        R, A = _close(inst, batch, R)
    return tuple(plan)


def deterministic_set(inst):
    """{EDD, LPT, TIGHT, BLEND(0.25/0.5/0.75)} x gamma in {0.5, 1.0}, duplicates removed."""
    out, seen = [], set()
    for view, omega in [("EDD", .5), ("LPT", .5), ("TIGHT", .5), ("BLEND", .25), ("BLEND", .5), ("BLEND", .75)]:
        for gamma in (0.5, 1.0):
            p = stbc(inst, view, gamma, omega)
            if p not in seen:
                seen.add(p)
                label = view if view != "BLEND" else f"BLEND({omega})"
                out.append((p, f"STBC {label}, gamma {gamma}"))
    return out


def randomized(inst, rng):
    gamma = rng.uniform(0.4, 1.0)
    omega = rng.uniform(0.2, 0.8)
    view = rng.choice(VIEWS)
    return stbc(inst, view, gamma, omega, rng=rng, topr=3), f"randomized STBC ({view}, gamma {gamma:.2f})"


def random_plan(inst, rng):
    """Random job order, next-fit batching (new batch when full or with probability 0.3), random feasible machine."""
    order = list(range(inst["n"]))
    rng.shuffle(order)
    plan, cur, size = [], {}, 0
    for j in order:
        if cur and (size + inst["s"][j] > inst["Q"] or rng.random() < 0.3):
            plan.append(make_batch([(x, m) for m, js in cur.items() for x in js]))
            cur, size = {}, 0
        ms = list(range(inst["m"]))
        rng.shuffle(ms)
        placed = False
        for m in ms:
            if cell_slack(inst, cur.get(m, []) + [j], m)[0] >= -1e-9:
                cur.setdefault(m, []).append(j)
                placed = True
                break
        if not placed:
            plan.append(make_batch([(x, m) for m, js in cur.items() for x in js]))
            cur = {ms[0]: [j]}
            size = 0
        size += inst["s"][j]
    if cur:
        plan.append(make_batch([(x, m) for m, js in cur.items() for x in js]))
    return tuple(plan), "random feasible plan"
