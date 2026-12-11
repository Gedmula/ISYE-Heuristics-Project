"""Synchronised Thermal Batch Construction (Algorithm_Design.md §4).

Deterministic views (Eq. 25), synchronised seeding (23a), cost-based fill (23)-(24), machine rule
(22), and HW2/HW3-style randomness: top-r random choices (25b), random parameters, perturbation."""
from common.evaluator import EPS, cell_slack, prepare, sweep
from common.moves import machine_options, random_move
from common.pareto import weakly

VIEWS = ("EDD", "LPT", "TIGHT", "BLEND")
T_VIEWS = ("EDD", "BLEND")


def priority(inst, view, omega=0.5):
    n = inst["n"]
    if view == "EDD":
        return sorted(range(n), key=lambda j: (inst["d"][j], j))
    if view == "LPT":
        return sorted(range(n), key=lambda j: (-inst["p2"][j], j))
    if view == "TIGHT":
        return sorted(range(n), key=lambda j: (inst["W"][j], j))
    r_edd = {j: r for r, j in enumerate(sorted(range(n), key=lambda j: inst["d"][j]))}
    r_lpt = {j: r for r, j in enumerate(sorted(range(n), key=lambda j: -inst["p2"][j]))}
    return sorted(range(n), key=lambda j: (omega * r_lpt[j] + (1 - omega) * r_edd[j], j))


def stbc(inst, view="EDD", gamma=1.0, omega=0.5, r_job=1, r_mach=1, rng=None, merge_pass=True):
    prepare(inst)
    n, m, Q = inst["n"], inst["m"], inst["Q"]
    p1, p2, s, d = inst["p1"], inst["p2"], inst["s"], inst["d"]
    t_view = view in T_VIEWS
    U = priority(inst, view, omega)
    R, A, plan = [0.0] * m, 0.0, []
    delta = inst["pbar1"]

    def pick(lst, r):
        return rng.choice(lst[:r]) if (rng is not None and r > 1) else lst[0]

    while U:
        # (23a) synchronised seed
        e = {j: min(R[mm] + p1[j][mm] for mm in range(m)) for j in U}
        ready = [j for j in U if e[j] <= A + delta]
        cand = ready if ready else sorted(U, key=lambda j: e[j])
        seed = pick(cand, r_job)
        opt = pick(machine_options(inst, seed, (), R, A), r_mach)
        batch = ((seed, opt[2]),)
        t_cur, P, D, size = opt[0], p2[seed], d[seed], s[seed]
        U.remove(seed)
        # (23)-(24) cost-based fill over a look-ahead window
        while True:
            scored = []
            for j in U[: 2 * Q]:
                if size + s[j] > Q:
                    continue
                opts = machine_options(inst, j, batch, R, A)
                if not opts:
                    continue
                o = pick(opts, r_mach)
                t_new, P_new, D_new = o[0], max(P, p2[j]), min(D, d[j])
                cost = (t_new - t_cur) + (P_new - P)
                if t_view:
                    cost += max(0.0, t_new + P_new - D_new) - max(0.0, t_cur + P - D)
                if cost <= gamma * p2[j] + EPS:
                    scored.append((cost, j, o))
            if not scored:
                break
            scored.sort(key=lambda x: (x[0], x[1]))
            _, j, o = pick(scored, r_job)
            batch += ((j, o[2]),)
            t_cur, P, D, size = o[0], max(P, p2[j]), min(D, d[j]), size + s[j]
            U.remove(j)
        # close with one TJIT step (8)-(10)
        cl = {}
        for j, mm in batch:
            cl.setdefault(mm, []).append(j)
        E = {mm: R[mm] + sum(p1[j][mm] for j in js) for mm, js in cl.items()}
        t = max([A] + list(E.values()))
        for mm, js in cl.items():
            R[mm] = max(E[mm], t - cell_slack(inst, js, mm))
        A = t + P
        plan.append(batch)
    plan = tuple(plan)
    return merge_post_pass(inst, plan) if merge_pass else plan


def merge_post_pass(inst, plan):
    """Merge adjacent batches when capacity and cells allow and the merged plan weakly dominates."""
    from common.moves import cells_feasible
    S = sweep(inst, plan)
    k = 0
    while k + 1 < S.K:
        if S.size[k] + S.size[k + 1] <= inst["Q"] and cells_feasible(inst, S.plan[k] + S.plan[k + 1]):
            new = S.plan[:k] + (S.plan[k] + S.plan[k + 1],) + S.plan[k + 2:]
            S2 = sweep(inst, new)
            if weakly(S2.f, S.f):
                S = S2
                continue
        k += 1
    return S.plan


def deterministic_set(inst):
    """The deterministic constructions of §4: 6 views x 2 gammas, duplicates removed (up to 12)."""
    out, seen = [], set()
    variants = [("EDD", 0.5), ("LPT", 0.5), ("TIGHT", 0.5), ("BLEND", 0.25), ("BLEND", 0.5),
                ("BLEND", 0.75)]
    for view, w in variants:
        for g in (0.5, 1.0):
            p = stbc(inst, view, g, w)
            if p not in seen:
                seen.add(p)
                out.append(p)
    return out


def randomized(inst, rng):
    view = rng.choice(VIEWS)
    return stbc(inst, view, rng.uniform(0.4, 1.0), rng.uniform(0.2, 0.8), r_job=3, r_mach=2, rng=rng)


def random_plan(inst, rng):
    """Random feasible plan: random order, next-fit, random feasible machine (diversity)."""
    prepare(inst)
    jobs = list(range(inst["n"]))
    rng.shuffle(jobs)
    plan, cur, size = [], (), 0
    R0 = [0.0] * inst["m"]
    for j in jobs:
        if cur and (size + inst["s"][j] > inst["Q"] or rng.random() < 0.3):
            plan.append(cur)
            cur, size = (), 0
        opts = machine_options(inst, j, cur, R0, 0.0)
        if not opts:
            plan.append(cur)
            cur, size = (), 0
            opts = machine_options(inst, j, cur, R0, 0.0)
        cur += ((j, rng.choice(opts)[2]),)
        size += inst["s"][j]
    plan.append(cur)
    return tuple(plan)


def perturb(inst, plan, rng, k_min=1, k_max=4):
    """HW3-style perturbation: U{k_min..k_max} random feasible moves (N1/N2/N6/N7)."""
    S = sweep(inst, plan)
    for _ in range(rng.randint(k_min, k_max)):
        c = random_move(inst, S, rng)
        if c is not None:
            S = sweep(inst, c.plan)
    return S.plan
