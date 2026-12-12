"""TJIT-MA – Thermal Just-In-Time Memetic Algorithm (Algorithm_Design.md §7).

NSGA-II core (Eqs. 37-39), batch-preserving crossover BPX (41a-41b), partition distance (42),
optional local search ls_mode in {'tabu', 'descent', 'none'} (§6.2), extreme intensification."""
import math

import numpy as np

from common.context import BudgetReached, Context
from common.ls import intensify_extremes, local_search
from common.moves import cells_feasible, front_pT, gen_candidates
from common.pareto import crowding, dominates, nondominated_sort
from common.stbc import deterministic_set, perturb, random_plan, randomized

# Default = the size-scaled setting of the response-surface DOE (doe_rsm/, phase 2b "scaled", confirmed best in phase 3
# on 150 generated holdout instances: results/doe_rsm/phase3/analysis/report.txt).  N, Lc and p_ls are given at
# n_ref = 50 jobs and follow their size law (scaling), inside scale_bounds; e.g. N = 16/8/5/3, Lc = 24/62/99/158 and
# p_ls = 0.5/0.25/0.12/0.05 at 10/50/100/200 jobs.  LEGACY_DEFAULTS are the previous defaults: the old DOE (doe/) and
# the earlier tuned setting (C08 = LEGACY_DEFAULTS with N=20, L_TS=30) were run on them, so they stay reproducible.
LEGACY_DEFAULTS = dict(N=40, L_TS=15, p_ls=0.5, ls_mode="tabu", intensify_mode="tabu", Lc=16, pc=0.9,
                       pm=0.3, theta=0.5, eps_r=0.15, p_min=0.2, intensify_every=10, intensify_iters=15,
                       immigrant_frac=0.15, stagnation_gens=10, d_min=0.05, scaling=None, n_ref=50)
DEFAULTS = dict(N=7.718652, L_TS=120, p_ls=0.25177, ls_mode="tabu", intensify_mode="tabu", Lc=61.518912, pc=0.3,
                pm=0.35, theta=0.5, eps_r=0.6, p_min=0.2, intensify_every=28, intensify_iters=40,
                immigrant_frac=0.175, stagnation_gens=7, d_min=0.05,
                scaling={"N": -0.7306, "Lc": 0.6823, "p_ls": -0.1322}, n_ref=50,
                scale_bounds={"N": (3, 16), "Lc": (24, 192), "p_ls": (0.05, 0.5)})

# Instance multiplier (size scaling).  scaling = {parameter: b}; the value given for a parameter is its value at
# n = n_ref, and at n jobs it becomes
#   multiplicative parameters (counts and the tenure factor):  x(n) = x_ref * (n / n_ref) ** b
#   additive parameters (probabilities and shares):            x(n) = x_ref + b * log2(n / n_ref), clipped
# b = 0 (or a parameter left out) means the parameter does not depend on size.  The exponents come from the
# response-surface DOE (doe_rsm/): the optimum of the fitted surface per size, fitted by a straight line in log2(n/50).
#
# A scaled value is clipped to (floor, ceiling) below: the lowest and highest value of the parameter tested anywhere in
# the DOE (phases 1, 2, 2b of doe_rsm/), so the size law never takes a parameter where the algorithm was never run
# (p_ls -> 0 would switch local search off; N < 3 leaves NSGA-II without a population).  P["scale_bounds"] =
# {parameter: (lo, hi)} narrows them further for one setting, e.g. to the box its law was fitted on.  Values that are
# given and not scaled are used as given.
SCALE_MULT = {"N": (3, 60), "L_TS": (8, 120), "Lc": (6, 192), "intensify_iters": (5, 40),
              "stagnation_gens": (3, 25), "intensify_every": (3, 30), "theta": (0.25, 1.0)}
SCALE_ADD = {"p_ls": (0.05, 1.0), "pm": (0.1, 0.6), "pc": (0.3, 1.0), "eps_r": (0.05, 0.6),
             "p_min": (0.05, 0.35), "immigrant_frac": (0.05, 0.3)}
INTEGER = {"N", "L_TS", "Lc", "intensify_iters", "stagnation_gens", "intensify_every"}


def scale_bounds(name, P=None):
    """(floor, ceiling) of a scaled parameter: SCALE_MULT / SCALE_ADD narrowed by P["scale_bounds"][name]."""
    lo, hi = SCALE_MULT[name] if name in SCALE_MULT else SCALE_ADD[name]
    own = ((P or {}).get("scale_bounds") or {}).get(name)
    if own is not None:
        lo, hi = max(lo, own[0]), min(hi, own[1])
        if lo > hi:
            raise ValueError(f"scale_bounds of {name!r} {tuple(own)} lie outside the tested range "
                             f"{SCALE_MULT.get(name) or SCALE_ADD[name]}")
    return lo, hi


def scale_params(P, n):
    """Parameters for an n-job instance: P with the instance multiplier applied (see SCALE_MULT, SCALE_ADD).
    Integer parameters are rounded; every scaled value is kept inside scale_bounds(name, P)."""
    P = dict(P)
    for name, b in (P.get("scaling") or {}).items():
        if name in SCALE_MULT:
            v = P[name] * (n / P["n_ref"]) ** b
        elif name in SCALE_ADD:
            v = P[name] + b * math.log2(n / P["n_ref"])
        else:
            raise ValueError(f"parameter {name!r} cannot be scaled with instance size")
        lo, hi = scale_bounds(name, P)
        v = min(hi, max(lo, v))
        if name in INTEGER:                    # round inside the bounds (lo, hi are whole numbers for counts)
            v = min(int(hi), max(int(math.ceil(lo)), int(round(v))))
        P[name] = v
    for name in INTEGER:                       # DOE points may give fractional counts too
        P[name] = int(round(P[name]))
    return P


def labels(inst, S):
    lab = np.empty(inst["n"], dtype=np.int32)
    for k, b in enumerate(S.plan):
        for j, _ in b:
            lab[j] = k
    return lab


def partition_distance(la, lb):
    """Co-batch Jaccard distance (Eq. 42): 1 - |pairs together in both| / |pairs together in either|."""
    sa = np.triu(la[:, None] == la[None, :], 1)
    sb = np.triu(lb[:, None] == lb[None, :], 1)
    union = np.logical_or(sa, sb).sum()
    if union == 0:
        return 0.0
    return 1.0 - float(np.logical_and(sa, sb).sum()) / float(union)


def bpx(inst, p1, p2, rng):
    """Batch-preserving crossover: receiver p1, donor p2 (Schedules). Returns (child, merged|None)."""
    K2 = p2.K
    length = rng.randint(1, max(1, math.ceil(K2 / 2)))
    if rng.random() < 0.5:                       # start at the least wasteful donor batch (20)
        waste = [inst["Q"] * p2.P[k] - sum(inst["s"][j] * inst["p2"][j] for j, _ in p2.plan[k])
                 for k in range(K2)]
        u = min(range(K2), key=lambda k: waste[k])
    else:
        u = rng.randrange(K2)
    u = min(u, K2 - length)
    block = p2.plan[u:u + length]
    J = {j for b in block for j, _ in b}
    rel = p2.t[u] / p2.cmax                      # relative start time (41b)
    receiver, shrunk = [], []
    q = None
    for k, b in enumerate(p1.plan):
        if q is None and p1.t[k] / p1.cmax >= rel:
            q = len(receiver)
        nb = tuple(x for x in b if x[0] not in J)
        if nb:
            receiver.append(b if len(nb) == len(b) else nb)
            shrunk.append(len(nb) < len(b))
    if q is None:
        q = len(receiver)
    child = tuple(receiver[:q]) + tuple(block) + tuple(receiver[q:])
    flags = shrunk[:q] + [False] * len(block) + shrunk[q:]
    # consolidation: one merge of adjacent batches, at least one of which shrank
    merged = None
    for k in range(len(child) - 1):
        if (flags[k] or flags[k + 1]) and \
                sum(inst["s"][j] for j, _ in child[k] + child[k + 1]) <= inst["Q"] and \
                cells_feasible(inst, child[k] + child[k + 1]):
            merged = child[:k] + (child[k] + child[k + 1],) + child[k + 2:]
            break
    return child, merged


def resolve_params(params):
    """DEFAULTS overridden by params.  A parameter given explicitly is not scaled by the default size laws: they apply
    only to the parameters left at their default (unless params brings its own scaling, which then replaces them)."""
    P = dict(DEFAULTS, **params)
    if "scaling" not in params:
        P["scaling"] = {k: b for k, b in (DEFAULTS["scaling"] or {}).items() if k not in params}
    return P


def run(inst, budget, seed, **params):
    P = scale_params(resolve_params(params), inst["n"])
    ctx = Context(inst, budget, seed)
    ctx.stats["params_used"] = {k: v for k, v in P.items() if k not in ("scaling", "scale_bounds")}
    inst, rng, A = ctx.inst, ctx.rng, ctx.archive
    N = int(P["N"])
    pop = []

    def lab(S):
        return labels(inst, S)

    try:
        # ---------------- initial population (§4 mix)
        keys, labs = set(), []

        def admit(plan):
            S, _ = ctx.eval_plan(plan)
            if S.key() in keys:
                return False
            la = lab(S)
            if any(partition_distance(la, x) < P["d_min"] for x in labs):
                return False
            keys.add(S.key())
            labs.append(la)
            pop.append(S)
            return True

        det = deterministic_set(inst)
        det_S = [ctx.rebuild(p) for p in det]
        ranks = nondominated_sort([S.f for S in det_S])
        det_nd = [S.plan for S, r in zip(det_S, ranks) if r == 0][: max(1, N // 3)]
        for p in det_nd:
            admit(p)
        quotas = [("rand", int(0.5 * N)), ("pert", int(0.2 * N))]
        for kind, q in quotas:
            got, tries = 0, 0
            while got < q and tries < 5 * q:
                tries += 1
                plan = randomized(inst, rng) if kind == "rand" else perturb(inst, rng.choice(det), rng)
                got += admit(plan)
        tries = 0
        while len(pop) < N and tries < 10 * N:
            tries += 1
            admit(random_plan(inst, rng))
        while len(pop) < max(2, N // 2):          # never start with a degenerate population
            S, _ = ctx.eval_plan(randomized(inst, rng))
            pop.append(S)
        ctx.stats["init_front"] = A.front()
        A.set_R0([S.f for S in pop])

        gen, stagnant, version = 0, 0, A.version
        hist = ctx.history
        hist.update(gens=[], immigrations=[], intensify=[])

        def record():
            fs_ = [S.f for S in pop]
            rk = nondominated_sort(fs_)
            hist["gens"].append(dict(evals=ctx.evals, pop=fs_, rank1=sum(1 for r in rk if r == 0),
                                     archive=len(A), ls_calls=ctx.stats.get("ls_calls", 0)))
        record()
        while True:
            fs = [S.f for S in pop]
            rank = nondominated_sort(fs)
            cd = [0.0] * len(pop)
            for r in set(rank):
                idx = [i for i in range(len(pop)) if rank[i] == r]
                for i, v in zip(idx, crowding([fs[i] for i in idx])):
                    cd[i] = v

            def tournament():
                a, b = rng.sample(range(len(pop)), 2)
                return pop[a] if (rank[a], -cd[a]) <= (rank[b], -cd[b]) else pop[b]

            offspring = []
            while len(offspring) < N:
                p1, p2 = tournament(), tournament()
                if rng.random() < P["pc"]:
                    pairs = [bpx(inst, p1, p2, rng), bpx(inst, p2, p1, rng)]
                else:
                    pairs = [(p1.plan, None), (p2.plan, None)]
                for child, merged in pairs:
                    S, entered = ctx.eval_plan(child)
                    if merged is not None:
                        Sm, e2 = ctx.eval_plan(merged)
                        if not dominates(S.f, Sm.f):
                            S, entered = Sm, entered or e2
                    if rng.random() < P["pm"]:
                        c = gen_candidates(inst, S, 1, front_pT(A, S.f, P["p_min"]), rng, P["eps_r"])
                        if c:
                            _, _, e3 = ctx.eval_cand(S, c[0])
                            S, entered = ctx.rebuild(c[0].plan), entered or e3
                    if P["ls_mode"] != "none" and (entered or rng.random() < P["p_ls"]):
                        S = local_search(ctx, S, P["ls_mode"], P["L_TS"], P["Lc"], P["theta"],
                                         P["eps_r"], P["p_min"])
                        ctx.bump("ls_calls")
                    offspring.append(S)
            pop = survive(inst, pop + offspring, N, rng)
            gen += 1
            ctx.stats["generations"] = gen
            record()
            if gen % P["intensify_every"] == 0 and P["intensify_mode"] != "off":
                hist["intensify"].append(ctx.evals)
                intensify_extremes(ctx, P["intensify_mode"], P["intensify_iters"], P["Lc"], P["theta"])
            if A.version == version:
                stagnant += 1
            else:
                stagnant, version = 0, A.version
            if stagnant >= P["stagnation_gens"]:
                stagnant = 0
                k = max(1, int(P["immigrant_frac"] * N))
                for i in range(max(0, len(pop) - k), len(pop)):
                    S, _ = ctx.eval_plan(randomized(inst, rng))
                    pop[i] = S
                ctx.bump("immigrations")
                hist["immigrations"].append(ctx.evals)
    except BudgetReached:
        pass
    return ctx


def survive(inst, pool, N, rng):
    """NSGA-II elitist survival with duplicate handling (§7): duplicate plans removed; among plans
    with the same objective vector all but the most distant one are demoted by one front."""
    uniq, seen = [], set()
    for S in pool:
        if S.key() not in seen:
            seen.add(S.key())
            uniq.append(S)
    fs = [S.f for S in uniq]
    rank = nondominated_sort(fs)
    groups = {}
    for i, f in enumerate(fs):
        groups.setdefault(f, []).append(i)
    for f, idx in groups.items():
        if len(idx) > 1:
            labs = {i: labels(inst, uniq[i]) for i in idx}
            others = [i for i in range(len(uniq)) if i not in idx]
            sample = rng.sample(others, min(5, len(others))) if others else []
            slabs = [labels(inst, uniq[i]) for i in sample]

            def spread(i):
                return sum(partition_distance(labs[i], x) for x in slabs) if slabs else 0.0
            keep = max(idx, key=spread)
            for i in idx:
                if i != keep:
                    rank[i] += 1
    order = []
    for r in sorted(set(rank)):
        idx = [i for i in range(len(uniq)) if rank[i] == r]
        cd = crowding([fs[i] for i in idx])
        idx = [i for _, i in sorted(zip(cd, idx), key=lambda x: -x[0])]
        order.extend(idx)
        if len(order) >= N:
            break
    return [uniq[i] for i in order[:N]]
