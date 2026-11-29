"""Problem-specific moves and repairs, on the bees' PlanView and candidate dicts.

Targeted C-moves (ABACParams.c_extra gives them that share of the C draws):
    fr_relocate  the dominant job of a C-path batch (the most wasteful one with probability 0.7) moves to the batch
                 whose chamber time is closest above its own (a free rider: P_b >= p2_j, capacity), machine by the machine rule
    dom_swap     the dominant job of a C-path batch swaps with a shorter job of a batch at least as long
    ejection     the dominant job enters a capacity-blocked batch at least as long by ejecting that batch's
                 shortest job to a neighbouring batch (or to a new batch after it)
Repairs D10 (EDD exchange of two chamber-bound adjacent batches around k*) and D11 (dominant-job descent into
    the next batch when it is a free rider there and due no earlier), as extra repair candidates.

All moves are feasible by construction (capacity, cell slack via the machine rule) and return candidate dicts.
"""
from .plan import make_batch
from .pruning import check_relocate, check_swap


def _waste(inst, view, k):
    p2, s = inst["p2"], inst["s"]
    return inst["Q"] * view.sched.P[k] - sum(s[j] * p2[j] for j, _ in view.plan[k])


def _path_batch(inst, view, rng):
    ks = sorted(view.pc["Pbatch"])
    if not ks:
        return None
    if rng.random() < 0.7:
        return max(ks, key=lambda k: (_waste(inst, view, k), -k))
    return rng.choice(ks)


def fr_relocate(view, rng):
    inst = view.inst
    a = _path_batch(inst, view, rng)
    if a is None:
        return None
    j = view.pmax[a][1]
    p2, s, Q, P = inst["p2"], inst["s"], inst["Q"], view.sched.P
    dest = [b for b in range(len(view.plan)) if b != a and P[b] >= p2[j] and view.loads[b] + s[j] <= Q]
    for b in sorted(dest, key=lambda b: (P[b] - p2[j], rng.random()))[:3]:
        c = check_relocate(view, j, b, pruning=False)
        if c:
            return c
    return None


def dom_swap(view, rng):
    inst = view.inst
    a = _path_batch(inst, view, rng)
    if a is None or len(view.plan[a]) < 2:
        return None
    j = view.pmax[a][1]
    p2, s, Q, P = inst["p2"], inst["s"], inst["Q"], view.sched.P
    opts = [(P[b] - p2[j], -p2[i], rng.random(), i) for b in range(len(view.plan)) if b != a and P[b] >= p2[j]
            for i, _ in view.plan[b] if p2[i] < p2[j]
            and view.loads[a] - s[j] + s[i] <= Q and view.loads[b] - s[i] + s[j] <= Q]
    for *_, i in sorted(opts)[:3]:
        c = check_swap(view, j, i, pruning=False)
        if c:
            return c
    return None


def ejection(view, rng):
    inst = view.inst
    a = _path_batch(inst, view, rng)
    if a is None:
        return None
    j = view.pmax[a][1]
    p2, s, Q, P = inst["p2"], inst["s"], inst["Q"], view.sched.P
    plan, K = view.plan, len(view.plan)
    blocked = [b for b in range(K) if b != a and P[b] >= p2[j] and view.loads[b] + s[j] > Q
               and any(view.loads[b] - s[i] + s[j] <= Q for i, _ in plan[b])]
    if not blocked:
        return None
    b = min(blocked, key=lambda x: (P[x] - p2[j], rng.random()))
    i = min((i for i, _ in plan[b] if view.loads[b] - s[i] + s[j] <= Q), key=lambda x: (p2[x], rng.random()))
    mj = view.best_machine(b, j, leave=i)
    if mj is None:
        return None
    new = list(plan)
    new[b] = make_batch([x for x in plan[b] if x[0] != i] + [(j, mj)])
    rest = [x for x in plan[a] if x[0] != j]
    target = None
    for c in (b + 1, b - 1):
        if 0 <= c < K and c != a and view.loads[c] + s[i] <= Q:
            mi = view.best_machine(c, i)
            if mi is not None:
                new[c] = make_batch(list(plan[c]) + [(i, mi)])
                target = c
                break
    if target is None:                                   # a new batch right after b
        mi = view.best_machine(b + 1 if b + 1 < K else b, i) if b + 1 < K else None
        mi = mi if mi is not None else min(range(inst["m"]), key=lambda m: inst["p1"][i][m])
        new.insert(b + 1, make_batch([(i, mi)]))
        if a > b:
            a += 1
    if rest:
        new[a] = make_batch(rest)
    else:
        del new[a]
    new = tuple(new)
    kmin = next((k for k in range(min(K, len(new))) if new[k] is not plan[k]), min(K, len(new)))
    return dict(kind="plan", plan=new, kmin=kmin, label="ejection")


EXTRA = (fr_relocate, dom_swap, ejection)


# ------------------------------------------------------------------------------------------------- 3b repairs
def d10_candidate(view):
    """EDD exchange: adjacent batches around k*, D_k > D_{k+1}, both chamber-bound: swap their order."""
    S = view.sched
    K = len(view.plan)
    ks = view.ks if view.ks is not None else K - 1
    for k in range(max(0, ks - 3), min(K - 1, ks + 1)):
        if S.D[k] > S.D[k + 1] and S.mstar[k] == -1 and S.mstar[k + 1] == -1:
            new = list(view.plan)
            new[k], new[k + 1] = new[k + 1], new[k]
            return dict(kind="plan", plan=tuple(new), kmin=k, label="D10 EDD exchange", rule=13)
    return None


def d11_candidate(view, changed):
    """Dominant-job descent: the dominant job of a changed batch k moves into k+1 when it is a free rider there,
    due no earlier than D_{k+1}, and k's chamber time falls."""
    inst, S = view.inst, view.sched
    p2, d, s, Q = inst["p2"], inst["d"], inst["s"], inst["Q"]
    K = len(view.plan)
    for k in sorted(changed):
        if k >= K - 1 or len(view.plan[k]) < 2:
            continue
        P, j, other = view.pmax[k]
        b = k + 1
        if other >= P or view.loads[b] + s[j] > Q or p2[j] > S.P[b] or d[j] < S.D[b]:
            continue
        c = check_relocate(view, j, b, pruning=False)
        if c:
            c["rule"] = 14
            return c
    return None
