"""Neighbourhood moves, the front-directed candidate list and partner bias.

A candidate is a dict {kind, ..., kmin, objective}.  apply() turns it into a new plan; only the
chosen candidate is evaluated (one budget unit per bee).

Pools (Algorithm_Design.md, Section 4.5):
    C-moves  pruned swaps / relocations that can shorten the Cmax path, merge a critical batch with a
             neighbour, unpin a thermal-pull cell, reposition a critical batch
    T-moves  pruned swaps / relocations that can shorten the path to k* or raise D_k*, the urgent job
             to a new batch before k*, split k* by due date, move k* earlier, EDD re-sort
    R-moves  random feasible swap / relocation / machine change (diversity)
"""
import math

from .decoder import cell_slack
from .plan import make_batch, cells as cells_of
from .pruning import sample_swaps, sample_relocations, check_relocate


# ---------------------------------------------------------------------------------------------------
# structural generators
def _single_machine(view, j, pos):
    inst = view.inst
    R, Aprev = view.sched.states[min(pos, len(view.plan))]
    opts = []
    for m in range(inst["m"]):
        E = R[m] + inst["p1"][j][m]
        t_hat = max(Aprev, E)
        opts.append((t_hat, max(E, t_hat - inst["W"][j]), m))
    return min(opts)[2]


def gen_new_batch(view, j, pos):
    a, _ = view.pos[j]
    if len(view.plan[a]) == 1 and pos in (a, a + 1):
        return None
    return dict(kind="new_batch", j=j, a=a, pos=pos, m=_single_machine(view, j, pos), kmin=min(a, pos))


def gen_merge(view, k):
    """Merge batches k and k+1 (keep machines) if capacity and every merged cell's slack allow."""
    inst = view.inst
    if k < 0 or k + 1 >= len(view.plan):
        return None
    if view.loads[k] + view.loads[k + 1] > inst["Q"]:
        return None
    merged = list(view.plan[k]) + list(view.plan[k + 1])
    for m, js in cells_of(merged).items():
        if cell_slack(inst, js, m)[0] < -1e-9:
            return None
    return dict(kind="merge", k=k, kmin=k)


def gen_split_due(view, k):
    b = view.plan[k]
    if len(b) < 2:
        return None
    d = view.inst["d"]
    srt = sorted(b, key=lambda x: d[x[0]])
    h = len(srt) // 2
    return dict(kind="split", k=k, first=tuple(srt[:h]), second=tuple(srt[h:]), kmin=k)


def gen_reposition(view, k, delta):
    k2 = k + delta
    if k2 < 0 or k2 >= len(view.plan) or k2 == k:
        return None
    return dict(kind="reposition", k=k, k2=k2, kmin=min(k, k2))


def gen_edd(view):
    order = sorted(range(len(view.plan)), key=lambda k: view.sched.D[k])
    if order == list(range(len(view.plan))):
        return None
    kmin = next(i for i, k in enumerate(order) if i != k)
    return dict(kind="edd", order=order, kmin=kmin)


def gen_machine_change(view, j, m):
    k, m0 = view.pos[j]
    if m == m0:
        return None
    js = view.cellsets[k].get(m, []) + [j]
    if cell_slack(view.inst, js, m)[0] < -1e-9:
        return None
    return dict(kind="machine", j=j, k=k, m=m, kmin=k)


def gen_unpin(view, rng):
    """Raise the slack of a thermal-pull cell on the Cmax path: move its binding job to another machine
    of the same batch (60 %) or to the next batch."""
    pulls = list(view.pc["pull"])
    if not pulls:
        return None
    k, m = rng.choice(pulls)
    inst = view.inst
    js = view.cellsets[k][m]
    order = cell_slack(inst, js, m)[2]
    W, p1 = inst["W"], inst["p1"]
    after, binding, best = 0.0, None, math.inf
    for j in reversed(order):
        if W[j] - after < best:
            best, binding = W[j] - after, j
        after += p1[j][m]
    if rng.random() < 0.6:
        for m2 in rng.sample(range(inst["m"]), inst["m"]):
            c = gen_machine_change(view, binding, m2)
            if c:
                return c
    if k + 1 < len(view.plan):
        return check_relocate(view, binding, k + 1, pruning=False)
    return None


# ---------------------------------------------------------------------------------------------------
def generate(view, objective, rng, pruning=True, max_tries=6, scale=1.0, c_extra=0.0):
    """One candidate from the pool of ``objective`` ('C', 'T' or 'R'), or None.  ``scale`` multiplies the random
    tries of the swap / relocation samplers (ABACParams.sample_tries)."""
    K = len(view.plan)
    ts, tr = max(1, round(80 * scale)), max(1, round(60 * scale))
    for _ in range(max_tries):
        r = rng.random()
        c = None
        if objective == "C" and c_extra > 0 and rng.random() < c_extra:     # targeted C-moves
            from .targeted import EXTRA
            c = EXTRA[rng.randrange(len(EXTRA))](view, rng)
        elif objective == "C":
            if r < 0.40:
                c = (sample_swaps(view, "C", 1, rng, pruning, ts) or [None])[0]
            elif r < 0.65:
                c = (sample_relocations(view, "C", 1, rng, pruning, tr) or [None])[0]
            elif r < 0.78:
                ks = sorted(view.pc["Pbatch"])
                k = rng.choice(ks) if ks else rng.randrange(K)
                c = gen_merge(view, k + rng.choice((-1, 0)))
            elif r < 0.90:
                c = gen_unpin(view, rng)
            else:
                ks = sorted(view.pc["Pbatch"])
                k = rng.choice(ks) if ks else rng.randrange(K)
                c = gen_reposition(view, k, rng.choice((-1, 1)))
        elif objective == "T":
            if view.ks is None:
                return None
            if r < 0.35:
                c = (sample_swaps(view, "T", 1, rng, pruning, ts) or [None])[0]
            elif r < 0.60:
                c = (sample_relocations(view, "T", 1, rng, pruning, tr) or [None])[0]
            elif r < 0.72:
                c = gen_new_batch(view, view.u, max(0, view.ks - rng.randint(0, 2)))
            elif r < 0.84:
                c = gen_split_due(view, view.ks)
            elif r < 0.95:
                c = gen_reposition(view, view.ks, -rng.randint(1, 2))
            else:
                c = gen_edd(view)
        else:
            if r < 0.45:
                c = (sample_swaps(view, "R", 1, rng, False, ts) or [None])[0]
            elif r < 0.85:
                c = (sample_relocations(view, "R", 1, rng, False, tr) or [None])[0]
            else:
                c = gen_machine_change(view, rng.randrange(view.inst["n"]), rng.randrange(view.inst["m"]))
        if c:
            c["objective"] = objective
            return c
    return None


def candidate_list(view, archive, params, rng, eps_r=None):
    """Front-directed list of up to Lc candidates.  eps_r overrides params.eps_r (0 = path moves only, used for stagnating sources)."""
    eps_r = params.eps_r if eps_r is None else eps_r
    cmin, cmax = archive.extremes()
    if view.sched.Tmax <= 0:
        pT = 0.0
    elif cmax - cmin <= 0:
        pT = 0.5
    else:
        rho = min(1.0, max(0.0, (view.sched.Cmax - cmin) / (cmax - cmin)))
        pT = params.p_min + (1 - 2 * params.p_min) * (1 - rho)
    L = params.Lc
    nT = math.ceil((1 - eps_r) * pT * L)
    nC = max(0, math.ceil((1 - eps_r) * L) - nT)
    nR = max(0, L - nT - nC)
    out, keys = [], set()
    for obj, cnt in (("T", nT), ("C", nC), ("R", nR)):
        for _ in range(cnt):
            scale, cx = params.sample_tries, params.c_extra
            c = generate(view, obj, rng, True, params.max_tries, scale, cx)
            if c is None and obj != "R":
                c = generate(view, "R", rng, True, params.max_tries, scale, cx)
            if c is None:
                continue
            k = describe(c)
            if k not in keys:
                keys.add(k)
                out.append(c)
    return out, dict(nT=nT, nC=nC, nR=nR, pT=pT)


# ---------------------------------------------------------------------------------------------------
def partner_score(view, cand, partner_bidx):
    """How many co-batchings the move creates that the partner plan also has."""
    if not partner_bidx:
        return 0
    plan = view.plan

    def mates(job, batch, excl):
        return sum(1 for x, _ in plan[batch] if x != excl and partner_bidx.get(x) == partner_bidx.get(job))

    if cand["kind"] == "swap":
        return mates(cand["j"], cand["a"], cand["i"]) + mates(cand["i"], cand["b"], cand["j"])
    if cand["kind"] == "relocate":
        return mates(cand["j"], cand["b"], None)
    return 0


def choose(view, cands, rng, partner_bidx=None, partner_bias=0.0):
    if not cands:
        return None, False
    if partner_bidx and partner_bias > 0 and rng.random() < partner_bias:
        scores = [partner_score(view, c, partner_bidx) for c in cands]
        best = max(scores)
        if best > 0:
            return rng.choice([c for c, s in zip(cands, scores) if s == best]), True
    return rng.choice(cands), False


# ---------------------------------------------------------------------------------------------------
def apply(plan, cand):
    """New plan (tuple of batches) for a candidate.  Unchanged batches keep their identity."""
    kind = cand["kind"]
    if kind == "plan":                         # whole-plan candidates (transplant, directed rebuild)
        return cand["plan"]
    P = list(plan)
    if kind == "swap":
        a, b, i, j = cand["a"], cand["b"], cand["i"], cand["j"]
        P[a] = make_batch([x for x in P[a] if x[0] != i] + [(j, cand["mj"])])
        P[b] = make_batch([x for x in P[b] if x[0] != j] + [(i, cand["mi"])])
    elif kind == "relocate":
        a, b, j = cand["a"], cand["b"], cand["j"]
        P[b] = make_batch(list(P[b]) + [(j, cand["m"])])
        rest = [x for x in P[a] if x[0] != j]
        if rest:
            P[a] = make_batch(rest)
        else:
            P.pop(a)
    elif kind == "new_batch":
        a, j, pos = cand["a"], cand["j"], cand["pos"]
        rest = [x for x in P[a] if x[0] != j]
        P.insert(pos, make_batch([(j, cand["m"])]))
        a2 = a + 1 if pos <= a else a
        if rest:
            P[a2] = make_batch(rest)
        else:
            P.pop(a2)
    elif kind == "merge":
        k = cand["k"]
        P[k:k + 2] = [make_batch(list(P[k]) + list(P[k + 1]))]
    elif kind == "split":
        k = cand["k"]
        P[k:k + 1] = [make_batch(cand["first"]), make_batch(cand["second"])]
    elif kind == "reposition":
        k, k2 = cand["k"], cand["k2"]
        b = P.pop(k)
        P.insert(k2, b)
    elif kind == "edd":
        P = [P[k] for k in cand["order"]]
    elif kind == "machine":
        k, j, m = cand["k"], cand["j"], cand["m"]
        P[k] = make_batch([x for x in P[k] if x[0] != j] + [(j, m)])
    else:
        raise ValueError(kind)
    return tuple(P)


def describe(c):
    J = lambda j: f"J{j + 1}"
    B = lambda k: f"B{k + 1}"
    kind = c["kind"]
    if kind == "swap":
        return f"swap {J(c['i'])} ({B(c['a'])}) <-> {J(c['j'])} ({B(c['b'])})"
    if kind == "relocate":
        return f"move {J(c['j'])} from {B(c['a'])} to {B(c['b'])} on M{c['m'] + 1}"
    if kind == "new_batch":
        return f"move {J(c['j'])} into a new batch at position {c['pos'] + 1}"
    if kind == "merge":
        return f"merge {B(c['k'])} with {B(c['k'] + 1)}"
    if kind == "split":
        return f"split {B(c['k'])} by due date"
    if kind == "reposition":
        return f"move {B(c['k'])} to position {c['k2'] + 1}"
    if kind == "edd":
        return "re-sort batches by due date (EDD)"
    if kind == "machine":
        return f"move {J(c['j'])} to M{c['m'] + 1} within {B(c['k'])}"
    if kind == "plan":
        return c.get("label", "new plan")
    return kind
