"""Hives, queens and the bee operators that share information.

    regions / queens    one shared archive, H contiguous slices by C_max; the queen of a slice is its point
                        with the largest exclusive hypervolume contribution
    transplant          copy a block of 1-2 queen batches into a plan at the same relative start
    repair_candidates   rules 10-12: forward merge, tail fold, free rider
    directed_plan       directed scout: destruction-construction from an archive gap
    filter_delta        hive filters: EDD-consistent order (T-end hive), similar-p2 grouping (C-end hive)
    canonical_key       plan identity up to identical jobs (rules 7-9)

No function here evaluates a plan: the colony decides what to evaluate and charges the budget.
"""
import math

from .construct import view_order
from .decoder import cell_slack
from .moves import gen_merge
from .pareto import contributions
from .plan import first_change, make_batch, cells as cells_of
from .pruning import check_relocate


# ------------------------------------------------------------------------------------------------ keys
_SIG = {}


BATCH_MAX = 400_000          # per-batch cache entries kept per instance before it is cleared


def _entry(inst):
    hit = _SIG.get(id(inst))
    if hit is not None and hit[0] is inst:          # id() can be reused once an instance is freed
        return hit
    sig = [(inst["s"][j], inst["p2"][j], inst["d"][j], round(inst["W"][j], 9), tuple(inst["p1"][j]))
           for j in range(inst["n"])]
    if len(_SIG) > 64:
        _SIG.clear()
    hit = (inst, sig, {}, {})                      # instance, job signatures, batch -> key part, batch -> filter parts
    _SIG[id(inst)] = hit
    return hit


def canonical_key(inst, plan):
    """Identical jobs (same s, p2, d, W and Stage 1 times) are interchangeable, so two plans with the same
    key have the same schedule and objectives (rules 6 and 9 generalised; rule 7 is the memory itself).
    The canonical form of each batch is hashed once and cached; the key hashes the sequence of batch hashes."""
    _, sig, parts, _ = _entry(inst)
    hs = []
    for b in plan:
        e = parts.get(id(b))                       # cached by identity (the entry keeps the batch alive)
        if e is not None and e[0] is b:
            hs.append(e[1])
            continue
        h = hash(tuple(sorted((sig[j], m) for j, m in b)))
        if len(parts) >= BATCH_MAX:
            parts.clear()
        parts[id(b)] = (b, h)
        hs.append(h)
    return hash(tuple(hs))


# ------------------------------------------------------------------------------------------ regions
def region_of(c, cmin, width, H):
    """Region index of a point with makespan c; a point on a boundary goes to the lower region."""
    if H <= 1 or width <= 0 or c <= cmin:
        return 0
    return min(H - 1, max(0, math.ceil((c - cmin) / width - 1e-12) - 1))


def regions(front, H):
    """(cmin, width) of the H slices of a front sorted by Cmax."""
    if not front:
        return 0.0, 0.0
    cmin, cmax = front[0][0], front[-1][0]
    return cmin, (cmax - cmin) / H if H > 0 else 0.0


def elect_queens(archive, H):
    """[(obj, plan)] per hive: the archived point of the hive's slice with the largest exclusive hypervolume
    contribution; an empty slice takes the archived point nearest to its centre."""
    items = archive.items
    if not items:
        return [None] * H
    front = [o for o, _ in items]
    hvc = contributions(front)
    cmin, width = regions(front, H)
    queens = []
    for h in range(H):
        idx = [i for i, o in enumerate(front) if region_of(o[0], cmin, width, H) == h]
        if idx:
            i = max(idx, key=lambda i: (hvc[i], -i))
        else:
            centre = cmin + (h + 0.5) * width
            i = min(range(len(front)), key=lambda i: abs(front[i][0] - centre))
        queens.append(items[i])
    return queens


def hive_key(h, H, obj, ideal, span):
    """Order inside hive h: lexicographic (C, T) for the C-hive, (T, C) for the T-hive, normalised distance to
    the ideal point for the hives in between.  Smaller is better."""
    c, t = obj
    if H <= 1:
        return (math.hypot((c - ideal[0]) / span[0], (t - ideal[1]) / span[1]), c, t)
    if h == 0:
        return (c, t)
    if h == H - 1:
        return (t, c)
    return (math.hypot((c - ideal[0]) / span[0], (t - ideal[1]) / span[1]), c, t)


# ---------------------------------------------------------------------------------------- transplant
def waste(inst, batch):
    """Unused chamber capacity-time of a batch: Q * P - sum s_j p2_j (batch waste)."""
    p2, s = inst["p2"], inst["s"]
    return inst["Q"] * max(p2[j] for j, _ in batch) - sum(s[j] * p2[j] for j, _ in batch)


def transplant(inst, recv, donor, rng, max_len=2):
    """Copy a block of 1..max_len consecutive donor batches into the receiver plan.  recv and donor are
    decoded schedules.  The block starts at the donor's least-wasteful batch (probability 0.5) or a random
    batch, and is inserted before the first receiver batch whose relative start is at least the block's
    relative start in the donor; its jobs leave their old receiver batches, and emptied batches are dropped.
    The child is always feasible: copied cells were feasible in the donor (cell slack depends only on the
    cell's jobs and machine), and removing jobs from a cell can only raise its slack.
    Returns (plan, kmin) or None if the child equals the receiver."""
    D, X = donor.plan, recv.plan
    K2 = len(D)
    if K2 == 0:
        return None
    length = rng.randint(1, max(1, min(max_len, K2)))
    if rng.random() < 0.5:
        u = min(range(K2), key=lambda k: waste(inst, D[k]))
    else:
        u = rng.randrange(K2)
    u = min(u, K2 - length)
    block = list(D[u:u + length])
    moved = {j for b in block for j, _ in b}
    rel = donor.t[u] / donor.Cmax if donor.Cmax > 0 else 0.0
    kept, q = [], None
    for k, b in enumerate(X):
        if q is None and recv.Cmax > 0 and recv.t[k] / recv.Cmax >= rel:
            q = len(kept)
        rest = [x for x in b if x[0] not in moved]
        if rest:
            kept.append(b if len(rest) == len(b) else make_batch(rest))
    if q is None:
        q = len(kept)
    child = tuple(kept[:q] + block + kept[q:])
    if child == X:
        return None
    return child, first_change(X, child)


# ---------------------------------------------------------------------------------------------- repair
def repair_candidates(view, changed):
    """Candidates for rules 10-12 after a transplant, most promising first.  ``changed`` = indices of batches
    that lost jobs.  They are kept by the colony only if the exact decode shows neither objective worse.
        10 free rider    a job of a shrunk batch moves into an earlier batch whose time it does not raise
        11 forward merge a shrunk batch merges into its predecessor (P_{k+1} <= P_k, capacity, slack)
        12 tail fold     a trailing single-job batch moves into an earlier batch whose time it does not raise"""
    inst, plan, sched = view.inst, view.plan, view.sched
    p2 = inst["p2"]
    out = []
    for k in sorted(changed):
        if 0 < k < len(plan) and sched.P[k] <= sched.P[k - 1]:
            c = gen_merge(view, k - 1)
            if c:
                c["rule"] = 11
                out.append(c)
    if len(plan) > 1 and len(plan[-1]) == 1:
        j = plan[-1][0][0]
        for a in range(len(plan) - 1):
            if p2[j] <= sched.P[a]:
                c = check_relocate(view, j, a, pruning=False)
                if c:
                    c["rule"] = 12
                    out.append(c)
                    break
    for k in sorted(changed):
        if k >= len(plan):
            continue
        for j, _ in plan[k]:
            for a in range(k):
                if p2[j] <= sched.P[a]:
                    c = check_relocate(view, j, a, pruning=False)
                    if c:
                        c["rule"] = 10
                        out.append(c)
                        break
    return out


def shrunk_batches(old_plan, new_plan):
    """Indices (in new_plan) of batches that are strict subsets of a batch of old_plan.  A batch is a strict
    subset of an old batch iff all its (job, machine) pairs sit in that one old batch and it is smaller."""
    where = {x: i for i, b in enumerate(old_plan) for x in b}
    olds = set(map(id, old_plan))
    out = []
    for k, b in enumerate(new_plan):
        if id(b) in olds:                          # an unchanged batch equals its old batch: not a strict subset
            continue
        homes = {where.get(x, -1) for x in b}
        if len(homes) == 1:
            i = homes.pop()
            if i >= 0 and len(set(b)) < len(set(old_plan[i])):
                out.append(k)
    return out


# ------------------------------------------------------------------------------------- directed scout
def scout_target(archive, h, H, rng, p_extreme):
    """Plan a directed scout starts from: an end of the largest gap between neighbouring archive points in
    hive h's slice (or the hive's extreme point with probability p_extreme for the C- and T-hives)."""
    items = archive.items
    if not items:
        return None
    if H > 1 and h in (0, H - 1) and rng.random() < p_extreme:
        return items[0][1] if h == 0 else items[-1][1]
    front = [o for o, _ in items]
    cmin, width = regions(front, H)
    idx = [i for i, o in enumerate(front) if region_of(o[0], cmin, width, H) == h] if H > 1 else list(range(len(front)))
    if not idx:
        centre = cmin + (h + 0.5) * width
        return items[min(range(len(front)), key=lambda i: abs(front[i][0] - centre))][1]
    lo, hi = max(0, idx[0] - 1), min(len(front) - 1, idx[-1] + 1)       # include the neighbours of the slice
    if hi == lo:
        return items[lo][1]
    rc = max(front[-1][0] - front[0][0], 1e-12)
    rt = max(front[0][1] - front[-1][1], 1e-12)
    gaps = [(math.hypot((front[i + 1][0] - front[i][0]) / rc, (front[i][1] - front[i + 1][1]) / rt), i)
            for i in range(lo, hi)]
    _, i = max(gaps)
    return items[i + rng.randint(0, 1)][1]


def directed_plan(inst, plan, view, rng, dmin, dmax):
    """Destruction-construction (iterated greedy): remove a share U(dmin, dmax) of the jobs and reinsert them in
    the order of the priority view ('LPT' for the C side, 'EDD' for the T side, 'BLEND' in between).  A job
    joins the existing batch that keeps capacity and cell slack and raises the batch time least (ties: due date
    closest for EDD, chamber time closest otherwise); if none fits it opens a new batch (at its due-date
    position for EDD and BLEND, at the end for LPT).  No evaluation is made here."""
    n = inst["n"]
    s, p2, d, p1 = inst["s"], inst["p2"], inst["d"], inst["p1"]
    k = max(1, round(rng.uniform(dmin, dmax) * n))
    removed = set(rng.sample(range(n), min(k, n)))
    batches = [[x for x in b if x[0] not in removed] for b in plan]
    batches = [b for b in batches if b]
    for j in [x for x in view_order(inst, view) if x in removed]:
        best = None
        for bi, b in enumerate(batches):
            if sum(s[x] for x, _ in b) + s[j] > inst["Q"]:
                continue
            cl = cells_of(b)
            ms = [m for m in range(inst["m"]) if cell_slack(inst, cl.get(m, []) + [j], m)[0] >= -1e-9]
            if not ms:
                continue
            P = max(p2[x] for x, _ in b)
            D = min(d[x] for x, _ in b)
            tie = abs(D - d[j]) if view == "EDD" else abs(P - p2[j])
            key = (max(0, p2[j] - P), tie, bi)
            if best is None or key < best[0]:
                best = (key, bi, min(ms, key=lambda m: p1[j][m]))
        if best:
            batches[best[1]].append((j, best[2]))
        else:
            m = min(range(inst["m"]), key=lambda m: p1[j][m])
            if view == "LPT":
                pos = len(batches)
            else:
                pos = next((i for i, b in enumerate(batches) if min(d[x] for x, _ in b) > d[j]), len(batches))
            batches.insert(pos, [(j, m)])
    return tuple(make_batch(b) for b in batches)


# ------------------------------------------------------------------------------------------ hive filters
def _parts(inst, plan, i):
    """[(due date D_b, p2 spread)] of the batches of a plan (i: which of the two), cached per batch."""
    cache = _entry(inst)[3]
    get, out = cache.get, []
    for b in plan:
        e = get(id(b))                             # cached by identity
        if e is not None and e[0] is b:
            out.append(e[1][i])
            continue
        d, p2 = inst["d"], inst["p2"]
        r = (min(d[j] for j, _ in b), max(p2[j] for j, _ in b) - min(p2[j] for j, _ in b))
        if len(cache) >= BATCH_MAX:
            cache.clear()
        cache[id(b)] = (b, r)
        out.append(r[i])
    return out


def _common(old, new):
    """(p, q): lengths of the common prefix and of the common suffix (not overlapping the prefix)."""
    Ko, Kn = len(old), len(new)
    lim = min(Ko, Kn)
    p = 0
    while p < lim and (new[p] is old[p] or new[p] == old[p]):
        p += 1
    q = 0
    while q < lim - p and (new[Kn - 1 - q] is old[Ko - 1 - q] or new[Kn - 1 - q] == old[Ko - 1 - q]):
        q += 1
    return p, q


def filter_delta(inst, h, H, base_plan, new_plan):
    """filter_score(new_plan) - filter_score(base_plan), computed on the changed batches only.  Every candidate
    of a bee comes from the same source plan, so ranking the candidates by this delta gives exactly the order of
    ranking them by filter_score: the source's own score is a common constant.

    Spread (C-hive) is a sum over batches, so only the changed batches differ.  Inversions (T-hive) count adjacent
    pairs; pairs inside the common prefix or the common suffix are the same in both plans, so only the pairs that
    touch the changed window (and its two neighbours) are counted."""
    if H <= 1 or h not in (0, H - 1):
        return 0
    p, q = _common(base_plan, new_plan)
    Kn, Ko = len(new_plan), len(base_plan)
    if h == 0:
        return (sum(_parts(inst, new_plan[p:Kn - q], 1)) - sum(_parts(inst, base_plan[p:Ko - q], 1)))
    lo = max(0, p - 1)

    def inv(plan, hi):
        D = _parts(inst, plan[lo:min(len(plan), hi + 1)], 0)
        return sum(1 for k in range(len(D) - 1) if D[k] > D[k + 1])

    return inv(new_plan, Kn - q) - inv(base_plan, Ko - q)

