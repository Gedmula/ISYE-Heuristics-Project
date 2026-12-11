"""Critical-Chain Batch Neighbourhood (Algorithm_Design.md §5).

Every generator returns a feasible candidate plan (capacity (2) and cell slack (6) are checked
when it is built) or None.  Candidates carry tabu information (§6):
    tabu_in  : attributes the move would create, checked against the memory
    tabu_rev : attributes stored when the move is accepted (they forbid reversing it)
Attributes are ('z', job, time) for time zones (Eq. 30) and ('m', job, machine)."""
import math

from common.evaluator import EPS, cell_slack


class Cand:
    __slots__ = ("plan", "kind", "tabu_in", "tabu_rev")

    def __init__(self, plan, kind, tabu_in, tabu_rev):
        self.plan, self.kind, self.tabu_in, self.tabu_rev = plan, kind, tabu_in, tabu_rev


# ----------------------------------------------------------------------------- plan editing
def apply_edits(plan, edits, inserts=()):
    """edits: {index: new batch or None (delete)}; inserts: [(position in old indexing, batch)].
    Unchanged batches keep their identity (needed by evaluate_incremental)."""
    ins = {}
    for pos, b in inserts:
        ins.setdefault(pos, []).append(b)
    out = []
    for k, b in enumerate(plan):
        if k in ins:
            out.extend(ins[k])
        nb = edits.get(k, b)
        if nb:
            out.append(nb)
    if len(plan) in ins:
        out.extend(ins[len(plan)])
    return tuple(out)


def size_of(inst, pairs):
    s = inst["s"]
    return sum(s[j] for j, _ in pairs)


def cells_feasible(inst, pairs):
    cl = {}
    for j, mm in pairs:
        cl.setdefault(mm, []).append(j)
    return all(len(js) == 1 or cell_slack(inst, js, mm) >= -EPS for mm, js in cl.items())


def machine_options(inst, j, pairs, Rk, Ak, exclude=None):
    """Feasible machines for job j joining ``pairs``, ordered by the lexicographic rule (22)."""
    p1 = inst["p1"]
    cl = {}
    for i, mm in pairs:
        cl.setdefault(mm, []).append(i)
    E = {mm: Rk[mm] + sum(p1[i][mm] for i in js) for mm, js in cl.items()}
    opts = []
    for mm in range(inst["m"]):
        if mm == exclude:
            continue
        js = cl.get(mm, []) + [j]
        sl = cell_slack(inst, js, mm)
        if sl < -EPS:
            continue
        e_new = E.get(mm, Rk[mm]) + p1[j][mm]
        other = max((v for x, v in E.items() if x != mm), default=-math.inf)
        th = max(Ak, e_new, other)
        opts.append((th, max(e_new, th - sl), mm))
    opts.sort()
    return opts


def place(inst, j, pairs, Rk, Ak, rng=None, r=1, exclude=None):
    """Machine for j by (22); with r > 1 a random pick among the r best (Eq. 25b)."""
    opts = machine_options(inst, j, pairs, Rk, Ak, exclude)
    if not opts:
        return None
    if r > 1 and rng is not None:
        return rng.choice(opts[:r])[2]
    return opts[0][2]


# ----------------------------------------------------------------------------- elementary moves
def relocate(inst, S, a, ia, b=None, newpos=None, kind="N1"):
    """N1: job at plan[a][ia] to batch b, or to a new singleton batch before old index newpos."""
    plan = S.plan
    src = plan[a]
    j, _ = src[ia]
    rest = src[:ia] + src[ia + 1:]
    if b is not None:
        tgt = plan[b]
        if S.size[b] + inst["s"][j] > inst["Q"]:
            return None
        mm = place(inst, j, tgt, S.Rb[b], S.Ab[b])
        if mm is None:
            return None
        new = apply_edits(plan, {a: rest, b: tgt + ((j, mm),)})
        t_new = S.t[b]
    else:
        mm = place(inst, j, (), S.Rb[newpos], S.Ab[newpos])
        new = apply_edits(plan, {a: rest}, [(newpos, ((j, mm),))])
        t_new = S.Ab[newpos]
    return Cand(new, kind, [("z", j, t_new)], [("z", j, S.t[a])])


def swap(inst, S, a, ia, b, ib, kind="N2"):
    """N2: exchange plan[a][ia] and plan[b][ib]; both re-placed by (22)."""
    plan, s, Q = S.plan, inst["s"], inst["Q"]
    A_, B_ = plan[a], plan[b]
    j, i = A_[ia][0], B_[ib][0]
    if S.size[a] - s[j] + s[i] > Q or S.size[b] - s[i] + s[j] > Q:
        return None
    restA, restB = A_[:ia] + A_[ia + 1:], B_[:ib] + B_[ib + 1:]
    mi = place(inst, i, restA, S.Rb[a], S.Ab[a])
    mj = place(inst, j, restB, S.Rb[b], S.Ab[b])
    if mi is None or mj is None:
        return None
    new = apply_edits(plan, {a: restA + ((i, mi),), b: restB + ((j, mj),)})
    return Cand(new, kind, [("z", i, S.t[a]), ("z", j, S.t[b])], [("z", j, S.t[a]), ("z", i, S.t[b])])


def merge(inst, S, a, b, kind="N3"):
    """N3: merge batches a < b into one at position a; infeasible cells are re-placed by (22)."""
    plan = S.plan
    if S.size[a] + S.size[b] > inst["Q"]:
        return None
    union = plan[a] + plan[b]
    if not cells_feasible(inst, union):
        rebuilt = ()
        for j, _ in sorted(union, key=lambda x: -inst["p2"][x[0]]):
            mm = place(inst, j, rebuilt, S.Rb[a], S.Ab[a])
            if mm is None:
                return None
            rebuilt += ((j, mm),)
        union = rebuilt
    new = apply_edits(plan, {a: union, b: None})
    moved = [j for j, _ in plan[b]]
    return Cand(new, kind, [("z", j, S.t[a]) for j in moved], [("z", j, S.t[b]) for j in moved])


def split(inst, S, k, subset_idx, before=True, kind="N4"):
    """N4: move the pairs at subset_idx of batch k into a new batch placed before/after it."""
    b = S.plan[k]
    sub = tuple(b[i] for i in subset_idx)
    rest = tuple(x for i, x in enumerate(b) if i not in set(subset_idx))
    if not sub or not rest:
        return None
    pos = k if before else k + 1
    new = apply_edits(S.plan, {k: rest}, [(pos, sub)])
    t_new = S.Ab[k] if before else S.A[k]
    return Cand(new, kind, [("z", j, t_new) for j, _ in sub], [("z", j, S.t[k]) for j, _ in sub])


def reposition(inst, S, k, q, kind="N5"):
    """N5: move batch k to position q."""
    if q == k or q < 0 or q >= S.K:
        return None
    b = S.plan[k]
    pos = q if q < k else q + 1
    new = apply_edits(S.plan, {k: None}, [(pos, b)])
    u = min(b, key=lambda x: inst["d"][x[0]])[0]
    return Cand(new, kind, [("z", u, S.t[q])], [("z", u, S.t[k])])


def edd_sort(inst, S, kind="N5edd"):
    order = sorted(range(S.K), key=lambda k: S.D[k])
    if order == list(range(S.K)):
        return None
    return Cand(tuple(S.plan[k] for k in order), kind, [], [])


def machine_change(inst, S, k, idx, m_new=None, kind="N6"):
    """N6: job plan[k][idx] to another machine in the same batch (best by (22) if m_new None)."""
    b = S.plan[k]
    j, m_old = b[idx]
    rest = b[:idx] + b[idx + 1:]
    if m_new is None:
        m_new = place(inst, j, rest, S.Rb[k], S.Ab[k], exclude=m_old)
        if m_new is None:
            return None
    else:
        js = [i for i, mm in rest if mm == m_new] + [j]
        if cell_slack(inst, js, m_new) < -EPS:
            return None
    new = apply_edits(S.plan, {k: rest + ((j, m_new),)})
    return Cand(new, kind, [("m", j, m_new)], [("m", j, m_old)])


def ejection(inst, S, a, ia, b, rng, kind="N7"):
    """N7: job plan[a][ia] enters batch b by ejecting one job of b to a neighbour (or a new
    singleton after b)."""
    plan, s, Q = S.plan, inst["s"], inst["Q"]
    j = plan[a][ia][0]
    tgt = plan[b]
    options = [ib for ib, (i, _) in enumerate(tgt) if S.size[b] - s[i] + s[j] <= Q]
    if not options:
        return None
    ib = rng.choice(options)
    i = tgt[ib][0]
    restB = tgt[:ib] + tgt[ib + 1:]
    mj = place(inst, j, restB, S.Rb[b], S.Ab[b])
    if mj is None:
        return None
    src_rest = plan[a][:ia] + plan[a][ia + 1:]
    edits = {a: src_rest, b: restB + ((j, mj),)}
    for c in (b + 1, b - 1):
        if 0 <= c < S.K and c != a and S.size[c] + s[i] <= Q:
            mi = place(inst, i, plan[c], S.Rb[c], S.Ab[c])
            if mi is not None:
                edits[c] = plan[c] + ((i, mi),)
                new = apply_edits(plan, edits)
                return Cand(new, kind, [("z", j, S.t[b]), ("z", i, S.t[c])],
                            [("z", j, S.t[a]), ("z", i, S.t[b])])
    mi = place(inst, i, (), S.Rb[min(b + 1, S.K)], S.Ab[min(b + 1, S.K)])
    new = apply_edits(plan, edits, [(b + 1, ((i, mi),))])
    return Cand(new, kind, [("z", j, S.t[b]), ("z", i, S.A[b])], [("z", j, S.t[a]), ("z", i, S.t[b])])


def unpin(inst, S, k, mm, rng, kind="N8"):
    """N8: raise the slack of thermal-pull cell (k, mm): move its binding job, or a job processed
    after it, to another machine or to the next batch."""
    b = S.plan[k]
    idx = [i for i, (j, m_) in enumerate(b) if m_ == mm]
    if len(idx) < 2:
        return None
    W, p1, Wp = inst["W"], inst["p1"], inst["Wp"]
    order = sorted(idx, key=lambda i: -Wp[b[i][0]][mm])          # ERD order
    after, best, binding = 0.0, math.inf, None
    for pos in range(len(order) - 1, -1, -1):
        j = b[order[pos]][0]
        if W[j] - after < best:
            best, binding = W[j] - after, pos
        after += p1[j][mm]
    victims = order[binding:]                                     # binding job or a later one
    i = rng.choice(victims)
    if rng.random() < 0.6:
        return machine_change(inst, S, k, i, kind=kind)
    if k + 1 < S.K:
        return relocate(inst, S, k, i, b=k + 1, kind=kind)
    return relocate(inst, S, k, i, newpos=S.K, kind=kind)


# ----------------------------------------------------------------------------- targeting helpers
def dominant(inst, S, k):
    """Index (within the batch) of the dominant job delta_k (Eq. 19) and the second-largest p2."""
    b, p2 = S.plan[k], inst["p2"]
    order = sorted(range(len(b)), key=lambda i: -p2[b[i][0]])
    second = p2[b[order[1]][0]] if len(b) > 1 else 0
    return order[0], second


def urgent(inst, S, k):
    b = S.plan[k]
    return min(range(len(b)), key=lambda i: inst["d"][b[i][0]])


def _c_dom_reloc(inst, S, rng, crit):
    k = rng.choice(sorted(crit[0]))
    ia, _ = dominant(inst, S, k)
    j = S.plan[k][ia][0]
    pj = inst["p2"][j]
    fits = [b for b in range(S.K) if b != k and S.size[b] + inst["s"][j] <= inst["Q"]]
    if not fits:
        return None
    free = [b for b in fits if S.P[b] >= pj]                       # free riders (S2)
    b = rng.choice(free) if free else max(fits, key=lambda x: S.P[x])
    return relocate(inst, S, k, ia, b=b, kind="C-dom")


def _c_dom_swap(inst, S, rng, crit):
    k = rng.choice(sorted(crit[0]))
    if len(S.plan[k]) < 2:
        return None
    ia, second = dominant(inst, S, k)
    pj = inst["p2"][S.plan[k][ia][0]]
    opts = [(b, ib) for b in range(S.K) if b != k and S.P[b] >= pj
            for ib, (i, _) in enumerate(S.plan[b]) if inst["p2"][i] < pj]
    if not opts:
        return None
    b, ib = rng.choice(opts)
    return swap(inst, S, k, ia, b, ib, kind="C-swap")


def _c_merge(inst, S, rng, crit):
    k = rng.choice(sorted(crit[0]))
    pairs = [(a, a + 1) for a in (k - 1, k) if 0 <= a and a + 1 < S.K]
    rng.shuffle(pairs)
    for a, b in pairs:
        c = merge(inst, S, a, b, kind="C-merge")
        if c:
            return c
    return None


def _c_cell(inst, S, rng, crit):
    if not crit[1]:
        return None
    k, mm = rng.choice(sorted(crit[1]))
    idx = [i for i, (j, m_) in enumerate(S.plan[k]) if m_ == mm]
    i = rng.choice(idx)
    if rng.random() < 0.5 and inst["m"] > 1:
        return machine_change(inst, S, k, i, kind="C-cell")
    if len(S.plan[k]) < 2:
        return None
    if k + 1 < S.K:
        return relocate(inst, S, k, i, b=k + 1, kind="C-cell")
    return None


def _c_unpin(inst, S, rng, crit):
    if not crit[2]:
        return _c_cell(inst, S, rng, crit)
    k, mm = rng.choice(sorted(crit[2]))
    return unpin(inst, S, k, mm, rng, kind="C-unpin")


def _c_repos(inst, S, rng, crit):
    k = rng.choice(sorted(crit[0]))
    return reposition(inst, S, k, k + rng.choice((-1, 1)), kind="C-repos")


def _t_urgent(inst, S, rng, critT, ks):
    iu = urgent(inst, S, ks)
    if len(S.plan[ks]) < 2 and ks == 0:
        return None
    j = S.plan[ks][iu][0]
    earlier = [b for b in range(max(0, ks - 3), ks) if S.size[b] + inst["s"][j] <= inst["Q"]]
    if earlier and rng.random() < 0.8:
        return relocate(inst, S, ks, iu, b=rng.choice(earlier), kind="T-urgent")
    if len(S.plan[ks]) < 2:
        return None
    return relocate(inst, S, ks, iu, newpos=ks, kind="T-urgent")


def _t_swap(inst, S, rng, critT, ks):
    if ks == 0:
        return None
    iu = urgent(inst, S, ks)
    du = inst["d"][S.plan[ks][iu][0]]
    opts = [(b, ib) for b in range(max(0, ks - 4), ks) for ib, (i, _) in enumerate(S.plan[b])
            if inst["d"][i] > du]
    if not opts:
        return None
    b, ib = max(opts, key=lambda x: inst["d"][S.plan[x[0]][x[1]][0]] + rng.random())
    return swap(inst, S, ks, iu, b, ib, kind="T-swap")


def _t_repos(inst, S, rng, critT, ks):
    if ks == 0:
        return None
    return reposition(inst, S, ks, max(0, ks - rng.choice((1, 2))), kind="T-repos")


def _t_split(inst, S, rng, critT, ks):
    b = S.plan[ks]
    if len(b) < 2:
        return None
    ds = sorted(inst["d"][j] for j, _ in b)
    med = ds[(len(ds) - 1) // 2]
    sub = [i for i, (j, _) in enumerate(b) if inst["d"][j] <= med]
    return split(inst, S, ks, sub, before=True, kind="T-split")


def _t_path(inst, S, rng, critT, ks):
    gen = rng.choice((_c_dom_reloc, _c_cell, _c_unpin, _c_merge))
    return gen(inst, S, rng, critT)


def _t_edd(inst, S, rng, critT, ks):
    return edd_sort(inst, S, kind="T-edd")


def _r_reloc(inst, S, rng):
    a = rng.randrange(S.K)
    ia = rng.randrange(len(S.plan[a]))
    if rng.random() < 0.15 and len(S.plan[a]) > 1:
        return relocate(inst, S, a, ia, newpos=rng.randrange(S.K + 1), kind="R-reloc")
    b = rng.randrange(S.K)
    if b == a:
        return None
    if S.size[b] + inst["s"][S.plan[a][ia][0]] > inst["Q"] and rng.random() < 0.5:
        return ejection(inst, S, a, ia, b, rng, kind="R-eject")
    return relocate(inst, S, a, ia, b=b, kind="R-reloc")


def _r_swap(inst, S, rng):
    if S.K < 2:
        return None
    a, b = rng.sample(range(S.K), 2)
    return swap(inst, S, a, rng.randrange(len(S.plan[a])), b, rng.randrange(len(S.plan[b])),
                kind="R-swap")


def _r_mach(inst, S, rng):
    if inst["m"] < 2:
        return None
    k = rng.randrange(S.K)
    return machine_change(inst, S, k, rng.randrange(len(S.plan[k])), kind="R-mach")


C_GENS = (_c_dom_reloc, _c_dom_reloc, _c_dom_swap, _c_merge, _c_cell, _c_unpin, _c_repos)
T_GENS = (_t_urgent, _t_urgent, _t_swap, _t_repos, _t_split, _t_path, _t_edd)
R_GENS = (_r_reloc, _r_reloc, _r_swap, _r_mach)


def _one(inst, S, rng, kind, tries=6):
    for _ in range(tries):
        if kind == "C":
            c = rng.choice(C_GENS)(inst, S, rng, S.critical_C())
        elif kind == "T":
            c = rng.choice(T_GENS)(inst, S, rng, S.critical_T(), S.kstar())
        else:
            c = rng.choice(R_GENS)(inst, S, rng)
        if c is not None:
            return c
    return None


def gen_candidates(inst, S, n, pT, rng, eps_r=0.15):
    """Front-directed candidate list (Eqs. 26-27) of up to n distinct feasible candidates."""
    if S.tmax <= EPS:
        pT = 0.0
    if n == 1:
        u = rng.random()
        kinds = ["R" if u < eps_r else ("T" if u < eps_r + (1 - eps_r) * pT else "C")]
    else:
        nT = math.ceil((1 - eps_r) * pT * n)
        nC = math.ceil((1 - eps_r) * n) - nT
        kinds = ["T"] * nT + ["C"] * max(nC, 0)
        kinds += ["R"] * (n - len(kinds))
    out, seen = [], {S.plan}
    for kind in kinds:
        c = _one(inst, S, rng, kind)
        if c is None and kind != "R":
            c = _one(inst, S, rng, "R")
        if c is not None and c.plan not in seen:
            seen.add(c.plan)
            out.append(c)
    return out


def random_move(inst, S, rng):
    return _one(inst, S, rng, "R", tries=20)


def front_pT(archive, f, p_min=0.2):
    """p_T of Eq. (27)."""
    if f[1] <= EPS:
        return 0.0
    rho = archive.c_position(f)
    if rho is None:
        return 0.5
    return p_min + (1 - 2 * p_min) * (1 - rho)
