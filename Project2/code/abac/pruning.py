"""Dominance rules that remove swaps and relocations before they are evaluated.

Rules 1-2 remove infeasible moves.  Rules 3-6 remove moves that provably cannot improve Cmax or Tmax.
A move whose result is weakly dominated by the source can never be accepted by a bee (it neither
dominates the source nor enters the archive, which already holds a point weakly dominating the
source), so rules 3-6 are lossless for the colony's decisions.  tests/test_pruning.py checks this by
brute force.

Why rules 3-5 hold (Algorithm_Design.md, Section 4.6): every term of the TJIT sweep is a lower bound that the new schedule
also satisfies (A_k >= t_k + P_k, t_k >= A_{k-1}, t_k >= E_km, E_km = R_prev + work, R >= t - sigma).
Cmax equals the length of the critical path  sum P_k + sum work_km - sum sigma_km.  If no element of
that path can get smaller, the old path is still a path of the new schedule, so Cmax cannot fall.
An element can only get smaller if
    * P_k of a path batch drops        (its dominant job leaves and nothing as long enters), or
    * a path cell loses a job          (work falls / slack rises; adding jobs only raises work and
                                        lowers slack), or
    * the batch order on the path changes (not possible for swaps / relocations into existing batches).
The same argument on the path to the critical tardy batch k*, plus "D_k* rises" (its urgent job
leaves and the incoming job is due later), covers Tmax.

    Rule 1  capacity            both batches stay within Q
    Rule 2  thermal slack       each moved job has a machine whose receiving cell keeps sigma >= 0
    Rule 3  C-path contact      a changed batch lies on the Cmax critical path
    Rule 4  T-path contact      a changed batch lies on the path to k* (or is k*)
    Rule 5  direction           a path element can actually get smaller (see above)
    Rule 6  symmetry            the two jobs are identical (same s, p2, d, W and Stage 1 times)
"""
from .decoder import cell_slack, critical_path, critical_tardy
from .plan import cells as cells_of, load as load_of


_CACHE = {}                   # id(inst) -> (inst, job signatures, {batch: (cells, load, pmax, dmin)})
BATCH_MAX = 400_000


def _cache(inst):
    hit = _CACHE.get(id(inst))
    if hit is None or hit[0] is not inst:          # id() can be reused once an instance is freed
        if len(_CACHE) > 64:
            _CACHE.clear()
        sig = [(inst["s"][j], inst["p2"][j], inst["d"][j], round(inst["W"][j], 9), tuple(inst["p1"][j]))
               for j in range(inst["n"])]
        hit = (inst, sig, {})
        _CACHE[id(inst)] = hit
    return hit


def _batch_facts(inst, b, memo):
    e = memo.get(id(b))                            # cached by identity (the entry keeps the batch alive)
    if e is not None and e[0] is b:
        return e[1]
    p2, d = inst["p2"], inst["d"]
    js = [j for j, _ in b]
    jm = max(js, key=lambda j: p2[j])
    jd = min(js, key=lambda j: d[j])
    r = (cells_of(b), load_of(inst, b),
         (p2[jm], jm, max([p2[j] for j in js if j != jm], default=-1)),
         (d[jd], jd, min([d[j] for j in js if j != jd], default=float("inf"))))
    if len(memo) >= BATCH_MAX:
        memo.clear()
    memo[id(b)] = (b, r)
    return r


class PlanView:
    """Everything the rules need about one source plan, computed once per source.  The per-batch facts
    (cells, load, max p2, min d) and the job signatures are cached per instance; they are read-only."""

    def __init__(self, inst, sched):
        self.inst, self.sched, self.plan = inst, sched, sched.plan
        _, self.sig, memo = _cache(inst)
        self.pos = {}
        self.cellsets, self.loads = [], []
        self.pmax = []      # (max p2, argmax job, max over the others)
        self.dmin = []      # (min d, argmin job, min over the others)
        for k, b in enumerate(self.plan):
            for j, m in b:
                self.pos[j] = (k, m)
            cl, ld, pm, dm = _batch_facts(inst, b, memo)
            self.cellsets.append(cl)
            self.loads.append(ld)
            self.pmax.append(pm)
            self.dmin.append(dm)
        self.pc = critical_path(sched)
        self.ks, self.u = critical_tardy(inst, sched)
        self.pt = critical_path(sched, self.ks) if self.ks is not None else None

    # --- path helpers -------------------------------------------------------------------------
    def relevant_jobs(self, objective):
        """Jobs whose leaving could shorten the chosen path (seeds for sampling).  Cached per view and objective
        The list depends only on the source's schedule."""
        cache = self.__dict__.setdefault("_relevant", {})
        r = cache.get(objective)
        if r is None:
            r = cache[objective] = self._relevant_jobs(objective)
        return r

    def _relevant_jobs(self, objective):
        path = self.pc if objective == "C" else self.pt
        if path is None:
            return []
        out = {self.pmax[k][1] for k in path["Pbatch"]}
        for k, m in path["work"] | path["pull"]:
            out.update(self.cellsets[k].get(m, []))
        if objective == "T" and self.u is not None:
            out.add(self.u)
        return list(out)

    def rest_max(self, k, leaving):
        mx, arg, other = self.pmax[k]
        return other if leaving == arg else mx

    def rest_min(self, k, leaving):
        mn, arg, other = self.dmin[k]
        return other if leaving == arg else mn

    # --- rule 5 -----------------------------------------------------------------------------------
    def can_shorten(self, path, changes):
        """changes: list of (batch k, leaving job or None, its machine, incoming job or None)."""
        if path is None:
            return False
        p2 = self.inst["p2"]
        for k, x, mx, y in changes:
            if x is None:
                continue                             # pure addition: never shortens anything
            if k in path["Pbatch"]:
                newP = max(self.rest_max(k, x), p2[y] if y is not None else -1)
                if newP < self.sched.P[k]:
                    return True
            if (k, mx) in path["work"] or (k, mx) in path["pull"]:
                return True
        return False

    def c_potential(self, changes):
        return self.can_shorten(self.pc, changes)

    def t_potential(self, changes):
        if self.ks is None:
            return False
        if self.can_shorten(self.pt, changes):
            return True
        d = self.inst["d"]
        for k, x, mx, y in changes:
            if k == self.ks and x is not None:
                newD = min(self.rest_min(k, x), d[y] if y is not None else float("inf"))
                if newD > self.sched.D[k]:
                    return True
        return False

    # --- rule 2 / machine rule -------------------------------------------------------------
    def best_machine(self, k, j, leave=None, rng=None, topr=1):
        """Best feasible machine for job j entering batch k (job ``leave`` leaving it), or None.
        Lexicographic: first do not delay the batch start, then free the machine early."""
        inst, sched = self.inst, self.sched
        p1 = inst["p1"]
        R, Aprev = sched.states[k]
        groups = {m: [x for x in js if x != leave] for m, js in self.cellsets[k].items()}
        Ecur = {m: R[m] + sum(p1[x][m] for x in js) for m, js in groups.items() if js}
        options = []
        for m in range(inst["m"]):
            sigma, work, _ = cell_slack(inst, groups.get(m, []) + [j], m)
            if sigma < -1e-9:
                continue
            E = R[m] + work
            t_hat = max([Aprev, E] + [e for mm, e in Ecur.items() if mm != m])
            options.append((t_hat, max(E, t_hat - sigma), m))
        if not options:
            return None
        options.sort()
        if rng is not None and topr > 1:
            return rng.choice(options[:topr])[2]
        return options[0][2]

    def identical(self, i, j):
        return self.sig[i] == self.sig[j]


# ---------------------------------------------------------------------------------------------------
def swap_changes(view, i, j):
    a, mi = view.pos[i]
    b, mj = view.pos[j]
    return [(a, i, mi, j), (b, j, mj, i)]


def check_swap(view, i, j, pruning=True, objective=None, rng=None):
    """Return a swap candidate dict if it passes the rules, else None.
    objective: 'C', 'T' or None (either may improve)."""
    inst = view.inst
    a, mi = view.pos[i]
    b, mj = view.pos[j]
    if a == b:
        return None
    s, Q = inst["s"], inst["Q"]
    if view.loads[a] - s[i] + s[j] > Q or view.loads[b] - s[j] + s[i] > Q:          # rule 1
        return None
    if pruning:
        if view.identical(i, j):                                                    # rule 6
            return None
        ch = swap_changes(view, i, j)
        c_ok = objective in (None, "C") and view.c_potential(ch)
        t_ok = objective in (None, "T") and view.t_potential(ch)
        if not (c_ok or t_ok):                                                      # rules 3-5
            return None
    mj_new = view.best_machine(a, j, leave=i, rng=rng, topr=1 if rng is None else 2)  # rule 2
    if mj_new is None:
        return None
    mi_new = view.best_machine(b, i, leave=j, rng=rng, topr=1 if rng is None else 2)
    if mi_new is None:
        return None
    return dict(kind="swap", i=i, j=j, a=a, b=b, mi=mi_new, mj=mj_new, kmin=min(a, b))


def check_relocate(view, j, b, pruning=True, objective=None, rng=None):
    """Move job j into existing batch b."""
    inst = view.inst
    a, mj = view.pos[j]
    if a == b:
        return None
    if view.loads[b] + inst["s"][j] > inst["Q"]:                                    # rule 1
        return None
    empties = len(view.plan[a]) == 1
    if pruning and not empties:                     # emptying a batch changes the order: always kept
        ch = [(a, j, mj, None), (b, None, None, j)]
        c_ok = objective in (None, "C") and view.c_potential(ch)
        t_ok = objective in (None, "T") and view.t_potential(ch)
        if not (c_ok or t_ok):                                                      # rules 3-5
            return None
    m_new = view.best_machine(b, j, rng=rng, topr=1 if rng is None else 2)          # rule 2
    if m_new is None:
        return None
    return dict(kind="relocate", j=j, a=a, b=b, m=m_new, kmin=min(a, b))


# ---------------------------------------------------------------------------------------------------


def sample_swaps(view, objective, want, rng, pruning=True, tries=80):
    """Up to ``want`` distinct swap candidates aimed at objective 'C' / 'T' / 'R'."""
    n = view.inst["n"]
    out, seen = [], set()
    targeted = pruning and objective in ("C", "T")
    seeds = view.relevant_jobs(objective) if targeted else []
    if targeted and not seeds:
        return out
    for _ in range(tries):
        if len(out) >= want:
            break
        i = rng.choice(seeds) if targeted else rng.randrange(n)
        j = rng.randrange(n)
        key = (min(i, j), max(i, j))
        if i == j or key in seen:
            continue
        seen.add(key)
        cand = check_swap(view, i, j, pruning=pruning,
                          objective=objective if targeted else None, rng=rng)
        if cand:
            cand["objective"] = objective
            out.append(cand)
    return out


def sample_relocations(view, objective, want, rng, pruning=True, tries=60):
    n, K = view.inst["n"], len(view.plan)
    out, seen = [], set()
    targeted = pruning and objective in ("C", "T")
    seeds = view.relevant_jobs(objective) if targeted else []
    if targeted and not seeds:
        return out
    for _ in range(tries):
        if len(out) >= want or K < 2:
            break
        j = rng.choice(seeds) if targeted else rng.randrange(n)
        b = rng.randrange(K)
        if (j, b) in seen:
            continue
        seen.add((j, b))
        cand = check_relocate(view, j, b, pruning=pruning,
                              objective=objective if targeted else None, rng=rng)
        if cand:
            cand["objective"] = objective
            out.append(cand)
    return out
