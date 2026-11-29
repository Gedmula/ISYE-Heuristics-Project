"""The ant rebuild of TJIT-ABAC's learned repack: a partial construction guided by the co-batching memory.

An ant rebuilds a window of consecutive batches of a plan, carrying out the TJIT sweep as it goes.

    open a batch    seed job drawn with weight  [tau_seq(j, q)]^alpha [eta_seed(j)]^beta  (q = start-time bucket of
                    A / C_hat); eta_seed = LPT^lambda * (least slack)^(1 - lambda), both divided by (1 + delay / p2bar),
                    where delay is how long the chamber would wait for the seed's stage 1; machine by the machine rule
    fill it         candidates: unscheduled jobs that fit the remaining capacity and are THERMALLY ELIGIBLE (the machine
                    rule finds a machine whose cell keeps slack sigma >= 0).  L0 = candidates that do not delay the batch
                    start, L1 = those that do.  Draw from L0 while it is not empty; then from L1 with probability
                    p_ext, else close.  Weight  [avg_{i in B} tau_batch(i, j)]^alpha [eta_fill(j)]^beta  with
                    eta_fill_C = 1 / (1 + (|p2_j - P| + dt) / p2bar)  and
                    eta_fill_T = 1 / (1 + |d_j - D| / p2bar) / (1 + dt / p2bar)
    close           the exact TJIT sweep step (the decoder's own batch_info and arithmetic), so the finished plan's
                    C_max and T_max equal a full decode exactly

Both layers (C_max, T_max) are combined by the ant's weight lam:  tau = tau_C^lam tau_T^(1-lam), the same for eta (the
repack uses lam = 1, the C_max layer).  Only k_cand candidates per step are scored exactly (the slack test); a cheap
pre-filter keeps the 2 k most promising, using each job's earliest stage-1 finish e0[j] = min_m (R_m + p1[j][m]).
The passes over all unscheduled jobs use numpy arrays; the work on the <= 2 k pre-filtered candidates stays a plain loop
(batches hold a few jobs, and on so few items numpy's cost per call exceeds the work).
"""
import math

import numpy as np

from .decoder import INF, _memo, batch_info, cell_slack
from .plan import make_batch

EPS = 1e-9


class AntResult:
    __slots__ = ("plan", "Cmax", "Tmax", "feasible", "starts", "pruned", "steps", "rebuilt")

    def __init__(self, plan, Cmax, Tmax, feasible, starts, pruned, steps, rebuilt):
        self.plan, self.Cmax, self.Tmax, self.feasible = plan, Cmax, Tmax, feasible
        self.starts, self.pruned, self.steps, self.rebuilt = starts, pruned, steps, rebuilt

    def obj(self):
        return (self.Cmax, self.Tmax)


def _facts(inst):
    f = inst.get("_aco_facts")
    if f is None:
        n, p2 = inst["n"], inst["p2"]
        p2bar = sum(p2) / n
        W = np.array(inst["W"], dtype=float)
        P1 = np.array(inst["p1"], dtype=float)
        f = dict(p2bar=p2bar, p2max=max(p2), P1=P1, P2=np.array(p2, dtype=float), D=np.array(inst["d"], dtype=float),
                 S=np.array(inst["s"], dtype=float), W=W, KEY=W[:, None] + P1)
        inst["_aco_facts"] = f
    return f


def _roulette(rng, items, weights):
    tot = sum(weights)
    if tot <= 0:
        return items[rng.randrange(len(items))]
    x = rng.random() * tot
    for it, w in zip(items, weights):
        x -= w
        if x < 0:
            return it
    return items[-1]


def _first_k(idx, key, k):
    """The k entries of idx with the smallest (key, idx), in that order (as heapq.nsmallest with key (key, j))."""
    return idx[np.lexsort((idx, key))[:k]]


def pick_window(plan, n, rng, shape, lo, hi):
    """(k0, k1): the batches k0 .. k1 - 1 of a donor plan that an ant rebuilds,
    covering at least gamma * n jobs with gamma ~ U(lo, hi).  shape "window": from a random batch forwards (and
    backwards if the plan ends first), as cunning ants copy all but a random segment; "suffix": the last batches."""
    K = len(plan)
    target = max(1, int(round(rng.uniform(lo, hi) * n)))
    if shape == "suffix":
        k0 = k1 = K
        got = 0
    else:
        k0 = k1 = rng.randrange(K)
        got = 0
        while k1 < K and got < target:
            got += len(plan[k1])
            k1 += 1
    while k0 > 0 and got < target:
        k0 -= 1
        got += len(plan[k0])
    return k0, k1


def construct(inst, ph, lam, rng, p, c_hat, donor=None):
    """Build one plan.  ph: Pheromone (a hive's memory); lam: the ant's weight on C_max; c_hat: estimated C_max for
    the time bucket.

    donor = (plan, k0, k1) rebuilds only part of a plan: the donor's batches before k0 are kept (their sweep state is
    replayed exactly), the jobs of batches k0 .. k1 - 1 are rebuilt by the ant rules from that state, and the donor's
    batches from k1 on are appended unchanged (they hold exactly the other jobs)."""
    n, M, Q = inst["n"], inst["m"], inst["Q"]
    p1, p2, d, s, Wl = inst["p1"], inst["p2"], inst["d"], inst["s"], inst["W"]
    f = _facts(inst)
    p2bar, p2max = f["p2bar"], f["p2max"]
    P2, Dv, Sv = f["P2"], f["D"], f["S"]
    alpha, beta, k = p.alpha, p.beta, max(1, p.k_cand)
    k2 = 2 * k
    lc, lt = lam, 1.0 - lam
    log = np.log
    mlog, mexp = math.log, math.exp
    tbC, tbT = ph.batch
    sqC, sqT = ph.seq_read
    nq = ph.nq
    bmemo = _memo(inst, 2)
    seedC = lc * P2 / p2max                                    # the LPT part of the seed pre-filter
    R = [0.0] * M
    A = 0.0
    late = -INF
    feasible = True
    free = np.ones(n, dtype=bool)
    U = set(range(n))                                          # the same jobs as ``free`` (for small loops)
    nfree = n
    plan, starts, steps = [], [], 0

    def close(b):
        """The exact TJIT sweep step for batch b (the decoder's batch_info and arithmetic)."""
        nonlocal A, late, feasible
        e = bmemo.get(id(b))
        info = e[1] if e is not None and e[0] is b else batch_info(inst, b, bmemo)
        bcells, Pb, Db, okb = info
        if not okb:
            feasible = False
        tk = A
        for mm, sig, work in bcells:
            E = R[mm] + work
            if E > tk + 1e-12:
                tk = E
        for mm, sig, work in bcells:
            E = R[mm] + work
            R[mm] = tk - sig if tk - sig > E + 1e-12 else E
        A = tk + Pb
        if A - Db > late:
            late = A - Db
        plan.append(b)
        starts.append(tk)

    tail = ()
    if donor is not None:
        dplan, k0, k1 = donor
        free[:] = False
        U = {j for b in dplan[k0:k1] for j, _ in b}
        free[list(U)] = True
        nfree = len(U)
        for b in dplan[:k0]:
            close(b)
        tail = dplan[k1:]
    rebuilt = nfree
    taus = lc * log(sqC) + lt * log(sqT)                      # start-time term lam log tau_C + (1 - lam) log tau_T

    while nfree:
        # ---------------------------------------------------------------- open a batch: the seed job
        q = min(nq - 1, int(nq * A / c_hat)) if c_hat > 0 else 0
        if nfree > k2:                                         # arrays pay off only over many jobs
            e0 = (np.array(R) + f["P1"]).min(axis=1)            # once per batch
            idx = np.flatnonzero(free)
            key = -((seedC[idx] - lt * np.maximum(0.0, Dv[idx] - A - P2[idx]) / p2bar)
                    - np.maximum(0.0, e0[idx] - A) / p2bar)
            cand = _first_k(idx, key, k2)                      # cheap pre-filter on the seed heuristic
            wait = 1.0 / (1.0 + np.maximum(0.0, e0[cand] - A) / p2bar)  # chamber idle while the seed's stage 1 runs
            eC = P2[cand] / p2max * wait
            eT = wait / (1.0 + np.maximum(0.0, Dv[cand] - (A + P2[cand])) / p2bar)
            tau = taus[cand, q]
            eta = lc * log(eC) + lt * log(eT)
            w = np.exp(alpha * tau + beta * eta).tolist()
            cand = cand.tolist()
        else:
            cand = sorted(U)
            w = []
            tq = taus[:, q].tolist()
            for j in cand:
                r1 = p1[j]
                e0j = R[0] + r1[0]
                for mm in range(1, M):
                    v = R[mm] + r1[mm]
                    if v < e0j:
                        e0j = v
                wait = 1.0 / (1.0 + max(0.0, e0j - A) / p2bar)
                eC = p2[j] / p2max * wait
                eT = wait / (1.0 + max(0.0, d[j] - (A + p2[j])) / p2bar)
                tau = tq[j]
                w.append(mexp(alpha * tau + beta * (lc * mlog(eC) + lt * mlog(eT))))
        seed = _roulette(rng, cand, w)
        best = None
        for mm in range(M):                                    # machine rule for a single-job cell (slack = W >= 0)
            E = R[mm] + p1[seed][mm]
            t_ = A if A > E else E
            key_ = (t_, max(E, t_ - Wl[seed]), mm)
            if best is None or key_ < best:
                best = key_
        that = best[0]
        cells = {best[2]: [seed]}
        load, P, D = s[seed], p2[seed], d[seed]
        members = [seed]
        free[seed] = False
        U.discard(seed)
        nfree -= 1
        slk = [{} for _ in range(M)]                           # per machine: j -> (sigma, E) or False (ineligible),
        #                                                        valid while that machine's cell is unchanged
        SC = tbC[seed].copy()
        ST = tbT[seed].copy()
        steps += 1
        # ---------------------------------------------------------------- fill it
        while nfree:
            if nfree > k2:                                     # arrays pay off only over many jobs
                pre = np.flatnonzero(free & (load + Sv <= Q))
                if len(pre) > k2:                              # cheap pre-filter: no slack test yet
                    e0p = e0[pre]
                    dt = np.where(e0p > that, e0p - that, 0.0)
                    key = lc * (np.abs(P2[pre] - P) + dt) + lt * (np.abs(Dv[pre] - D) + dt)
                    pre = _first_k(pre, key, k2)
                pre = pre.tolist()
            else:
                pre = sorted(j for j in U if load + s[j] <= Q)
            if not pre:
                break
            L0, L1 = [], []
            nb = len(members)
            for j in pre:
                opt = None
                for mm in range(M):                            # machine rule: thermal eligibility and the machine
                    c = slk[mm].get(j)
                    if c is None:                              # first test of j on this cell state
                        js_ = cells.get(mm)
                        sig, work, _ = cell_slack(inst, sorted(js_ + [j]) if js_ else [j], mm)
                        c = slk[mm][j] = (sig, R[mm] + work) if sig >= -EPS else False
                    if c is False:
                        continue
                    sig, E = c
                    t_ = that if that > E else E
                    key_ = (t_, max(E, t_ - sig), mm)
                    if opt is None or key_ < opt:
                        opt = key_
                if opt is None:
                    continue                                   # not thermally eligible in this batch
                dt = opt[0] - that
                (L0 if dt <= EPS else L1).append((j, opt[2], opt[0], dt))
                if len(L0) + len(L1) >= k and L0:
                    break
            if L0:
                pool = L0
            elif L1 and rng.random() < p.p_ext:
                pool = L1
            else:
                break
            wts = []                                           # weights only for the list drawn from
            for j, _, _, dt in pool:
                eC = 1.0 / (1.0 + (abs(p2[j] - P) + dt) / p2bar)
                eT = 1.0 / (1.0 + abs(d[j] - D) / p2bar) / (1.0 + dt / p2bar)
                tau = lc * mlog(SC.item(j) / nb) + lt * mlog(ST.item(j) / nb)
                wts.append(mexp(alpha * tau + beta * (lc * mlog(eC) + lt * mlog(eT))))
            j, mm, t_new, _ = _roulette(rng, pool, wts)
            cj = cells.setdefault(mm, [])
            cj.append(j)
            slk[mm] = {}                                       # this cell changed: its tests are stale
            that = t_new
            load += s[j]
            P = max(P, p2[j])
            D = min(D, d[j])
            members.append(j)
            free[j] = False
            U.discard(j)
            nfree -= 1
            SC += tbC[j]
            ST += tbT[j]
            steps += 1
        # ---------------------------------------------------------------- close: the exact TJIT sweep step
        close(make_batch([(j, mm) for mm, js_ in cells.items() for j in js_]))
    for b in tail:
        close(b)
    return AntResult(tuple(plan), A, (max(0.0, late) if plan else 0.0), feasible, starts, False, steps, rebuilt)
