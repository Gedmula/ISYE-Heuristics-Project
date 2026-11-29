"""TJIT decoder (Algorithm_Design.md, Section 4.2): plan -> exact (Cmax, Tmax) with Stage 1 jobs finished just in time.

    cell (k, m): jobs of batch k on machine m, processed in decreasing W_j + p_jm
                 a_j = work after j in the cell,  sigma_km = min_j (W_j - a_j)   (slack; feasible iff >= 0)
    E_km = R_m + work,  t_k = max(A_{k-1}, max_m E_km),  R_m = max(E_km, t_k - sigma_km)
    P_k = max p2,  A_k = t_k + P_k,  Cmax = A_K,  Tmax = max_k (A_k - D_k)^+,  D_k = min d

decode(..., base, kmin) restarts the sweep from the cached state before batch kmin of ``base``
(incremental evaluation).  critical_path() backtracks the arcs of the critical path.
"""
INF = float("inf")


_MEMO = {}                    # id(inst) -> (inst, {(jobs tuple, m): (sigma, work, order)})
MEMO_MAX = 400_000            # entries kept per instance before the memo is cleared


def _memo(inst, which=1):
    hit = _MEMO.get(id(inst))
    if hit is None or hit[0] is not inst:          # id() can be reused once an instance is freed
        if len(_MEMO) > 64:
            _MEMO.clear()
        hit = (inst, {}, {})                       # instance, cell memo, batch memo
        _MEMO[id(inst)] = hit
    return hit[which]


def batch_info(inst, b, bmemo=None):
    """Everything the sweep needs from batch b that does not depend on the state: ([(m, sigma, work), ...] in
    the decoder's machine order, P_b, D_b, all cells feasible).  Cached per batch tuple."""
    bmemo = _memo(inst, 2) if bmemo is None else bmemo
    e = bmemo.get(id(b))                           # cached by identity (the entry keeps the batch alive)
    if e is not None and e[0] is b:
        return e[1]
    p2, d = inst["p2"], inst["d"]
    groups = {}
    for j, m in b:
        groups.setdefault(m, []).append(j)
    cells, ok = [], True
    for m, jobs in groups.items():
        sigma, work, _ = cell_slack(inst, jobs, m)
        if sigma < -1e-9:
            ok = False
        cells.append((m, sigma, work))
    r = (tuple(cells), max(p2[j] for j, _ in b), min(d[j] for j, _ in b), ok)
    if len(bmemo) >= MEMO_MAX:
        bmemo.clear()
    bmemo[id(b)] = (b, r)
    return r


def cell_slack(inst, jobs, m):
    """(sigma, work, order) of a cell.  An empty cell has sigma = +inf and work 0.  ``order`` is a tuple.

    Memoised on the exact job sequence and machine: the decoder and the pruning ask for the same cells over
    and over, and the result depends only on them (the input order matters only through ties in W + p1,
    which the stable sort keeps), so a cached answer is bit-identical to a fresh one."""
    memo = _memo(inst)
    key = (tuple(jobs), m)
    r = memo.get(key)
    if r is None:
        W, p1 = inst["W"], inst["p1"]
        order = tuple(sorted(jobs, key=lambda j: -(W[j] + p1[j][m])))
        a, sigma = 0.0, INF
        for j in reversed(order):
            sigma = min(sigma, W[j] - a)
            a += p1[j][m]
        r = (sigma, a, order)
        if len(memo) >= MEMO_MAX:
            memo.clear()
        memo[key] = r
    return r


class Schedule:
    """Result of one decode.  Per batch k: t[k], P[k], A[k], D[k], mstar[k] (-1 = chamber arc),
    cells[k] = {m: (E, R, sigma, work, pull)}; states[k] = (R tuple, A) before batch k; plate[k] = max
    lateness of batches < k."""
    __slots__ = ("plan", "Cmax", "Tmax", "feasible", "t", "P", "A", "D", "mstar", "cells", "states", "plate")

    def obj(self):
        return (self.Cmax, self.Tmax)


def objectives(inst, plan, base=None, kmin=0):
    """(Cmax, Tmax, feasible) of ``plan`` with exactly the arithmetic of decode(), without building the
    Schedule (no cells, states or per-batch lists).  Used for candidates that are evaluated and then
    dropped; decode() is called only for the plans that are kept."""
    if base is not None and kmin > 0:
        kmin = min(kmin, len(base.t), len(plan))
        R = list(base.states[kmin][0])
        A = base.states[kmin][1]
        late = base.plate[kmin]
        feasible = base.feasible or all(c[2] >= -1e-9 for cc in base.cells[:kmin] for c in cc.values())
    else:
        kmin = 0
        R = [0.0] * inst["m"]
        A = 0.0
        late = -INF
        feasible = True
    bmemo = _memo(inst, 2)
    get = bmemo.get
    for k in range(kmin, len(plan)):
        b = plan[k]
        e = get(id(b))
        info = e[1] if e is not None and e[0] is b else batch_info(inst, b, bmemo)
        cells, P, D, ok = info
        if not ok:
            feasible = False
        tk = A
        for m, sigma, work in cells:
            E = R[m] + work
            if E > tk + 1e-12:
                tk = E
        for m, sigma, work in cells:
            E = R[m] + work                           # R[m] of another machine is not touched yet
            R[m] = tk - sigma if tk - sigma > E + 1e-12 else E
        A = tk + P
        late = max(late, A - D)
    return A, (max(0.0, late) if plan else 0.0), feasible


def decode(inst, plan, base=None, kmin=0):
    m_count, p2, d = inst["m"], inst["p2"], inst["d"]
    s = Schedule()
    s.plan = plan
    if base is not None and kmin > 0:
        kmin = min(kmin, len(base.t), len(plan))
        s.t, s.P, s.A, s.D = base.t[:kmin], base.P[:kmin], base.A[:kmin], base.D[:kmin]
        s.mstar, s.cells = base.mstar[:kmin], base.cells[:kmin]
        s.states, s.plate = base.states[:kmin + 1], base.plate[:kmin + 1]
        R = list(s.states[kmin][0])
        A = s.states[kmin][1]
        late = s.plate[kmin]
        feasible = base.feasible or all(c[2] >= -1e-9 for cc in s.cells for c in cc.values())
    else:
        kmin = 0
        s.t, s.P, s.A, s.D, s.mstar, s.cells = [], [], [], [], [], []
        R = [0.0] * m_count
        A = 0.0
        late = -INF
        s.states, s.plate = [(tuple(R), A)], [late]
        feasible = True
    for k in range(kmin, len(plan)):
        groups = {}
        for j, m in plan[k]:
            groups.setdefault(m, []).append(j)
        tk, mstar, info = A, -1, {}
        for m, jobs in groups.items():
            sigma, work, _ = cell_slack(inst, jobs, m)
            if sigma < -1e-9:
                feasible = False
            E = R[m] + work
            info[m] = (E, sigma, work)
            if E > tk + 1e-12:
                tk, mstar = E, m
        cell_out = {}
        for m, (E, sigma, work) in info.items():
            pull = tk - sigma > E + 1e-12
            Rm = tk - sigma if pull else E
            R[m] = Rm
            cell_out[m] = (E, Rm, sigma, work, pull)
        jobs = [j for j, _ in plan[k]]
        P = max(p2[j] for j in jobs)
        D = min(d[j] for j in jobs)
        A = tk + P
        late = max(late, A - D)
        s.t.append(tk); s.P.append(P); s.A.append(A); s.D.append(D)
        s.mstar.append(mstar); s.cells.append(cell_out)
        s.states.append((tuple(R), A)); s.plate.append(late)
    s.Cmax = A
    s.Tmax = max(0.0, late) if plan else 0.0
    s.feasible = feasible
    return s


def critical_path(sched, k_end=None):
    """Backtrack the arcs that set A_{k_end} (default: the last batch, i.e. Cmax).

    Returns dict with
        Pbatch  batches whose P_k is on the path (A_k = t_k + P_k)
        work    cells whose Stage 1 work is on the path (processing / machine arcs)
        pull    cells that ended by a thermal-pull arc on the path (their -sigma is on the path)
        length  check value: sum P + sum work - sum sigma  (== A_{k_end})
    """
    K = len(sched.t)
    if K == 0:
        return dict(Pbatch=set(), work=set(), pull=set(), length=0.0)
    k = K - 1 if k_end is None else k_end
    Pb, work, pull = set(), set(), set()
    node = ("A", k)
    length = 0.0
    guard = 0
    while node is not None and guard < 10 * K + 10:
        guard += 1
        if node[0] == "A":                         # A_k = t_k + P_k
            k = node[1]
            Pb.add(k)
            length += sched.P[k]
            node = ("t", k)
        elif node[0] == "t":                       # t_k = A_{k-1} (chamber arc) or E_{k,m*} (machine arc)
            k = node[1]
            if sched.mstar[k] == -1:
                node = ("A", k - 1) if k > 0 else None
            else:
                node = ("E", k, sched.mstar[k])
        else:                                      # E_km = R_m(previous non-empty cell) + work_km
            _, k, m = node
            work.add((k, m))
            length += sched.cells[k][m][3]
            kp = next((q for q in range(k - 1, -1, -1) if m in sched.cells[q]), None)
            if kp is None:
                node = None                        # machine was idle from time 0
            else:
                E, R, sigma, w, is_pull = sched.cells[kp][m]
                if is_pull:                        # R = t_kp - sigma: continue at the batch start
                    pull.add((kp, m))
                    length -= sigma
                    node = ("t", kp)
                else:
                    node = ("E", kp, m)
    return dict(Pbatch=Pb, work=work, pull=pull, length=length)


def critical_tardy(inst, sched):
    """(k*, urgent job u) of the batch that sets Tmax; (None, None) when Tmax = 0."""
    if sched.Tmax <= 0:
        return None, None
    lat = [sched.A[k] - sched.D[k] for k in range(len(sched.t))]
    ks = max(range(len(lat)), key=lambda k: lat[k])
    u = min((j for j, _ in sched.plan[ks]), key=lambda j: inst["d"][j])
    return ks, u


def job_times(inst, sched):
    """Per-job timing for Gantt charts: list of dicts (job, batch, machine, s1, c1, t, end, wait, W)."""
    p1, W = inst["p1"], inst["W"]
    out = []
    for k, b in enumerate(sched.plan):
        groups = {}
        for j, m in b:
            groups.setdefault(m, []).append(j)
        for m, jobs in groups.items():
            _, _, order = cell_slack(inst, jobs, m)
            Rm = sched.cells[k][m][1]
            after = 0.0
            for j in reversed(order):
                c1 = Rm - after
                out.append(dict(job=j, batch=k, machine=m, s1=c1 - p1[j][m], c1=c1, t=sched.t[k],
                                end=sched.A[k], wait=sched.t[k] - c1, W=W[j]))
                after += p1[j][m]
    return sorted(out, key=lambda r: (r["machine"], r["s1"]))

