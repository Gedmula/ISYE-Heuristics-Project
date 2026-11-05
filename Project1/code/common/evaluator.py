"""Batch-plan evaluation (Algorithm_Design.md §2.3, §3, §5.3).

* sweep()                 full TJIT sweep (Eqs. 5-12) with the caches needed for incremental
                          evaluation and critical-path backtracking
* evaluate_incremental()  exact re-sweep from the first changed batch with early stop (Eq. 28)
* critical()              critical path by arc backtracking (Eqs. 18a-18c)

A plan is a tuple of batches; a batch is a tuple of (job, machine) pairs.  Batches are immutable
and shared between plans, so "unchanged" is tested by identity (``is``).
"""
import math

INF = math.inf
EPS = 1e-9


def prepare(inst):
    """Add derived data used by the search (idempotent)."""
    if inst.get("_prepared"):
        return inst
    from common.instances import lower_bounds
    n, m = inst["n"], inst["m"]
    inst["Wp"] = [[inst["W"][j] + inst["p1"][j][mm] for mm in range(m)] for j in range(n)]
    inst["p1min"] = [min(r) for r in inst["p1"]]
    inst["pbar1"] = sum(map(sum, inst["p1"])) / (n * m)
    lb_c, lb_t, _, _ = lower_bounds(inst)
    inst["LB_C"], inst["LB_T"] = lb_c, lb_t
    inst["_prepared"] = True
    return inst


def cell_stats(inst, jobs, mm):
    """(slack sigma (Eq. 6), work, sum of a_j) of a cell processed in ERD order (Eq. 15)."""
    p1, W = inst["p1"], inst["W"]
    if len(jobs) == 1:
        j = jobs[0]
        return W[j], p1[j][mm], 0.0
    Wp = inst["Wp"]
    order = sorted(jobs, key=lambda j: -Wp[j][mm])
    after, slack, asum = 0.0, INF, 0.0
    for j in reversed(order):
        w = W[j] - after
        if w < slack:
            slack = w
        asum += after
        after += p1[j][mm]
    return slack, after, asum


def cell_slack(inst, jobs, mm):
    return cell_stats(inst, jobs, mm)[0]


def plan_feasible(inst, plan):
    """Capacity (2) and cell slack (6) for every batch; every job exactly once."""
    seen = set()
    for b in plan:
        if not b or sum(inst["s"][j] for j, _ in b) > inst["Q"]:
            return False
        cells = {}
        for j, mm in b:
            if j in seen:
                return False
            seen.add(j)
            cells.setdefault(mm, []).append(j)
        if any(cell_slack(inst, js, mm) < -EPS for mm, js in cells.items()):
            return False
    return len(seen) == inst["n"]


class Schedule:
    """Result of a full sweep, with caches."""
    __slots__ = ("plan", "K", "cmax", "tmax", "wait", "f", "feasible", "Rb", "Ab", "t", "A",
                 "late", "P", "D", "size", "barc", "cells", "pre_late", "pre_wait", "suf_late",
                 "suf_wait", "_crit", "_hash")

    def critical_C(self):
        if self._crit is None:
            self._crit = {}
        if "C" not in self._crit:
            self._crit["C"] = critical(self, self.K - 1)
        return self._crit["C"]

    def kstar(self):
        return max(range(self.K), key=lambda k: self.late[k])

    def critical_T(self):
        if self._crit is None:
            self._crit = {}
        if "T" not in self._crit:
            self._crit["T"] = critical(self, self.kstar())
        return self._crit["T"]

    def key(self):
        if self._hash is None:
            self._hash = hash(self.plan)
        return self._hash


def _cells_of(batch):
    cl = {}
    for j, mm in batch:
        lst = cl.get(mm)
        if lst is None:
            cl[mm] = [j]
        else:
            lst.append(j)
    return cl


def sweep(inst, plan):
    """Full TJIT sweep (Eqs. 7-12) with caches."""
    m, p2, d, s = inst["m"], inst["p2"], inst["d"], inst["s"]
    K = len(plan)
    R, A = [0.0] * m, 0.0
    S = Schedule()
    S.plan, S.K = plan, K
    S.Rb, S.Ab = [None] * (K + 1), [0.0] * (K + 1)
    S.t, S.A, S.late = [0.0] * K, [0.0] * K, [0.0] * K
    S.P, S.D, S.size = [0] * K, [0] * K, [0] * K
    S.barc, S.cells = [-1] * K, [None] * K
    waits = [0.0] * K
    last = [-1] * m
    feasible = True
    for k, b in enumerate(plan):
        S.Rb[k], S.Ab[k] = tuple(R), A
        P, D, sz = 0, INF, 0
        for j, _ in b:
            if p2[j] > P:
                P = p2[j]
            if d[j] < D:
                D = d[j]
            sz += s[j]
        info, tk, arc = {}, A, -1
        for mm, js in _cells_of(b).items():
            sl, work, asum = cell_stats(inst, js, mm)
            if sl < -EPS:
                feasible = False
            E = R[mm] + work
            # [E, slack, end, pulled, previous non-empty batch on mm, #jobs, sum a_j]
            info[mm] = [E, sl, 0.0, False, last[mm], len(js), asum]
            if E > tk + EPS:
                tk, arc = E, mm
        ws = 0.0
        for mm, inf in info.items():
            end = tk - inf[1]
            if end > inf[0] + EPS:
                inf[3] = True                       # thermal-pull arc (18a)
            else:
                end = inf[0]
            inf[2] = end
            R[mm] = end
            last[mm] = k
            ws += inf[5] * (tk - end) + inf[6]
        S.t[k], S.barc[k], S.cells[k] = tk, arc, info
        A = tk + P
        S.A[k], S.late[k], S.P[k], S.D[k], S.size[k] = A, A - D, P, D, sz
        waits[k] = ws
    S.Rb[K], S.Ab[K] = tuple(R), A
    S.pre_late, S.pre_wait = [-INF] * (K + 1), [0.0] * (K + 1)
    for k in range(K):
        S.pre_late[k + 1] = max(S.pre_late[k], S.late[k])
        S.pre_wait[k + 1] = S.pre_wait[k] + waits[k]
    S.suf_late, S.suf_wait = [-INF] * (K + 1), [0.0] * (K + 1)
    for k in range(K - 1, -1, -1):
        S.suf_late[k] = max(S.suf_late[k + 1], S.late[k])
        S.suf_wait[k] = S.suf_wait[k + 1] + waits[k]
    S.cmax = A
    S.tmax = max(0.0, S.pre_late[K])
    S.wait = S.pre_wait[K]
    S.f = (round(S.cmax, 6), round(S.tmax, 6))
    S.feasible = feasible
    S._crit, S._hash = None, None
    return S


def _process(inst, b, R, A):
    """One batch of the sweep without caches; updates R in place. Returns (A, late, wait, ok)."""
    p2, d = inst["p2"], inst["d"]
    P, D = 0, INF
    for j, _ in b:
        if p2[j] > P:
            P = p2[j]
        if d[j] < D:
            D = d[j]
    stats, tk, ok = [], A, True
    for mm, js in _cells_of(b).items():
        sl, work, asum = cell_stats(inst, js, mm)
        if sl < -EPS:
            ok = False
        E = R[mm] + work
        stats.append((mm, E, sl, len(js), asum))
        if E > tk:
            tk = E
    ws = 0.0
    for mm, E, sl, cnt, asum in stats:
        end = tk - sl
        if end < E:
            end = E
        R[mm] = end
        ws += cnt * (tk - end) + asum
    A = tk + P
    return A, A - D, ws, ok


def evaluate_incremental(inst, S, plan):
    """Exact objectives of ``plan`` given the cached schedule S of a related plan (Eq. 28).

    Returns (f, wait, feasible)."""
    old, Ko, Kn = S.plan, S.K, len(plan)
    lim = min(Ko, Kn)
    p = 0
    while p < lim and plan[p] is old[p]:
        p += 1
    if p == Kn == Ko:
        return S.f, S.wait, S.feasible
    q = 0
    while q < lim - p and plan[Kn - 1 - q] is old[Ko - 1 - q]:
        q += 1
    dK = Kn - Ko
    R, A = list(S.Rb[p]), S.Ab[p]
    lmax, wsum, ok = S.pre_late[p], S.pre_wait[p], True
    start_suffix = Kn - q
    for k in range(p, Kn):
        if k >= start_suffix:
            ko = k - dK
            if abs(A - S.Ab[ko]) <= EPS and all(abs(a - b) <= EPS for a, b in zip(R, S.Rb[ko])):
                lmax = max(lmax, S.suf_late[ko])
                wsum += S.suf_wait[ko]
                return (round(S.cmax, 6), round(max(0.0, lmax), 6)), wsum, ok
        A, late, ws, okb = _process(inst, plan[k], R, A)
        ok = ok and okb
        if late > lmax:
            lmax = late
        wsum += ws
    return (round(A, 6), round(max(0.0, lmax), 6)), wsum, ok


def critical(S, k_end):
    """Critical path to the completion of batch k_end by arc backtracking (Eq. 18a).

    Returns (Pi_P, Pi_W, Pi_sigma): batches whose P_k, cells whose work, and thermal-pull cells
    lie on the path (Eq. 18b)."""
    PiP, PiW, Pis = {k_end}, set(), set()
    kind, k, mm = "b", k_end, None
    while True:
        if kind == "b":
            arc = S.barc[k]
            if arc == -1:                    # chamber arc: t_k = A_{k-1} = t_{k-1} + P_{k-1}
                if k == 0:
                    break
                k -= 1
                PiP.add(k)
            else:                            # machine arc to cell (k, arc)
                kind, mm = "c", arc
        else:
            PiW.add((k, mm))
            prev = S.cells[k][mm][4]
            if prev < 0:
                break
            if S.cells[prev][mm][3]:         # previous cell ended by a thermal-pull arc
                Pis.add((prev, mm))
                kind, k = "b", prev
            else:                            # processing arc: machine chain continues
                k = prev
    return PiP, PiW, Pis
