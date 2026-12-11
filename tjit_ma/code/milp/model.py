"""MILP of the thermally constrained two-stage problem with batch-synchronous Stage 1 sequencing
(the problem the metaheuristics solve exactly, Algorithm_Design.md §2).

Objective  min  wc*C_max + wt*T_max  (set_objective); bounds on C_max and T_max (set_bounds) turn
it into the epsilon-constraint subproblems that milp/run.py uses to trace the Pareto front.

Decision variables (batches are positions k = 1..K, K = n, empty ones allowed at the end)
    z[j,m,k]  1 if job j is processed on machine m in batch k          (binary; the only integers)
    u[k]      1 if batch k is non-empty (symmetry breaking)
    t[k], P[k], A[k]   start, chamber time and end of batch k;  A[k] = t[k] + P[k]
    R[k,m]    time machine m is released after its batch-k cell
    cmax, tmax

Why no job-order binaries.  Inside a cell the best Stage 1 order is the earliest-release order,
decreasing W_j + p_jm (Algorithm_Design.md P3).  That order is a function of the data only, so the
work processed after job j in its cell is  a_j = sum_{i in after(j,m)} p_im z[i,m,k]  -- linear in z.
The cell slack condition  a_j <= W_j  and the thermal pull  R[k,m] >= t[k] - W_j + a_j  then follow
from the TJIT recursion (8)-(10) written as lower bounds.  Because the objective is non-decreasing in
every time, the model's optimum equals the minimum, over batch plans, of the TJIT value.

Constraints
    (1) sum_{m,k} z[j,m,k] = 1                                   every job once
    (2) sum_{j,m} s_j z[j,m,k] <= Q                              capacity
    (3) R[k,m] >= R[k-1,m] + sum_j p_jm z[j,m,k]                 machine m works through its cell
    (4) t[k]  >= R[k-1,m] + sum_j p_jm z[j,m,k],  t[k] >= A[k-1] batch starts when the cells are done
    (5) R[k,m] <= t[k]                                           Stage 1 ends before the batch starts
    (6) a_j <= W_j  if z[j,m,k] = 1                              thermal feasibility of the cell
    (7) R[k,m] >= t[k] - W_j + a_j  if z[j,m,k] = 1              finish just in time (thermal pull)
    (8) P[k] >= p2_j * sum_m z[j,m,k],   Q P[k] >= sum s_j p2_j z  chamber time (max and area bound)
    (9) cmax >= A[K];   tmax >= A[k] - d_j  if job j is in batch k
Valid inequalities: cmax >= LB_C, tmax >= LB_T, and (when an incumbent is known) cmax/tmax cut-offs
that remove no solution at least as good as the incumbent.

The model covers plans in which every machine finishes its batch-k jobs before starting any
batch-(k+1) job.  Over unrestricted Stage 1 sequencing this loses nothing in all 34 cases checked
in Algorithm_Design.md §2.5; it is not proven in general."""
import math
import time

import highspy

BIN, CONT = highspy.HighsVarType.kInteger, highspy.HighsVarType.kContinuous
INF = highspy.kHighsInf


def erd_after(inst):
    """after[m][j]: jobs processed after j in the earliest-release order of machine m (decreasing
    W_j + p_jm; ties do not change the cell slack)."""
    n, W, p1 = inst["n"], inst["W"], inst["p1"]
    out = []
    for m in range(inst["m"]):
        order = sorted(range(n), key=lambda j: (-(W[j] + p1[j][m]), j))
        out.append({j: order[r + 1:] for r, j in enumerate(order)})
    return out


def horizon(inst):
    """Valid upper bound on every time: C_max of any plan's TJIT timing is at most
    sum_j (max_m p_jm + p2_j)  (each batch adds at most its longest cell plus its chamber time)."""
    return sum(max(inst["p1"][j]) + inst["p2"][j] for j in range(inst["n"]))


class Model:
    """The MILP of one instance; the objective starts as alpha*C_max + (1-alpha)*T_max."""

    def __init__(self, inst, alpha=1.0, incumbent=None):
        """incumbent: weighted objective value of a known solution; used for valid cut-offs."""
        self.inst, self.alpha = inst, alpha
        n, m = inst["n"], inst["m"]
        p1, p2, s, Q, W, d = inst["p1"], inst["p2"], inst["s"], inst["Q"], inst["W"], inst["d"]
        K = n
        self.K = K
        beta = 1.0 - alpha
        lb_c, lb_t = inst["LB_C"], inst["LB_T"]
        H = horizon(inst)
        cmax_ub, tmax_ub = H, INF
        if incumbent is not None:
            eps = 1e-6 * max(1.0, abs(incumbent))
            if alpha > 0:                                  # alpha*C + beta*T <= incumbent, T >= LB_T
                cmax_ub = min(cmax_ub, (incumbent + eps - beta * lb_t) / alpha)
            if beta > 0:
                tmax_ub = (incumbent + eps - alpha * lb_c) / beta
        self.H, self.cmax_ub, self.tmax_ub = H, cmax_ub, tmax_ub
        self.cmax_lb, self.tmax_lb = lb_c, max(lb_t, 0.0)
        Hk = min(H, cmax_ub)                               # horizon of every time variable
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        self.h = h
        after = erd_after(inst)
        A_sum = [{j: sum(p1[i][mm] for i in after[mm][j]) for j in range(n)} for mm in range(m)]

        var = h.addVariable
        z = {(j, mm, k): var(lb=0, ub=1, type=BIN) for j in range(n) for mm in range(m) for k in range(K)}
        u = [var(lb=0, ub=1) for _ in range(K)]
        t = [var(lb=0, ub=Hk) for _ in range(K)]
        P = [var(lb=0, ub=Hk) for _ in range(K)]
        A = [var(lb=0, ub=Hk) for _ in range(K)]
        R = {(k, mm): var(lb=0, ub=Hk) for k in range(K) for mm in range(m)}
        cmax = var(lb=self.cmax_lb, ub=cmax_ub)
        tmax = var(lb=self.tmax_lb, ub=tmax_ub)
        self.z, self.u, self.t, self.P, self.A, self.R, self.cmax, self.tmax = z, u, t, P, A, R, cmax, tmax
        add = h.addConstr

        def y(j, k):
            return sum(z[j, mm, k] for mm in range(m))

        for j in range(n):
            add(sum(z[j, mm, k] for mm in range(m) for k in range(K)) == 1)                        # (1)
        for k in range(K):
            add(sum(s[j] * z[j, mm, k] for j in range(n) for mm in range(m)) <= Q)                 # (2)
            for j in range(n):
                add(y(j, k) <= u[k])                                                               # u marks used batches
            add(u[k] <= sum(z[j, mm, k] for j in range(n) for mm in range(m)))
            if k:
                add(u[k] <= u[k - 1])                                                              # used batches first
            add(A[k] == t[k] + P[k])
            add(t[k] >= (A[k - 1] if k else 0))                                                    # (4)
            add(Q * P[k] >= sum(s[j] * p2[j] * z[j, mm, k] for j in range(n) for mm in range(m)))  # (8) area
            for j in range(n):
                add(P[k] >= p2[j] * y(j, k))                                                       # (8) max
            for mm in range(m):
                prev = R[k - 1, mm] if k else 0
                work = sum(p1[j][mm] * z[j, mm, k] for j in range(n))
                add(R[k, mm] >= prev + work)                                                       # (3)
                add(t[k] >= prev + work)                                                           # (4)
                add(R[k, mm] <= t[k])                                                              # (5)
                for j in range(n):
                    a_j = sum(p1[i][mm] * z[i, mm, k] for i in after[mm][j])
                    if A_sum[mm][j] > W[j]:                                                        # (6) otherwise always true
                        add(a_j - (A_sum[mm][j] - W[j]) * (1 - z[j, mm, k]) <= W[j])
                    add(R[k, mm] >= t[k] - W[j] + a_j - (Hk + A_sum[mm][j]) * (1 - z[j, mm, k]))   # (7)
            for j in range(n):
                big = max(Hk - d[j], 0.0)
                add(tmax >= A[k] - d[j] - big * (1 - y(j, k)))                                     # (9)
        add(cmax >= A[K - 1])
        self.set_objective(alpha, beta)

    # ------------------------------------------------------------------ objective and bounds
    def set_objective(self, wc, wt):
        """minimize wc*C_max + wt*T_max (no solve; Highs.minimize() would also solve)."""
        self.h.changeObjectiveSense(highspy.ObjSense.kMinimize)
        self.h.changeColCost(self.cmax.index, float(wc))
        self.h.changeColCost(self.tmax.index, float(wt))

    def set_bounds(self, cmax_ub=None, tmax_ub=None):
        """Upper bounds C_max <= cmax_ub, T_max <= tmax_ub (None = the model's own bound)."""
        cu = self.cmax_ub if cmax_ub is None else min(cmax_ub, self.cmax_ub)
        tu = self.tmax_ub if tmax_ub is None else min(tmax_ub, self.tmax_ub)
        self.h.changeColBounds(self.cmax.index, self.cmax_lb, max(cu, self.cmax_lb))
        self.h.changeColBounds(self.tmax.index, self.tmax_lb, max(tu, self.tmax_lb))

    # ------------------------------------------------------------------ warm start
    def start_values(self, plan):
        """Variable values of the TJIT schedule of ``plan`` (a feasible solution of the model)."""
        from common.evaluator import sweep
        inst, K, m = self.inst, self.K, self.inst["m"]
        S = sweep(inst, plan)
        vals = {}

        def put(v, x):
            vals[v.index] = float(x)
        for var in self.z.values():
            put(var, 0)
        for k, b in enumerate(plan):
            for j, mm in b:
                put(self.z[j, mm, k], 1)
        for k in range(K):
            used = k < S.K
            put(self.u[k], 1 if used else 0)
            put(self.t[k], S.t[k] if used else S.cmax)
            put(self.P[k], S.P[k] if used else 0)
            put(self.A[k], S.A[k] if used else S.cmax)
            Rk = S.Rb[min(k + 1, S.K)]
            for mm in range(m):
                put(self.R[k, mm], Rk[mm])
        put(self.cmax, S.cmax)
        put(self.tmax, S.tmax)
        return vals

    def set_start(self, plan):
        vals = self.start_values(plan)
        sol = highspy.HighsSolution()
        sol.col_value = [vals.get(i, 0.0) for i in range(self.h.getNumCol())]
        sol.value_valid = True
        self.h.setSolution(sol)

    # ------------------------------------------------------------------ solve
    def solve(self, time_limit, rel_gap=1e-4, threads=1, log_file=None, seed=0, abs_gap=1e-6):
        h = self.h
        h.setOptionValue("time_limit", float(time_limit))
        h.setOptionValue("mip_rel_gap", float(rel_gap))
        h.setOptionValue("mip_abs_gap", float(abs_gap))
        h.setOptionValue("threads", int(threads))
        h.setOptionValue("random_seed", int(seed))
        if log_file:
            h.setOptionValue("log_file", log_file)
        t0 = time.perf_counter()
        h.run()
        secs = time.perf_counter() - t0
        info, sol = h.getInfo(), h.getSolution()
        status = h.modelStatusToString(h.getModelStatus())
        has = info.primal_solution_status == 2
        out = dict(status=status, seconds=round(secs, 2), nodes=int(info.mip_node_count),
                   bound=info.mip_dual_bound, has_solution=bool(has))
        if has:
            val = list(sol.col_value)
            out["objective"] = info.objective_function_value
            out["gap"] = info.mip_gap
            out["plan"] = self.extract_plan(val)
        return out

    def extract_plan(self, val):
        plan = []
        for k in range(self.K):
            b = tuple((j, mm) for j in range(self.inst["n"]) for mm in range(self.inst["m"])
                      if val[self.z[j, mm, k].index] > 0.5)
            if b:
                plan.append(b)
        return tuple(plan)
