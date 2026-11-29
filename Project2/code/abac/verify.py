"""Independent feasibility check of a plan, from first principles.

It does not trust the decoder's slack logic.  It takes the job start / finish times the decoder
produced and checks every constraint of the model directly, then recomputes Cmax and Tmax from those
times:

    1  partition       every job appears in exactly one batch, exactly once
    2  machines        each job is on a valid Stage 1 machine and runs for exactly p_jm
    3  no overlap      jobs on the same Stage 1 machine never overlap; nothing starts before time 0
    4  capacity        sum of job sizes in every batch <= Q
    5  batch ready     a batch starts only after all its jobs have finished Stage 1
    6  chamber         batches run one at a time in plan order, each for max p2 of its jobs
    7  thermal         every job enters the chamber at temperature >= Tmin:
                       T0 * exp(-lambda_j * wait_j) >= Tmin   (checked on temperature, not on W)
    8  objectives      Cmax and Tmax recomputed from the times equal the reported values

    verify_plan(inst, plan, reported=(Cmax, Tmax))  -> list of violation strings ([] = feasible)
"""
import math

from .decoder import decode, job_times

TOL = 1e-6


def verify_plan(inst, plan, reported=None):
    plan = tuple(tuple(tuple(x) for x in b) for b in plan)
    n, m, Q = inst["n"], inst["m"], inst["Q"]
    p1, p2, s, d, lam = inst["p1"], inst["p2"], inst["s"], inst["d"], inst["lam"]
    errs = []

    # 1 partition
    jobs = [j for b in plan for j, _ in b]
    if sorted(jobs) != list(range(n)):
        missing = sorted(set(range(n)) - set(jobs))
        dup = sorted({j for j in jobs if jobs.count(j) > 1})
        errs.append(f"partition: missing {missing[:10]}, duplicated {dup[:10]}")
        return errs
    if any(len(b) == 0 for b in plan):
        errs.append("partition: empty batch")

    # 4 capacity
    for k, b in enumerate(plan):
        load = sum(s[j] for j, _ in b)
        if load > Q:
            errs.append(f"capacity: batch {k + 1} load {load} > Q = {Q}")

    sched = decode(inst, plan)
    times = {r["job"]: r for r in job_times(inst, sched)}

    # 2 machines and processing times
    for k, b in enumerate(plan):
        for j, mm in b:
            if not 0 <= mm < m:
                errs.append(f"machine: job {j + 1} on machine {mm + 1}, only {m} machines")
                continue
            r = times[j]
            if abs((r["c1"] - r["s1"]) - p1[j][mm]) > TOL:
                errs.append(f"machine: job {j + 1} runs {r['c1'] - r['s1']:.3f}, p = {p1[j][mm]}")

    # 3 no overlap on Stage 1 machines, nothing before 0
    by_m = {}
    for r in times.values():
        by_m.setdefault(r["machine"], []).append(r)
    for mm, rs in by_m.items():
        rs.sort(key=lambda r: r["s1"])
        if rs[0]["s1"] < -TOL:
            errs.append(f"no overlap: job {rs[0]['job'] + 1} starts at {rs[0]['s1']:.3f} < 0")
        for a, b in zip(rs, rs[1:]):
            if b["s1"] < a["c1"] - TOL:
                errs.append(f"no overlap: M{mm + 1} runs job {a['job'] + 1} until {a['c1']:.2f} "
                            f"but job {b['job'] + 1} starts at {b['s1']:.2f}")

    # 5 batch ready, 6 chamber, 7 thermal
    prev_end = 0.0
    C = [None] * n
    for k, b in enumerate(plan):
        t, A, P = sched.t[k], sched.A[k], max(p2[j] for j, _ in b)
        if t < prev_end - TOL:
            errs.append(f"chamber: batch {k + 1} starts at {t:.2f} before batch {k} ends at {prev_end:.2f}")
        if abs((A - t) - P) > TOL:
            errs.append(f"chamber: batch {k + 1} lasts {A - t:.2f}, max p2 = {P}")
        for j, _ in b:
            r = times[j]
            if t < r["c1"] - TOL:
                errs.append(f"batch ready: batch {k + 1} starts at {t:.2f} before job {j + 1} ends Stage 1 at {r['c1']:.2f}")
            wait = t - r["c1"]
            temp = inst["T0"] * math.exp(-lam[j] * wait)
            if temp < inst["Tmin"] - 1e-6:
                errs.append(f"thermal: job {j + 1} waits {wait:.3f} and enters at {temp:.2f} < Tmin = {inst['Tmin']}")
            C[j] = A
        prev_end = A

    # 8 objectives recomputed from the times
    cmax = max(C)
    tmax = max(0.0, max(C[j] - d[j] for j in range(n)))
    if reported is not None:
        if abs(reported[0] - cmax) > TOL or abs(reported[1] - tmax) > TOL:
            errs.append(f"objectives: reported ({reported[0]}, {reported[1]}), recomputed ({cmax:.4f}, {tmax:.4f})")
    return errs
