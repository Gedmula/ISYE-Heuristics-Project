"""Detailed schedule of a batch plan (Eqs. 7-11) and choice of representative front solutions."""
import math

from common.evaluator import cell_stats, prepare


def detail(inst, plan):
    """Per-job and per-batch timing of a plan under TJIT.

    jobs:    job, machine, batch, S1, C1, wait, W, T_entry, batch_start, P_batch, C, d, tardiness
    batches: batch, start, P, end, size, Q, D, lateness, jobs, machines"""
    prepare(inst)
    m, p1, p2, s, d, W, Wp = inst["m"], inst["p1"], inst["p2"], inst["s"], inst["d"], inst["W"], inst["Wp"]
    T0, Tmin, lam = inst["T0"], inst["Tmin"], inst["lam"]
    R, A = [0.0] * m, 0.0
    jobs, batches = [], []
    for k, b in enumerate(plan):
        cells = {}
        for j, mm in b:
            cells.setdefault(mm, []).append(j)
        E, sig, order = {}, {}, {}
        for mm, js in cells.items():
            sl, work, _ = cell_stats(inst, js, mm)
            E[mm], sig[mm] = R[mm] + work, sl
            order[mm] = sorted(js, key=lambda j: -Wp[j][mm])
        t = max([A] + list(E.values()))
        P = max(p2[j] for j, _ in b)
        for mm, js in order.items():
            end = max(E[mm], t - sig[mm])
            c = end
            for j in reversed(js):
                wait = t - c
                jobs.append(dict(job=j, machine=mm, batch=k, S1=c - p1[j][mm], C1=c, wait=wait,
                                 W=W[j], T_entry=T0 * math.exp(-lam[j] * wait), batch_start=t,
                                 P_batch=P, C=t + P, d=d[j], tardiness=max(0.0, t + P - d[j])))
                c -= p1[j][mm]
            R[mm] = end
        D = min(d[j] for j, _ in b)
        batches.append(dict(batch=k, start=t, P=P, end=t + P, size=sum(s[j] for j, _ in b),
                            Q=inst["Q"], D=D, lateness=t + P - D,
                            jobs=[j for j, _ in b], machines=[mm for _, mm in b]))
        A = t + P
    jobs.sort(key=lambda r: r["job"])
    cmax = A
    tmax = max(r["tardiness"] for r in jobs)
    return dict(jobs=jobs, batches=batches, cmax=cmax, tmax=tmax, Tmin=Tmin)


def representatives(entries):
    """Archive entries [f, wait, plan] -> {'min_Cmax': e, 'knee': e, 'min_Tmax': e}.
    The knee is the point closest to the ideal point after normalising the front (as in MID)."""
    if not entries:
        return {}
    ents = sorted(entries, key=lambda e: e[0])
    c0, c1 = ents[0][0][0], ents[-1][0][0]
    t0, t1 = ents[-1][0][1], ents[0][0][1]
    rc, rt = max(c1 - c0, 1e-9), max(t1 - t0, 1e-9)
    knee = min(ents, key=lambda e: math.hypot((e[0][0] - c0) / rc, (e[0][1] - t0) / rt))
    return {"min_Cmax": ents[0], "knee": knee, "min_Tmax": ents[-1]}


def write_assignment_csv(det, path):
    import csv
    keys = ["job", "machine", "batch", "S1", "C1", "wait", "W", "T_entry", "batch_start", "P_batch",
            "C", "d", "tardiness"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in det["jobs"]:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
