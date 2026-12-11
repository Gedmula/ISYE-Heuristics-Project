"""Instance generator, diagnostics and I/O for the thermally constrained two-stage HFS.

Usage (from code/):  python -m common.instances    # writes calibration + provisional holdout sets
"""
import csv
import hashlib
import json
import math
import os
import random

from common.tjit import cell_slack, decode

T0, TMIN = 120.0, 70.0
LN_RATIO = math.log(T0 / TMIN)
P1_RANGE = (2, 8)          # Stage 1 times, integer, independent per (job, machine): unrelated machines
P2_RANGE = (3, 8)          # Stage 2 (chamber) times, integer
MEAN_P1 = sum(P1_RANGE) / 2

# Thermal scenarios are defined by kappa = W / mean(p1), then converted to cooling rates
# lambda = ln(T0/Tmin) / W.  Sampling lambda uniformly keeps the physical parameter primary.
THERMAL_KAPPA = {"loose": (2.0, 4.0), "moderate": (1.0, 2.0), "tight": (0.4, 1.0)}
SIZE_CLASSES = {"Q4": (4, (1, 2)), "Q8": (8, (1, 4))}   # capacity Q, job-size range


def lambda_range(thermal):
    lo, hi = THERMAL_KAPPA[thermal]
    return LN_RATIO / (hi * MEAN_P1), LN_RATIO / (lo * MEAN_P1)


def greedy_plan(inst, order):
    """Next-fit thermal greedy (STBC with gamma = infinity): add the next job to the open batch on
    its best feasible machine (Eq. 22) if capacity allows, otherwise open a new batch."""
    m, Q = inst["m"], inst["Q"]
    R, A = [0.0] * m, 0.0
    plan, batch, cells, size = [], [], {}, 0

    def close():
        nonlocal R, A
        E, sl = {}, {}
        for mach, jobs in cells.items():
            sl[mach], _ = cell_slack(jobs, mach, inst)
            E[mach] = R[mach] + sum(inst["p1"][j][mach] for j in jobs)
        t = max([A] + list(E.values()))
        for mach in cells:
            R[mach] = max(E[mach], t - sl[mach])
        A = t + max(inst["p2"][j] for j, _ in batch)

    for j in order:
        choice = None
        if size + inst["s"][j] <= Q:
            best = None
            for mach in range(m):
                jobs = cells.get(mach, []) + [j]
                if cell_slack(jobs, mach, inst)[0] < 0:
                    continue
                e = R[mach] + sum(inst["p1"][i][mach] for i in jobs)
                if best is None or e < best:
                    best, choice = e, mach
        if choice is None:
            if batch:
                close()
                plan.append(batch)
            batch, cells, size = [], {}, 0
            choice = min(range(m), key=lambda mm: R[mm] + inst["p1"][j][mm])
        batch.append((j, choice))
        cells.setdefault(choice, []).append(j)
        size += inst["s"][j]
    close()
    plan.append(batch)
    return plan


def lower_bounds(inst):
    n, m, Q = inst["n"], inst["m"], inst["Q"]
    p1min = [min(r) for r in inst["p1"]]
    # Stage 2: fractional LPT filling of capacity Q (batch time = longest job in each chunk)
    jobs = sorted(range(n), key=lambda j: -inst["p2"][j])
    chamber, filled, chunk_open = 0.0, 0.0, False
    for j in jobs:
        rem = inst["s"][j]
        while rem > 1e-12:
            if not chunk_open:
                chamber += inst["p2"][j]
                chunk_open, filled = True, 0.0
            take = min(rem, Q - filled)
            filled += take
            rem -= take
            if filled >= Q - 1e-12:
                chunk_open = False
    lb2 = min(p1min) + chamber
    lb1 = sum(p1min) / m + min(inst["p2"])
    lb_single = max(p1min[j] + inst["p2"][j] for j in range(n))
    lb_c = max(lb1, lb2, lb_single)
    lb_t = max(max(0.0, p1min[j] + inst["p2"][j] - inst["d"][j]) for j in range(n))
    return lb_c, lb_t, lb1, lb2


def generate(name, n, m, thermal, size_class, TF, RDD, seed):
    rng = random.Random(seed)
    Q, (smin, smax) = SIZE_CLASSES[size_class]
    lam_lo, lam_hi = lambda_range(thermal)
    p1 = [[rng.randint(*P1_RANGE) for _ in range(m)] for _ in range(n)]
    p2 = [rng.randint(*P2_RANGE) for _ in range(n)]
    s = [rng.randint(smin, smax) for _ in range(n)]
    lam = [round(rng.uniform(lam_lo, lam_hi), 4) for _ in range(n)]
    W = [LN_RATIO / l for l in lam]
    inst = dict(name=name, n=n, m=m, Q=Q, T0=T0, Tmin=TMIN, p1=p1, p2=p2, s=s, lam=lam, W=W,
                d=[0] * n)
    # Due dates (Potts & Van Wassenhove style): L = makespan of the LPT next-fit greedy plan
    L = decode(greedy_plan(inst, sorted(range(n), key=lambda j: -p2[j])), inst)["cmax"]
    lo, hi = L * (1 - TF - RDD / 2), L * (1 - TF + RDD / 2)
    d = []
    for j in range(n):
        dj = round(rng.uniform(lo, hi))
        d.append(max(dj, min(p1[j]) + p2[j]))       # each job individually able to be on time
    inst["d"] = d
    inst["meta"] = dict(thermal=thermal, size_class=size_class, TF=TF, RDD=RDD, seed=seed,
                        L_due=L, lambda_range=[round(lam_lo, 4), round(lam_hi, 4)])
    inst["fingerprint"] = fingerprint(inst)
    return inst


def fingerprint(inst):
    keys = ["n", "m", "Q", "T0", "Tmin", "p1", "p2", "s", "lam", "d"]
    blob = json.dumps({k: inst[k] for k in keys}, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def diagnostics(inst):
    n, m = inst["n"], inst["m"]
    lb_c, lb_t, lb1, lb2 = lower_bounds(inst)
    views = {
        "EDD": sorted(range(n), key=lambda j: inst["d"][j]),
        "LPT": sorted(range(n), key=lambda j: -inst["p2"][j]),
    }
    out = dict(LB_C=lb_c, LB_T=lb_t, stage_balance=lb1 / lb2)
    for v, order in views.items():
        plan = greedy_plan(inst, order)
        jit, asap = decode(plan, inst, jit=True), decode(plan, inst, jit=False)
        out[f"{v}_Cmax"], out[f"{v}_Tmax"] = jit["cmax"], round(jit["tmax"], 2)
        out[f"{v}_batches"] = len(plan)
        out[f"{v}_ASAP_feasible"] = asap["feasible"]
    # thermal tightness: share of job pairs that can share one cell on their common best machine
    pairs = ok = 0
    for i in range(n):
        for j in range(i + 1, n):
            for mach in range(m):
                pairs += 1
                ok += cell_slack([i, j], mach, inst)[0] >= 0
    out["pair_cell_feasible"] = ok / pairs
    # thermal impact: how much the windows worsen the LPT greedy compared with W = infinity
    free = dict(inst, W=[1e9] * n)
    lpt = views["LPT"]
    c_free = decode(greedy_plan(free, lpt), free)["cmax"]
    out["thermal_impact"] = out["LPT_Cmax"] / c_free - 1
    out["W_over_p1"] = (sum(inst["W"]) / n) / (sum(map(sum, inst["p1"])) / (n * m))
    out["conflict"] = (out["EDD_Tmax"] < out["LPT_Tmax"]) and (out["LPT_Cmax"] < out["EDD_Cmax"])
    return out


def save(inst, folder):
    os.makedirs(folder, exist_ok=True)
    data = {k: v for k, v in inst.items() if k != "W"}     # W is derived from lam
    with open(os.path.join(folder, inst["name"] + ".json"), "w") as f:
        json.dump(data, f, indent=1)


def load(path, discrete=False):
    """discrete=True: discrete time.  Every cooling window is rounded down to whole time units, so with whole
    processing times every start and finish time is whole too; such a schedule is also feasible for the
    real-valued windows, since floor(W_j) <= W_j."""
    with open(path) as f:
        inst = json.load(f)
    inst["W"] = [math.log(inst["T0"] / inst["Tmin"]) / l for l in inst["lam"]]
    assert fingerprint(inst) == inst["fingerprint"], "fingerprint mismatch"
    if discrete:
        inst["W"] = [math.floor(w + 1e-9) for w in inst["W"]]
    return inst


# Calibration set (6 blocks for the DOE).  Design factors:
#   size n: 20/50/100 twice each;  thermal: loose/moderate/tight twice each;
#   stage balance: four near-critical Stage 1 instances (m = 2) and two chamber-bound ones (m = 3, Q8),
#   because under JIT timing the windows only bind when Stage 1 is near-critical;
#   due dates: TF 0.4-0.7, RDD 0.3-0.8.
CALIBRATION = [
    ("G1", 20, 2, "loose", "Q4", 0.6, 0.4),
    ("G2", 20, 2, "tight", "Q8", 0.4, 0.8),
    ("G3", 50, 2, "moderate", "Q4", 0.5, 0.6),
    ("G4", 50, 3, "loose", "Q8", 0.7, 0.3),
    ("G5", 100, 2, "tight", "Q4", 0.6, 0.5),
    ("G6", 100, 3, "moderate", "Q8", 0.4, 0.7),
]
# Provisional holdout (IISE-like grid, m = 2 as in the IISE example) until the official instances arrive
HOLDOUT = [(f"H_n{n}_{th}", n, 2, th, "Q4", 0.5, 0.6)
           for n in (10, 20, 50, 100) for th in ("loose", "moderate", "tight")]


if __name__ == "__main__":
    from common.paths import INSTANCES as root
    rows = []
    for setname, spec, base in (("calibration", CALIBRATION, 26100), ("holdout_provisional", HOLDOUT, 26900)):
        for idx, (name, n, m, th, sc, TF, RDD) in enumerate(spec):
            inst = generate(name, n, m, th, sc, TF, RDD, seed=base + idx)
            save(inst, os.path.join(root, setname))
            dg = diagnostics(inst)
            rows.append(dict(set=setname, name=name, n=n, m=m, thermal=th, size_class=sc, Q=inst["Q"],
                             TF=TF, RDD=RDD, seed=base + idx, fingerprint=inst["fingerprint"],
                             W_min=round(min(inst["W"]), 2), W_max=round(max(inst["W"]), 2),
                             **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in dg.items()}))
    with open(os.path.join(root, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['name']:18s} n={r['n']:3d} m={r['m']} {r['thermal']:8s} {r['size_class']} "
              f"W={r['W_min']:5.2f}-{r['W_max']:5.2f} pairOK={r['pair_cell_feasible']:.2f} "
              f"bal={r['stage_balance']:.2f} thermal+={100*r['thermal_impact']:4.1f}% LB_C={r['LB_C']:6.1f} "
              f"EDD=({r['EDD_Cmax']:.0f},{r['EDD_Tmax']}) LPT=({r['LPT_Cmax']:.0f},{r['LPT_Tmax']}) "
              f"conflict={r['conflict']} ASAP_ok={r['EDD_ASAP_feasible']}/{r['LPT_ASAP_feasible']}")
