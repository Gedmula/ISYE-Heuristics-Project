"""Instances: JSON files, loaded and checked here.

    name, n, m, Q, T0, Tmin, p1 (n x m Stage 1 times), p2, s, lam, d   (+ meta, fingerprint)
    W  (derived on load)  W_j = ln(T0 / Tmin) / lam_j   maximum wait between Stage 1 and the chamber
    LB_C, LB_T (derived on load)  lower bounds on Cmax and Tmax

The loader recomputes W and the lower bounds from the stored data and, when the file has a fingerprint, checks it
against the data (so an edited instance is noticed).
"""
import hashlib
import json
import math
import random


def fingerprint(inst):
    keys = ["n", "m", "Q", "T0", "Tmin", "p1", "p2", "s", "lam", "d"]
    blob = json.dumps({k: inst[k] for k in keys}, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def lower_bounds(inst):
    """(LB_C, LB_T, lb1, lb2): lower bounds on Cmax and Tmax, and their two components (Algorithm_Design.md, Section 1.5)."""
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


def derive(inst):
    """Add W, p1min and the lower bounds to an instance dict in place."""
    if "W" not in inst:
        inst["W"] = [math.log(inst["T0"] / inst["Tmin"]) / l for l in inst["lam"]]
    inst.setdefault("name", "unnamed")
    inst["p1min"] = [min(r) for r in inst["p1"]]
    inst["LB_C"], inst["LB_T"], _, _ = lower_bounds(inst)
    return inst


def load_instance(path):
    with open(path) as f:
        inst = json.load(f)
    if "fingerprint" in inst:
        assert fingerprint(inst) == inst["fingerprint"], f"fingerprint mismatch: {path}"
    return derive(inst)


def scenario_of(inst):
    meta = inst.get("meta", {})
    if "thermal" in meta:
        return meta["thermal"].capitalize()
    for s in ("Loose", "Moderate", "Tight"):
        if s.lower() in inst["name"].lower():
            return s
    return "Unknown"


# cooling-rate ranges per thermal class: a larger lambda cools faster -> a shorter maximum wait W
LAMBDA = {"Loose": (0.004, 0.008), "Moderate": (0.008, 0.016), "Tight": (0.016, 0.032)}


def generate_instance(n, m=3, scenario="Moderate", idx=1, Q=10, seed=None):
    """Synthetic instance for tests and demos (NOT the official set).  Same fields as the official JSON."""
    rng = random.Random(seed if seed is not None else hash((n, m, scenario, idx)) & 0xFFFF)
    p1 = [[rng.randint(5, 25) for _ in range(m)] for _ in range(n)]
    p2 = [rng.randint(8, 30) for _ in range(n)]
    s = [rng.randint(1, Q // 2) for _ in range(n)]
    lo, hi = LAMBDA[scenario]
    lam = [round(rng.uniform(lo, hi), 5) for _ in range(n)]
    # due dates: Stage 1 + chamber time plus a share of the chamber workload lower bound
    lb = sum(p2[j] * s[j] for j in range(n)) / Q
    d = [min(p1[j]) + p2[j] + rng.randint(0, max(1, int(0.8 * lb))) for j in range(n)]
    inst = dict(name=f"{n}Jobs_Instance{idx}_{scenario}", n=n, m=m, Q=Q, T0=200.0, Tmin=120.0,
                p1=p1, p2=p2, s=s, lam=lam, d=d,
                meta=dict(source="synthetic", thermal=scenario.lower(), instance=idx, official=False))
    return derive(inst)


def worked_example():
    """A small worked example: two machines, Q = 4, four jobs (sizes 2 so any pair fits).
    Plan [{J1@M1, J3@M2}, {J2@M2, J4@M1}] gives Cmax = 15 and Tmax = 1."""
    W = [6, 9, 5, 2]
    inst = dict(name="worked_example", n=4, m=2, Q=4, T0=120.0, Tmin=70.0,
                p1=[[3, 5], [4, 6], [5, 3], [2, 4]], p2=[5, 6, 4, 6], s=[2, 2, 2, 2],
                lam=[math.log(120.0 / 70.0) / w for w in W], d=[9, 16, 12, 14], W=W)   # lambda consistent with W
    plan = (((0, 0), (2, 1)), ((1, 1), (3, 0)))
    return derive(inst), plan
