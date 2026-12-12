"""Tuning instances for the response-surface DOE, made with the generator of the official instances (Hulett &
Damodaran, 2026), with new random numbers.  No official instance is used or copied.

The generator was recovered from the 147 official files (Data/Thermal_Instances), and validate() re-checks it on
every run of this script:

    Stage 1 times     p_jm ~ U{5..20}, independently for each of the m = 2 machines (unrelated machines)
    Stage 2 time      p2_j ~ U{5..12}
    job size          s_j  = p2_j - 2                 (s in {3..10}; holds for every official job)
    chamber           Q = 20,  T0 = 120,  T_threshold = 70
    cooling rate      lambda_j = L[j mod |L|], cycling through the job list in order:
                          loose    L = (0.030, 0.035, 0.040, 0.045)
                          moderate L = (0.055, 0.060, 0.065, 0.070, 0.075)
                          tight    L = (0.085, 0.095, 0.100, 0.110)
    due date          d_j = p_j1 + p_j2 + U{0 .. floor(R)},  R = sum_k (p_k1 + p_k2) / 20
    thermal classes   the three classes of one instance share all job data; only lambda differs

Evidence (official set): s = p2 - 2 on 3,800 of 3,800 jobs; the lambda cycle on every file; no due date above the
bound; (d - p1 - p2) / R uniform on [0, 1] (Kolmogorov-Smirnov D = 0.010, p = 0.84, 3,799 jobs).  With Q = 20 and
m = 2 in every official file, the constant 20 of R cannot be attributed to Q, m or a fixed value; it is kept fixed.

Output: instances/tuning_rsm/<name>.json (format of common/instances.py) and manifest.csv with the diagnostics.
Names: TR<n>J_R<replicate>_<Class>, e.g. TR50J_R2_Tight (never the official pattern <n>Jobs_Instance<i>_<Class>).
"""
import csv
import glob
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.instances import diagnostics, fingerprint, load, save          # noqa: E402
from common.paths import IISE, IISE_XLSX                                    # noqa: E402
from doe_rsm import config as cfg                                           # noqa: E402

M, Q, T0, TMIN = 2, 20, 120.0, 70.0
P1_RANGE, P2_RANGE, SIZE_OFFSET, DUE_DIVISOR = (5, 20), (5, 12), 2, 20
LAMBDA = {"loose": (0.030, 0.035, 0.040, 0.045),
          "moderate": (0.055, 0.060, 0.065, 0.070, 0.075),
          "tight": (0.085, 0.095, 0.100, 0.110)}


def job_data(n, rng):
    """(p1, p2, s, d) of n jobs; shared by the three thermal classes."""
    p1 = [[rng.randint(*P1_RANGE) for _ in range(M)] for _ in range(n)]
    p2 = [rng.randint(*P2_RANGE) for _ in range(n)]
    s = [v - SIZE_OFFSET for v in p2]
    R = math.floor(sum(map(sum, p1)) / DUE_DIVISOR)
    d = [sum(p1[j]) + rng.randint(0, R) for j in range(n)]
    return p1, p2, s, d


def name_of(n, rep, thermal, prefix="TR"):
    return f"{prefix}{n}J_R{rep}_{thermal.capitalize()}"


def generate_all(master_seed=None, replicates=None, prefix="TR"):
    master = random.Random(cfg.GEN_SEED if master_seed is None else master_seed)
    out = []
    for n in cfg.SIZES:
        for rep in range(1, (replicates or cfg.REPLICATES) + 1):
            seed = master.randrange(2 ** 31)
            p1, p2, s, d = job_data(n, random.Random(seed))
            for th in cfg.CLASSES:
                L = LAMBDA[th]
                inst = dict(name=name_of(n, rep, th, prefix), n=n, m=M, Q=Q, T0=T0, Tmin=TMIN, p1=p1, p2=p2, s=s,
                            lam=[L[j % len(L)] for j in range(n)], d=d)
                inst["meta"] = dict(generator="Hulett & Damodaran (2026), recovered", thermal=th, n=n,
                                    replicate=rep, seed=seed, official=False)
                inst["fingerprint"] = fingerprint(inst)
                out.append(inst)
    return out


def official():
    """Official instances as converted JSON (instances/iise/); used only to validate the generator."""
    return [load(p) for p in sorted(glob.glob(os.path.join(IISE, "*.json")))]


def validate(gen, off):
    """Generator check against the official set: the structural rules, and two-sample Kolmogorov-Smirnov tests of
    every job-level distribution (generated vs official, Loose files; the job data is the same in every class)."""
    from scipy.stats import ks_2samp
    lines, ok = [], True

    def rule(name, cond):
        nonlocal ok
        ok &= bool(cond)
        lines.append(f"  {'ok ' if cond else 'FAIL'} {name}")

    for label, S in (("official", off), ("generated", gen)):
        rule(f"{label}: Q = 20, m = 2, T0 = 120, T_threshold = 70",
             all(i["Q"] == Q and i["m"] == M and i["T0"] == T0 and i["Tmin"] == TMIN for i in S))
        rule(f"{label}: s = p2 - 2 for every job",
             all(s == p - SIZE_OFFSET for i in S for s, p in zip(i["s"], i["p2"])))
        rule(f"{label}: lambda cycles through the class list",
             all(i["lam"][j] == LAMBDA[i["meta"]["thermal"]][j % len(LAMBDA[i["meta"]["thermal"]])]
                 for i in S for j in range(i["n"])))
        rule(f"{label}: d - p1 - p2 in [0, sum(p1)/20]",
             all(0 <= i["d"][j] - sum(i["p1"][j]) <= sum(map(sum, i["p1"])) / DUE_DIVISOR + 1e-9
                 for i in S for j in range(i["n"])))

    def pool(S, f):
        return [v for i in S if i["meta"]["thermal"] == "loose" for v in f(i)]
    tests = {"p1": lambda i: [v for r in i["p1"] for v in r], "p2": lambda i: i["p2"],
             "(d - p1 - p2) / R": lambda i: [(i["d"][j] - sum(i["p1"][j])) / (sum(map(sum, i["p1"])) / DUE_DIVISOR)
                                             for j in range(i["n"])]}
    lines.append("  two-sample Kolmogorov-Smirnov, generated vs official (discrete data: conservative):")
    for name, f in tests.items():
        a, b = pool(gen, f), pool(off, f)
        D, p = ks_2samp(a, b)
        lines.append(f"    {name:20s} D = {D:.4f}  p = {p:.3f}  ({len(a)} vs {len(b)} values)")
        ok &= p > 0.01
    offp = {i["fingerprint"] for i in off}
    rule("no generated instance equals an official one", not any(i["fingerprint"] in offp for i in gen))
    return ok, lines


def main():
    gen = generate_all()
    off = official()
    if not off:
        raise SystemExit(f"no official instances in {IISE} to validate against: python -m common.excel_instances")
    ok, lines = validate(gen, off)
    print("generator check:\n" + "\n".join(lines))
    if not ok:
        raise SystemExit("generator check failed: nothing written")
    os.makedirs(cfg.INSTANCES, exist_ok=True)
    for p in glob.glob(os.path.join(cfg.INSTANCES, "*.json")):
        os.remove(p)                       # the set is regenerated as a whole
    rows = []
    for inst in gen:
        save(inst, cfg.INSTANCES)
        inst = load(os.path.join(cfg.INSTANCES, inst["name"] + ".json"))
        dg = diagnostics(inst)
        rows.append(dict(name=inst["name"], n=inst["n"], thermal=inst["meta"]["thermal"],
                         replicate=inst["meta"]["replicate"], seed=inst["meta"]["seed"],
                         fingerprint=inst["fingerprint"], W_min=round(min(inst["W"]), 2),
                         W_max=round(max(inst["W"]), 2),
                         **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in dg.items()}))
    with open(os.path.join(cfg.INSTANCES, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(cfg.INSTANCES, "generator_check.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    compare_manifest(rows)
    print(f"wrote {len(rows)} instances to {cfg.INSTANCES}")


def main_holdout():
    """The phase-3 holdout set: the same generator, master seed HOLDOUT_SEED, HOLDOUT_REPLICATES job-data replicates
    per size.  Reads no official file: the structural rules are re-checked on the new instances themselves, and no
    holdout instance may equal a tuning instance."""
    gen = generate_all(cfg.HOLDOUT_SEED, cfg.HOLDOUT_REPLICATES, prefix="HR")
    tuning = {load(p)["fingerprint"] for p in glob.glob(os.path.join(cfg.INSTANCES, "*.json"))}
    checks = {
        "Q = 20, m = 2, T0 = 120, T_threshold = 70":
            all(i["Q"] == Q and i["m"] == M and i["T0"] == T0 and i["Tmin"] == TMIN for i in gen),
        "s = p2 - 2 for every job": all(s == p - SIZE_OFFSET for i in gen for s, p in zip(i["s"], i["p2"])),
        "d - p1 - p2 in [0, sum(p1)/20]":
            all(0 <= i["d"][j] - sum(i["p1"][j]) <= sum(map(sum, i["p1"])) / DUE_DIVISOR + 1e-9
                for i in gen for j in range(i["n"])),
        "no holdout instance equals a tuning instance": not any(i["fingerprint"] in tuning for i in gen),
        "every holdout instance is distinct": len({i["fingerprint"] for i in gen}) == len(gen),
    }
    lines = [f"  {'ok ' if v else 'FAIL'} {k}" for k, v in checks.items()]
    print("holdout check:\n" + "\n".join(lines))
    if not all(checks.values()):
        raise SystemExit("holdout check failed: nothing written")
    os.makedirs(cfg.HOLDOUT, exist_ok=True)
    for p in glob.glob(os.path.join(cfg.HOLDOUT, "*.json")):
        os.remove(p)
    rows = []
    for inst in gen:
        save(inst, cfg.HOLDOUT)
        inst = load(os.path.join(cfg.HOLDOUT, inst["name"] + ".json"))
        dg = diagnostics(inst)
        rows.append(dict(name=inst["name"], n=inst["n"], thermal=inst["meta"]["thermal"],
                         replicate=inst["meta"]["replicate"], seed=inst["meta"]["seed"],
                         fingerprint=inst["fingerprint"],
                         **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in dg.items()}))
    with open(os.path.join(cfg.HOLDOUT, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(cfg.HOLDOUT, "holdout_check.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(rows)} holdout instances to {cfg.HOLDOUT}")


def compare_manifest(rows):
    """Instance-level diagnostics, generated vs official, per size x class (a check that the instances are alike
    where it matters to the search: stage balance, thermal impact, cell feasibility)."""
    path = os.path.join(IISE, "manifest.csv")
    if not os.path.exists(path):
        return
    with open(path) as f:
        off = list(csv.DictReader(f))
    keys = ["stage_balance", "thermal_impact", "pair_cell_feasible", "W_over_p1"]
    print(f"\n{'size':>5s} {'class':9s} " + " ".join(f"{k:>24s}" for k in keys))
    print(f"{'':15s}" + " ".join(f"{'official / generated':>24s}" for _ in keys))
    for n in cfg.SIZES:
        for th in cfg.CLASSES:
            o = [r for r in off if int(r["n"]) == n and r["thermal"] == th]
            g = [r for r in rows if r["n"] == n and r["thermal"] == th]
            cells = []
            for k in keys:
                mo = sum(float(r[k]) for r in o) / len(o)
                mg = sum(float(r[k]) for r in g) / len(g)
                cells.append(f"{mo:11.3f} / {mg:10.3f}")
            print(f"{n:5d} {th:9s} " + " ".join(f"{c:>24s}" for c in cells))


if __name__ == "__main__":
    if sys.argv[1:] == ["holdout"]:
        main_holdout()
    else:
        main()
