"""Factor coding and the arms (design points) of each phase.

Coding: z in [-1, 1].  log factors: x = exp(log lo + (z + 1)/2 (log hi - log lo)); lin factors: x = lo + (z + 1)/2 (hi - lo).
Integer factors are rounded, so analyses re-code the values actually used (encode) instead of trusting the design z."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from doe_rsm import config as cfg                               # noqa: E402

NAMES = list(cfg.FACTORS)


def space(phase=None):
    """{factor: (lo, hi, scale, integer)} of a phase.  The response-surface phases (2, 2b) vary only their own factors,
    on their own ranges; phases 0 and 1 use the 13 factors of FACTORS."""
    if phase in cfg.RSM_PHASES:
        return dict(cfg.RSM_PHASES[phase]["ranges"])
    return dict(cfg.FACTORS)


def decode_one(name, z, sp=None):
    lo, hi, scale, integer = (sp or cfg.FACTORS)[name]
    u = (z + 1) / 2
    x = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))) if scale == "log" else lo + u * (hi - lo)
    return int(round(x)) if integer else round(x, 6)


def encode_one(name, x, sp=None):
    lo, hi, scale, _ = (sp or cfg.FACTORS)[name]
    if scale == "log":
        return 2 * (math.log(x) - math.log(lo)) / (math.log(hi) - math.log(lo)) - 1
    return 2 * (x - lo) / (hi - lo) - 1


def p2_fixed():
    """The phase-1-inactive factors at their phase-2 values (coded on the phase-1 ranges)."""
    return {f: decode_one(f, z) for f, z in cfg.P2_FIXED_CODED.items()}


def decode(coded, phase=None):
    """{factor: z} -> algorithm parameters (factors left out are at the centre), plus the fixed settings.
    In a response-surface phase the phase-1-inactive factors take their P2_FIXED_CODED values and the phase's own
    fixed factors (RSM_PHASES[phase]["fixed"]) their values; phase None = the 13-factor space of phases 0-1."""
    sp = space(phase)
    p = {f: decode_one(f, coded.get(f, 0.0), sp) for f in sp}
    if phase in cfg.RSM_PHASES:
        p.update(p2_fixed())
        p.update(cfg.RSM_PHASES[phase]["fixed"])
    return dict(p, **cfg.FIXED)


def encode(params, sp=None):
    sp = sp or cfg.FACTORS
    return {f: encode_one(f, params[f], sp) for f in sp if f in params}


def _is_prime(q):
    return q > 1 and all(q % k for k in range(2, int(q ** 0.5) + 1))


def conference_matrix(m):
    """Paley conference matrix of order m = q + 1 (q prime): zero diagonal, +-1 elsewhere, C^T C = (m - 1) I.
    Symmetric for q = 1 (mod 4), antisymmetric for q = 3 (mod 4); both give a definitive screening design."""
    q = m - 1
    if not _is_prime(q):
        raise ValueError(f"order {m}: m - 1 must be prime for this construction")
    squares = {(x * x) % q for x in range(1, q)}

    def chi(a):
        return 0 if a % q == 0 else (1 if a % q in squares else -1)
    sign = -1 if q % 4 == 3 else 1
    C = [[0] * m for _ in range(m)]
    for j in range(1, m):
        C[0][j] = 1
        C[j][0] = sign
    for i in range(1, m):
        for j in range(1, m):
            C[i][j] = chi(j - i)
    return C


def dsd(k, m):
    """Definitive screening design (Jones & Nachtsheim, 2011): rows of C, rows of -C, one centre row; first k
    columns of the conference matrix of order m.  Main effects are orthogonal to each other and to every quadratic
    and two-factor interaction (fold-over); quadratics are estimable because every factor has three levels."""
    C = conference_matrix(m)
    rows = [r[:k] for r in C] + [[-v for v in r[:k]] for r in C] + [[0] * k]
    for a in range(k):                         # check: main effects mutually orthogonal
        for b in range(a + 1, k):
            assert sum(r[a] * r[b] for r in rows) == 0, (a, b)
    for a in range(k):                         # check: main effects orthogonal to every second-order column
        for b in range(a, k):
            for c in range(k):
                assert sum(r[a] * r[b] * r[c] for r in rows) == 0, (a, b, c)
    return rows


def ccd(phase="phase2"):
    """Face-centred central composite design on the factors of a response-surface phase: the 2^(k-p) fraction of
    its generators (resolution >= V, checked) (F01..), 2k axial points on the face centres (A_<factor>-,
    A_<factor>+) and the centre.  Returns [(name, {factor: z})]."""
    import itertools
    names = list(cfg.RSM_PHASES[phase]["ranges"])
    gens = cfg.RSM_PHASES[phase]["generators"]
    base = [f for f in names if f not in gens]
    rows = []
    for levels in itertools.product((-1, 1), repeat=len(base)):
        r = dict(zip(base, levels))
        for g, word in gens.items():
            r[g] = math.prod(r[w] for w in word)
        rows.append({f: r[f] for f in names})
    # resolution V check: every main effect and two-factor interaction column orthogonal to every other one
    cols = {(a,): [r[a] for r in rows] for a in names}
    cols.update({(a, b): [r[a] * r[b] for r in rows] for a, b in itertools.combinations(names, 2)})
    keys = list(cols)
    for i, u in enumerate(keys):
        for v in keys[i + 1:]:
            assert sum(x * y for x, y in zip(cols[u], cols[v])) == 0, (u, v)
    out = [(f"F{i + 1:02d}", r) for i, r in enumerate(rows)]
    for f in names:
        for z, sgn in ((-1, "-"), (1, "+")):
            out.append((f"A_{f}{sgn}", {g: (z if g == f else 0) for g in names}))
    out.append(("centre", {f: 0 for f in names}))
    return out


def arms(phase):
    """[(arm, coded dict or None, params, seeds, instance filter)] of a phase.  instance filter: (sizes, replicates)."""
    if phase == "phase0":
        main = (cfg.SIZES, cfg.P0_REPLICATES)
        smoke = (cfg.P0_SMOKE_SIZES, cfg.P0_REPLICATES)
        return [
            ("centre", {f: 0.0 for f in NAMES}, decode({}), cfg.P0_SEEDS, main),
            ("tuned", None, dict(cfg.CURRENT_TUNED), cfg.P0_SEEDS, main),
            ("all_low", {f: -1.0 for f in NAMES}, decode({f: -1.0 for f in NAMES}), cfg.P0_SEEDS[:1], smoke),
            ("all_high", {f: 1.0 for f in NAMES}, decode({f: 1.0 for f in NAMES}), cfg.P0_SEEDS[:1], smoke),
        ]
    if phase == "phase1":
        inst = (cfg.P1_SIZES, list(range(1, cfg.REPLICATES + 1)))
        seeds = {n: list(range(1, s + 1)) for n, s in cfg.P1_SEEDS_BY_SIZE.items()}
        centre_seeds = {n: list(range(1, s + 1 + cfg.P1_CENTRE_EXTRA)) for n, s in cfg.P1_SEEDS_BY_SIZE.items()}
        out = []
        for i, r in enumerate(dsd(len(NAMES), cfg.CONFERENCE_ORDER)):
            coded = {f: float(v) for f, v in zip(NAMES, r)}
            centre = all(v == 0 for v in r)
            out.append(("centre" if centre else f"D{i + 1:02d}", coded, decode(coded),
                        centre_seeds if centre else seeds, inst))
        return out
    if phase in cfg.RSM_PHASES:
        R = cfg.RSM_PHASES[phase]
        inst = (R["sizes"], list(range(1, cfg.REPLICATES + 1)))
        seeds = {n: list(range(1, s + 1)) for n, s in R["seeds"].items()}
        centre_seeds = {n: list(range(1, s + 1 + R["centre_extra"])) for n, s in R["seeds"].items()}
        out = []
        for name, r in ccd(phase):
            coded = {f: float(v) for f, v in r.items()}
            params = decode(coded, phase)
            if cfg.P2_LC_EXPONENT:
                params.update(scaling={"Lc": cfg.P2_LC_EXPONENT}, n_ref=50)
            out.append((name, coded, params, centre_seeds if name == "centre" else seeds, inst))
        return out
    if phase == "phase3":
        return [(a, None, p, list(cfg.P3_SEEDS), None) for a, p in phase3_settings().items()]
    raise SystemExit(f"{phase}: not built yet (it is designed from the earlier phases' results)")


def _recommendation(phase, kind):
    """A frozen recommendation of an earlier phase (results/doe_rsm/<phase>/analysis/).  kind "scaled": the
    scaled factors start from the unrounded x_ref of their law, and get P3_SCALE_BOUNDS as their limits."""
    import csv
    import json
    d = os.path.join(cfg.RESULTS, phase, "analysis")
    path = os.path.join(d, "recommendation.json")
    if not os.path.exists(path):
        raise SystemExit(f"phase3 needs {path}: analyse {phase} first")
    with open(path) as f:
        P = dict(json.load(f)[kind])
    if kind == "scaled":
        with open(os.path.join(d, "exponents.csv")) as f:
            x_ref = {r["factor"]: float(r["x_ref"]) for r in csv.DictReader(f)}
        for name in P["scaling"]:
            P[name] = round(x_ref[name], 6)
        P["scale_bounds"] = {name: list(cfg.P3_SCALE_BOUNDS[name]) for name in P["scaling"]}
    return P


def phase3_settings():
    """{arm: parameters} of the confirmation, in cfg.P3_ARMS order."""
    make = {"tuned": lambda: dict(cfg.CURRENT_TUNED),
            "p2_scaled": lambda: _recommendation("phase2", "scaled"),
            "p2b_fixed": lambda: _recommendation("phase2b", "fixed"),
            "p2b_scaled": lambda: _recommendation("phase2b", "scaled")}
    return {a: make[a]() for a in cfg.P3_ARMS}


if __name__ == "__main__":
    if cfg.PHASE == "phase3":
        from tjitma.algorithm import resolve_params, scale_params
        keys = ["N", "L_TS", "Lc", "stagnation_gens", "intensify_every", "intensify_iters", "p_ls", "pc", "eps_r"]
        for a, p in phase3_settings().items():
            print(a)
            for n in (10, 20, 50, 100, 200):
                P = scale_params(resolve_params(p), n)
                print(f"  n={n:3d} " + "  ".join(f"{k}={P[k]:g}" for k in keys))
        raise SystemExit
    A = arms(cfg.PHASE)
    for name, coded, params, seeds, (sizes, reps) in A[:3] + A[-3:]:
        print(f"{name:9s} seeds={seeds} sizes={sizes} reps={reps}\n   {params}")
    print(len(A), "arms")
