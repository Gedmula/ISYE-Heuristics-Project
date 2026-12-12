"""Multi-objective front-quality metrics (Algorithm_Design.md Eqs. 46-50) for comparing methods on one instance.

Every front of an instance is measured against one context, built from the fronts of all methods compared:
    reference front  the non-dominated union of every point any method found (the best known front)
    ideal            (min C_max, min T_max) of the reference front
    nadir            (max C_max, max T_max) over all fronts compared, so that no front is clipped out of the box

For a front A of N distinct non-dominated points (C_i, T_i):
    NNDS       N, the number of non-dominated solutions                                    higher is better
    MID        mean ideal distance, mean of D_i = sqrt((C_i - C*)^2 + (T_i - T*)^2)        lower
    Spacing    Schott's spacing: d_i = Manhattan distance to the nearest other point,
               S = sqrt(sum (mean d - d_i)^2 / (N - 1)).  With N <= 2 it is 0 by construction (both points have
               the same nearest-neighbour distance), which would reward tiny fronts: it is returned as NaN there
               and left out of means and tests; tables print 0.0000*                          lower
    MS         maximum spread, the diagonal of the front's bounding box                     higher
    HV         hypervolume in the normalised box (Eq. 34, reference point (1.1, 1.1))      higher
    RHD        relative hypervolume deficit against the reference front, in %               lower
    Rec        share of the reference front's points that the front contains                higher
MID, Spacing and MS are given in objective units (as in the usual comparison tables; comparable within one
instance) and, with the suffix _norm, in the normalised box ((C - C*) / (C_nadir - C*), likewise T), which makes
them comparable across instances of different size.  MS is 0 for a single point.
SNS (the SD of the D_i) is not used: it has no fixed better direction (a scattered, poorly converged front
scores high, a wide front curving round the ideal point scores low) and says little on fronts of 2-3 points."""
import math

from common.pareto import EPS, hypervolume, nondominated

# metric -> (label, goal); goal: +1 higher is better, -1 lower is better, 0 context dependent (no winner)
METRICS = {
    "NNDS": ("NNDS (no. of solutions)", +1),
    "MID": ("MID (mean ideal distance)", -1),
    "Spacing": ("Spacing (S)", -1),
    "MS": ("Max spread (MS)", +1),
    "HV": ("Hypervolume (normalised)", +1),
    "RHD": ("RHD (%, vs reference front)", -1),
    "Rec": ("Rec (reference points recovered)", +1),
}
SCALED = ("MID", "Spacing", "MS")              # also reported normalised, as <name>_norm
GOAL_TEXT = {+1: "Higher", -1: "Lower", 0: "Context dependent"}


def _key(p):
    return (round(p[0], 6), round(p[1], 6))


def clean(front):
    """Distinct non-dominated points, sorted by C_max."""
    return sorted({_key(p): (float(p[0]), float(p[1])) for p in nondominated([tuple(p) for p in front])}.values())


def context(fronts):
    """Reference front, ideal and nadir of one instance from all fronts compared on it."""
    pts = [tuple(p) for f in fronts for p in f]
    ref = clean(pts)
    ideal = (min(p[0] for p in ref), min(p[1] for p in ref))
    nadir = (max(p[0] for p in pts), max(p[1] for p in pts))
    return ref, ideal, nadir


def _shape(pts):
    """MID, Spacing, MS of points already measured from the ideal point."""
    n = len(pts)
    D = [math.hypot(x, y) for x, y in pts]
    mid = sum(D) / n
    if n > 2:
        d = [min(abs(a[0] - b[0]) + abs(a[1] - b[1]) for j, b in enumerate(pts) if j != i) for i, a in enumerate(pts)]
        dbar = sum(d) / n
        spacing = math.sqrt(sum((dbar - x) ** 2 for x in d) / (n - 1))
    else:
        spacing = float("nan")                         # undefined (0 by construction) for 1-2 points
    ms = math.hypot(max(x for x, _ in pts) - min(x for x, _ in pts), max(y for _, y in pts) - min(y for _, y in pts))
    return dict(MID=mid, Spacing=spacing, MS=ms)


def front_metrics(front, ref, ideal, nadir):
    A = clean(front)
    rc, rt = max(nadir[0] - ideal[0], EPS), max(nadir[1] - ideal[1], EPS)
    raw = _shape([(c - ideal[0], t - ideal[1]) for c, t in A])
    norm = _shape([((c - ideal[0]) / rc, (t - ideal[1]) / rt) for c, t in A])
    hv_ref, hv = hypervolume(ref, ideal, nadir), hypervolume(A, ideal, nadir)
    refset = {_key(p) for p in ref}
    out = dict(NNDS=len(A), **raw, HV=hv, RHD=100 * (hv_ref - hv) / hv_ref if hv_ref > 0 else 0.0,
               Rec=sum(_key(p) in refset for p in A) / len(ref))
    out.update({f"{k}_norm": norm[k] for k in SCALED})
    return out


def names():
    """Column order of a metrics row."""
    return list(METRICS) + [f"{k}_norm" for k in SCALED]
