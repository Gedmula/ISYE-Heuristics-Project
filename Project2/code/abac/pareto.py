"""Pareto machinery and quality indicators.

All objective vectors are (Cmax, Tmax), both minimised.
"""
import math


def dominates(a, b):
    return a[0] <= b[0] and a[1] <= b[1] and (a[0] < b[0] or a[1] < b[1])


def weakly_dominates(a, b):
    return a[0] <= b[0] and a[1] <= b[1]


def nondominated(points):
    pts = sorted(set((float(a), float(b)) for a, b in points))
    out, best_t = [], math.inf
    for c, t in pts:
        if t < best_t:
            out.append((c, t))
            best_t = t
    return out


def nondominated_sort(objs):
    """Fronts as lists of indices (front 0 = non-dominated)."""
    n = len(objs)
    dom_by = [0] * n
    dominated = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if dominates(objs[i], objs[j]):
                dominated[i].append(j); dom_by[j] += 1
            elif dominates(objs[j], objs[i]):
                dominated[j].append(i); dom_by[i] += 1
    fronts, cur = [], [i for i in range(n) if dom_by[i] == 0]
    while cur:
        fronts.append(cur)
        nxt = []
        for i in cur:
            for j in dominated[i]:
                dom_by[j] -= 1
                if dom_by[j] == 0:
                    nxt.append(j)
        cur = nxt
    return fronts


def crowding(objs, idx):
    """Crowding distance of the points idx (one front).  Boundary points get inf."""
    cd = {i: 0.0 for i in idx}
    if len(idx) <= 2:
        return {i: math.inf for i in idx}
    for f in (0, 1):
        srt = sorted(idx, key=lambda i: objs[i][f])
        lo, hi = objs[srt[0]][f], objs[srt[-1]][f]
        cd[srt[0]] = cd[srt[-1]] = math.inf
        if hi - lo <= 0:
            continue
        for a in range(1, len(srt) - 1):
            cd[srt[a]] += (objs[srt[a + 1]][f] - objs[srt[a - 1]][f]) / (hi - lo)
    return cd


def hypervolume(front, ideal, nadir, ref=1.1):
    """Normalised 2-D hypervolume with reference point (ref, ref): both objectives are first scaled to [0, 1] between ideal and nadir."""
    rc = max(nadir[0] - ideal[0], 1e-12)
    rt = max(nadir[1] - ideal[1], 1e-12)
    pts = nondominated([((c - ideal[0]) / rc, (t - ideal[1]) / rt) for c, t in front])
    pts = [p for p in pts if p[0] < ref and p[1] < ref]
    hv = 0.0
    for i, (c, t) in enumerate(pts):
        nxt = pts[i + 1][0] if i + 1 < len(pts) else ref
        hv += (nxt - c) * (ref - t)
    return hv


def contributions(front, ref=1.1):
    """Exclusive hypervolume contribution of every point of a non-dominated front sorted by Cmax,
    normalised by the front's own extent, reference point ref beyond each extreme."""
    n = len(front)
    if n == 0:
        return []
    if n == 1:
        return [1.0]
    c0, c1 = front[0][0], front[-1][0]
    t0, t1 = front[-1][1], front[0][1]
    rc, rt = max(c1 - c0, 1e-12), max(t1 - t0, 1e-12)
    x = [(c - c0) / rc for c, _ in front]
    y = [(t - t0) / rt for _, t in front]
    out = []
    for i in range(n):
        right = (x[i + 1] if i + 1 < n else ref) - x[i]
        up = (y[i - 1] if i > 0 else ref) - y[i]
        out.append(max(right, 0.0) * max(up, 0.0))
    return out


def rhd(front, reference, ideal, nadir):
    """Relative hypervolume deficit in %: 100 (HV(ref) - HV(A)) / HV(ref)."""
    hr = hypervolume(reference, ideal, nadir)
    return 0.0 if hr <= 0 else 100.0 * (hr - hypervolume(front, ideal, nadir)) / hr

