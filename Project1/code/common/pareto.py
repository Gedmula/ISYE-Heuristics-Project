"""Pareto utilities (Algorithm_Design.md §5.3, §6.1, §7): dominance, archive, hypervolume,
amount of domination, crowding distance and non-dominated sorting.  Objective vectors are
f = (C_max, T_max), both minimised."""
import math

EPS = 1e-9


def dominates(a, b):
    """a ≺ b (Eq. 29)."""
    return a[0] <= b[0] and a[1] <= b[1] and (a[0] < b[0] or a[1] < b[1])


def weakly(a, b):
    """a ⪯ b."""
    return a[0] <= b[0] and a[1] <= b[1]


def delta_dom(a, b, R):
    """Amount of domination (Eq. 36a)."""
    v = 1.0
    for i in (0, 1):
        if a[i] != b[i]:
            v *= abs(a[i] - b[i]) / R[i]
    return v


def nondominated(points):
    pts = sorted(set(points))
    out, best_t = [], math.inf
    for c, t in pts:
        if t < best_t:
            out.append((c, t))
            best_t = t
    return out


def hypervolume(points, ideal, nadir, ref=1.1):
    """2-D hypervolume (Eq. 34) after normalisation (Eq. 33); points beyond the reference box are
    clipped away."""
    rc = max(nadir[0] - ideal[0], EPS)
    rt = max(nadir[1] - ideal[1], EPS)
    pts = []
    for c, t in nondominated(points):
        x, y = (c - ideal[0]) / rc, (t - ideal[1]) / rt
        if x < ref and y < ref:
            pts.append((x, y))
    total = 0.0
    for i, (x, y) in enumerate(pts):
        nxt = pts[i + 1][0] if i + 1 < len(pts) else ref
        total += (nxt - x) * (ref - y)
    return total


class Archive:
    """External Pareto archive (Eq. 32).  Entries are [f, wait, plan], sorted by C_max."""

    def __init__(self):
        self.entries = []
        self.version = 0
        self.R0 = (1.0, 1.0)

    def __len__(self):
        return len(self.entries)

    def front(self):
        return [e[0] for e in self.entries]

    def offer(self, f, wait, plan):
        """Insert if no archived point weakly dominates f. Returns True if f entered."""
        for e in self.entries:
            if weakly(e[0], f):
                if e[0] == f and wait < e[1] - EPS:      # same objectives, less waiting
                    e[1], e[2] = wait, plan
                return False
        self.entries = [e for e in self.entries if not dominates(f, e[0])]
        self.entries.append([f, wait, plan])
        self.entries.sort(key=lambda e: e[0])
        self.version += 1
        return True

    def would_enter(self, f):
        return not any(weakly(e[0], f) for e in self.entries)

    def set_R0(self, points):
        if points:
            self.R0 = (max(p[0] for p in points) - min(p[0] for p in points),
                       max(p[1] for p in points) - min(p[1] for p in points))

    def ranges(self):
        """Floored objective ranges R_i (Eq. 36a)."""
        fr = self.front()
        rc = (fr[-1][0] - fr[0][0]) if fr else 0.0
        rt = (fr[0][1] - fr[-1][1]) if fr else 0.0
        return max(rc, self.R0[0], 1.0), max(rt, self.R0[1], 1.0)

    def delta_bar(self, f, extra=()):
        """Mean amount of domination of f by archive points (and ``extra``) that dominate it
        (Eqs. 36b, 40b); 0 if none."""
        R = self.ranges()
        dom = [e[0] for e in self.entries if dominates(e[0], f)]
        dom += [x for x in extra if dominates(x, f)]
        if not dom:
            return 0.0
        return sum(delta_dom(a, f, R) for a in dom) / len(dom)

    def contribution(self, f):
        """Exclusive hypervolume contribution of f if it is archived (Eq. 35), else 0."""
        fr = self.front()
        if f not in fr:
            return 0.0
        i = fr.index(f)
        rc, rt = self.ranges()
        cmin, tmin = fr[0][0], fr[-1][1]
        x = lambda p: (p[0] - cmin) / rc
        y = lambda p: (p[1] - tmin) / rt
        right = (x(fr[i + 1]) if i + 1 < len(fr) else 1.1) - x(f)
        up = (y(fr[i - 1]) if i > 0 else 1.1) - y(f)
        return max(right, 0.0) * max(up, 0.0)

    def c_position(self, f):
        """Normalised C_max position rho_C (Eq. 26), clipped to [0, 1]; None if range is 0."""
        fr = self.front()
        if not fr or fr[-1][0] - fr[0][0] <= EPS:
            return None
        return min(1.0, max(0.0, (f[0] - fr[0][0]) / (fr[-1][0] - fr[0][0])))

    def crowding(self):
        return crowding([e[0] for e in self.entries])


def crowding(fs):
    """Crowding distance (Eq. 38) for a list of objective vectors of one front."""
    n = len(fs)
    cd = [0.0] * n
    if n <= 2:
        return [math.inf] * n
    for i in (0, 1):
        order = sorted(range(n), key=lambda k: fs[k][i])
        lo, hi = fs[order[0]][i], fs[order[-1]][i]
        cd[order[0]] = cd[order[-1]] = math.inf
        if hi - lo <= EPS:
            continue
        for a in range(1, n - 1):
            cd[order[a]] += (fs[order[a + 1]][i] - fs[order[a - 1]][i]) / (hi - lo)
    return cd


def nondominated_sort(fs):
    """Front ranks (0 = best) for a list of objective vectors (Eq. 37)."""
    n = len(fs)
    S = [[] for _ in range(n)]
    cnt = [0] * n
    rank = [0] * n
    current = []
    for p in range(n):
        for q in range(n):
            if p != q:
                if dominates(fs[p], fs[q]):
                    S[p].append(q)
                elif dominates(fs[q], fs[p]):
                    cnt[p] += 1
        if cnt[p] == 0:
            current.append(p)
    r = 0
    while current:
        nxt = []
        for p in current:
            rank[p] = r
            for q in S[p]:
                cnt[q] -= 1
                if cnt[q] == 0:
                    nxt.append(q)
        current = nxt
        r += 1
    return rank
