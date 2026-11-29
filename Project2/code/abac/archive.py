"""External archive: an unbounded 2-D Pareto archive kept sorted by C_max (so T_max decreases along
it), with O(log n) dominance checks, exclusive hypervolume contributions, gaps and the lower bounds.

A point is rejected when an archived point weakly dominates it (so of several plans with equal objectives only the
first is kept).  When it enters, the points it dominates are exactly the ones that follow its
insertion position while their T_max is >= its T_max, so they are removed as one slice.
"""
from bisect import bisect_right

from .pareto import contributions


class Archive:
    __slots__ = ("C", "T", "plans", "version", "_hvc", "_hvc_version")

    def __init__(self):
        self.C, self.T, self.plans = [], [], []
        self.version = 0                            # bumps whenever the archive changes
        self._hvc, self._hvc_version = None, -1

    def __len__(self):
        return len(self.C)

    @property
    def items(self):
        """[(obj, plan)] sorted by C_max."""
        return [((c, t), p) for c, t, p in zip(self.C, self.T, self.plans)]

    def objs(self):
        return list(zip(self.C, self.T))

    def dominated(self, obj):
        """True if an archived point weakly dominates obj (obj could not enter)."""
        i = bisect_right(self.C, obj[0]) - 1        # last point with C <= c: the smallest T among those
        return i >= 0 and self.T[i] <= obj[1]

    def offer(self, obj, plan):
        """Insert unless weakly dominated; remove the points it dominates.  True if it entered."""
        c, t = float(obj[0]), float(obj[1])
        C, T = self.C, self.T
        i = bisect_right(C, c)
        if i > 0 and T[i - 1] <= t:
            return False
        if i > 0 and C[i - 1] == c:                 # an archived point with equal C and larger T: dominated
            i -= 1
        j = i
        while j < len(C) and T[j] >= t:             # C[j] >= c and T[j] >= t: dominated by the new point
            j += 1
        C[i:j] = [c]
        T[i:j] = [t]
        self.plans[i:j] = [plan]
        self.version += 1
        return True

    def extremes(self):
        """(smallest C_max, largest C_max) of the archive, or (0.0, 0.0) when it is empty; the front-directed
        candidate list (moves.candidate_list) reads it."""
        return (self.C[0], self.C[-1]) if self.C else (0.0, 0.0)

    def hvc(self):
        """Exclusive hypervolume contribution of every point (normalised by the archive's own extent, reference
        1.1 beyond each extreme; pareto.contributions).  Cached until the archive changes."""
        if self._hvc_version != self.version:
            self._hvc = contributions(self.objs())
            self._hvc_version = self.version
        return self._hvc

    def gaps(self):
        """Normalised gap between point i and point i+1 (Euclidean in [0,1]^2 over the archive's extent);
        n - 1 values."""
        n = len(self.C)
        if n < 2:
            return []
        rc = max(self.C[-1] - self.C[0], 1e-12)
        rt = max(self.T[0] - self.T[-1], 1e-12)
        return [(((self.C[i + 1] - self.C[i]) / rc) ** 2 + ((self.T[i] - self.T[i + 1]) / rt) ** 2) ** 0.5
                for i in range(n - 1)]
