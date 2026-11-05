"""Tabu memory (Algorithm_Design.md §6): time-zone attributes (Eq. 30), machine attributes,
tenure with optional reactive factor (Eq. 31)."""
import math


class TabuMemory:
    def __init__(self, n, theta, rng, reactive=False):
        self.base = max(1.0, theta * math.sqrt(n))
        self.rng, self.reactive = rng, reactive
        self.phi, self.it, self.last_revisit = 1.0, 0, 0
        self.zones = {}          # job -> list of (lo, hi, expiry)
        self.mach = {}           # (job, machine) -> expiry
        self.seen = set()

    def tenure(self):
        return math.ceil(self.base * self.rng.uniform(0.8, 1.2) * self.phi)

    def is_tabu(self, cand):
        it = self.it
        for a in cand.tabu_in:
            if a[0] == "z":
                for lo, hi, exp in self.zones.get(a[1], ()):
                    if exp > it and lo <= a[2] <= hi:
                        return True
            elif self.mach.get((a[1], a[2]), -1) > it:
                return True
        return False

    def add(self, cand, half_width):
        exp = self.it + self.tenure()
        for a in cand.tabu_rev:
            if a[0] == "z":
                lst = [z for z in self.zones.get(a[1], ()) if z[2] > self.it]
                lst.append((a[2] - half_width, a[2] + half_width, exp))
                self.zones[a[1]] = lst
            else:
                self.mach[(a[1], a[2])] = exp

    def tick(self, plan_key=None):
        self.it += 1
        if self.reactive and plan_key is not None:
            if plan_key in self.seen:
                self.phi = min(3.0, 1.2 * self.phi)
                self.last_revisit = self.it
            else:
                self.seen.add(plan_key)
                if self.it - self.last_revisit >= 25:
                    self.phi = max(1.0, 0.9 * self.phi)
                    self.last_revisit = self.it
