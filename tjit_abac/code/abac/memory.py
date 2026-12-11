"""The co-batching memory of each hive (the ant part of TJIT-ABAC).

One pheromone per hive (pheromone.py): a job-pair batch-grouping matrix and a job x start-bucket table, each in a C_max
and a T_max layer, MAX-MIN bounded.  The C-end hive hands its memory to the ant rebuild of the learned repack
(repack.py).  Each hive learns from two sources:

    archive    when the archive changed during a cycle, each hive learns from the archive points in its region (the
               archive split into H slices by C_max, as for the queens): one evaporation by mem_rho, then every point of
               the region deposits q_C (C_max layer) and q_T (T_max layer), each divided by the region's size
               (learning from the elites of each region, as Fixed Set Search and MOEA/D-ACO do)
    moves      every move a bee accepts on a source (ordinary bee, queen transplant, repack, the repair after a move)
               deposits the batches the move created, weighted by mem_move_weight, in the source's hive; one
               evaporation per cycle with deposits

Amounts: q_C = LB_C / C_max (at most 1) and q_T = 1 / (1 + (T_max - LB_T) / mean p2).  The memory only reads the colony:
it draws no random number and changes nothing the bees see; only the repack reads it.
"""
import time

from .decoder import decode
from .hive import regions
from .pheromone import Pheromone


class HiveMemory:
    def __init__(self, inst, H, p):
        self.inst, self.H = inst, H
        self.rho, self.w_move = p.mem_rho, p.mem_move_weight
        n = inst["n"]
        self.ph = [Pheromone(n, p.mem_buckets, p.mem_c, rho=p.mem_rho) for _ in range(H)]
        self.LB_C, self.LB_T = inst["LB_C"], inst["LB_T"]
        self.p2bar = sum(inst["p2"]) / n
        self.version = -1                        # archive version learned from last
        self.dirty = [False] * H                 # deposits this cycle (evaporate once, refresh once)
        self.cache = {}                          # archive plan -> (starts, C_max, T_max): decoding it again is free
        self.stats = dict(updates=0, archive_deposits=0, move_deposits=0, evaporations=0, seconds=0.0)

    # ------------------------------------------------------------------------------------------- amounts
    def q_C(self, c):
        return min(1.0, self.LB_C / c) if c > 0 else 1.0

    def q_T(self, t):
        return 1.0 / (1.0 + max(0.0, t - self.LB_T) / self.p2bar)

    def _evaporate(self, h):
        if not self.dirty[h]:
            self.ph[h].evaporate(self.rho)
            self.dirty[h] = True
            self.stats["evaporations"] += 1

    def _deposit(self, h, batches, starts, C, T, w):
        ph = self.ph[h]
        ph.deposit(0, batches, starts, C, w * self.q_C(C))
        ph.deposit(1, batches, starts, C, w * self.q_T(T))

    # ------------------------------------------------------------------------------------------- sources
    def moved(self, hive, plan_before, sched):
        """A bee's accepted move on a source of ``hive``: the batches it created deposit."""
        t0 = time.perf_counter()
        old = set(plan_before)
        new = [(b, sched.t[k]) for k, b in enumerate(sched.plan) if b not in old]
        if new:
            self._evaporate(hive)
            self._deposit(hive, [b for b, _ in new], [t for _, t in new], sched.Cmax, sched.Tmax, self.w_move)
            self.stats["move_deposits"] += 1
        self.stats["seconds"] += time.perf_counter() - t0

    def end_of_cycle(self, archive):
        """Learn from the archive when it changed since the last update; then refresh the readings."""
        t0 = time.perf_counter()
        if archive.version != self.version and len(archive):
            self.version = archive.version
            items = archive.items
            front = [o for o, _ in items]
            cmin, width = regions(front, self.H)
            by_hive = [[] for _ in range(self.H)]
            for o, pl in items:
                h = min(self.H - 1, int((o[0] - cmin) / width)) if width > 0 else 0
                by_hive[h].append(pl)
            for h, pls in enumerate(by_hive):
                if not pls:
                    continue
                self._evaporate(h)
                for pl in pls:
                    x = self.cache.get(pl)
                    if x is None:
                        s = decode(self.inst, pl)
                        if len(self.cache) > 512:
                            self.cache.clear()
                        x = self.cache[pl] = (list(s.t), s.Cmax, s.Tmax)
                    self._deposit(h, pl, x[0], x[1], x[2], 1.0 / len(pls))
                    self.stats["archive_deposits"] += 1
            self.stats["updates"] += 1
        for h in range(self.H):
            if self.dirty[h]:
                self.ph[h].refresh()
                self.dirty[h] = False
        self.stats["seconds"] += time.perf_counter() - t0

    def blended(self, h, lam):
        """The hive's batch-grouping trails weighted by lam (weight on C_max), relative to tau_max (for reports and
        figures; the search does not read it)."""
        ph = self.ph[h]
        return (lam * ph.batch[0] + (1.0 - lam) * ph.batch[1]) / ph.tau_max
