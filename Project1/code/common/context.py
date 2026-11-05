"""Search context: evaluation budget, external archive and anytime trace (§6.1, §9.2).

Every exact evaluation of a candidate plan is charged.  Re-sweeping an already evaluated plan to
rebuild its caches (rebuild) and the internal simulation inside construction are not charged."""
import random
import time

from common.evaluator import evaluate_incremental, prepare, sweep
from common.pareto import Archive


class BudgetReached(Exception):
    pass


class Context:
    def __init__(self, inst, budget, seed, n_checkpoints=40):
        self.inst = prepare(inst)
        self.budget = int(budget)
        self.rng = random.Random(seed)
        self.evals = 0
        self.archive = Archive()
        self.started = time.perf_counter()
        self.trace = []
        self._step = max(1, self.budget // n_checkpoints)
        self._next = self._step
        self.stats = {}
        self.history = {}           # algorithm-specific search history (for figures)

    def bump(self, key, by=1):
        self.stats[key] = self.stats.get(key, 0) + by

    def _charge(self):
        if self.evals >= self.budget:
            raise BudgetReached()
        self.evals += 1
        if self.evals >= self._next:
            self._next += self._step
            self.trace.append((self.evals, round(time.perf_counter() - self.started, 3),
                               self.archive.front()))

    def remaining(self):
        return self.budget - self.evals

    def eval_plan(self, plan):
        """Charged full evaluation. Returns (Schedule, entered archive)."""
        self._charge()
        S = sweep(self.inst, plan)
        return S, self.archive.offer(S.f, S.wait, plan)

    def eval_cand(self, S, cand):
        """Charged incremental evaluation of a candidate derived from S. Returns (f, wait, entered)."""
        self._charge()
        f, w, ok = evaluate_incremental(self.inst, S, cand.plan)
        assert ok, "infeasible candidate generated"
        return f, w, self.archive.offer(f, w, cand.plan)

    def rebuild(self, plan):
        """Uncharged re-sweep of an evaluated plan (caches for move generation)."""
        return sweep(self.inst, plan)

    def seconds(self):
        return time.perf_counter() - self.started
