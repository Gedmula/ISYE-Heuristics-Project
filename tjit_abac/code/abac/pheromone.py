"""Pheromone of the co-batching memory: two kinds in two objective layers, numpy arrays.

    batch[L][i, j]   batch grouping, symmetric n x n         (L = 0: C_max layer, 1: T_max layer)
    seq[L][j, q]     start-time bucket q of t / C_max, n x N_q

MAX-MIN control (Stuetzle & Hoos 2000): every value stays in [tau_min, tau_max] with tau_max = 1 / rho (the largest
deposit is 1: a plan at the lower bound) and tau_min = tau_max / (2 n) (the setting with local search); trails start at
tau_max.  ``seq_read`` is the reading of the start-time trails: c * direct + (1 - c) * mean over the buckets up to q
(summation evaluation, Merkle & Middendorf 2002); ``refresh`` recomputes it after every update.
"""
import numpy as np


class Pheromone:
    def __init__(self, n, n_buckets, c_direct, rho=None, tau0=None):
        self.n, self.nq, self.c = n, n_buckets, c_direct
        self.tau_max = 1.0 / rho if rho else 1.0
        self.tau_min = self.tau_max / (2 * n) if rho else 1.0
        t0 = self.tau_max if tau0 is None else tau0
        self.batch = [np.full((n, n), float(t0)) for _ in range(2)]
        self.seq = [np.full((n, n_buckets), float(t0)) for _ in range(2)]
        self._div = np.arange(1, n_buckets + 1, dtype=float)
        self.seq_read = [np.empty((n, n_buckets)) for _ in range(2)]
        self.refresh()

    # ------------------------------------------------------------------------------------------------ reading
    def refresh(self):
        for L in range(2):
            S = self.seq[L]
            self.seq_read[L][:] = self.c * S + (1 - self.c) * np.cumsum(S, axis=1) / self._div

    # ----------------------------------------------------------------------------------------------- updates
    def evaporate(self, rho):
        lo, f = self.tau_min, 1.0 - rho
        for X in self.batch + self.seq:
            np.multiply(X, f, out=X)
            np.maximum(X, lo, out=X)

    def bucket(self, t, cmax):
        return min(self.nq - 1, int(self.nq * t / cmax)) if cmax > 0 else 0

    def deposit(self, L, plan, starts, cmax, amount, weights=None):
        """Add ``amount`` (times weights[k] for batch k, e.g. the critical-path factor) to every decision of the plan
        in layer L; values are capped at tau_max."""
        hi, B, S = self.tau_max, self.batch[L], self.seq[L]
        for k, b in enumerate(plan):                           # batches hold a few jobs: scalar updates are fastest
            a = amount * (weights[k] if weights else 1.0)
            js = [j for j, _ in b]
            q = self.bucket(starts[k], cmax)
            for x in range(len(js)):
                i = js[x]
                for y in range(x + 1, len(js)):
                    j = js[y]
                    v = float(B[i, j]) + a
                    B[i, j] = B[j, i] = v if v < hi else hi
                v = float(S[i, q]) + a
                S[i, q] = v if v < hi else hi
