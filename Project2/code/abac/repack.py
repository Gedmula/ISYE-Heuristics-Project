"""The learned repack of the C-end hive (the move that couples the bees to the ant memory).

The bee moves change one job or one block at a time; the only bee move that removes a batch merges two adjacent batches
whose loads fit, which is rare when batches are nearly full.  On large instances the makespan is set by the chamber, so
one batch fewer is worth more than any single-job move.  The repack rebuilds a window of consecutive batches with the
ant rules (ant.py), guided by the hive's co-batching memory (memory.py), so the window's jobs can be packed into fewer,
fuller batches of similar chamber time.

    window    centred on the batch of the C_max critical path with the most wasted chamber capacity
              (Q * batch time - sum of s_j * p2_j), grown over neighbouring batches (forward or backward at random, as
              far as the plan allows) until it covers gamma * n jobs, gamma ~ U(rp_lo, rp_hi)
    rebuild   the ant rules with lambda = 1 (the C_max layer): batch-grouping and start-time trails x heuristic,
              thermally eligible jobs only, the machine rule, the exact sweep; the prefix is replayed, the tail appended
"""
from types import SimpleNamespace

from .ant import construct, pick_window
from .targeted import _waste


def ant_params(p):
    """The parameters the ant reads (ant.py), from ABACParams."""
    return SimpleNamespace(alpha=p.rp_alpha, beta=p.rp_beta, k_cand=p.rp_k, p_ext=p.rp_p_ext)


def window(inst, view, rng, lo, hi):
    """(k0, k1): the batches k0 .. k1 - 1 to rebuild."""
    plan = view.plan
    K = len(plan)
    ks = sorted(view.pc["Pbatch"])
    if ks:
        c = max(ks, key=lambda k: (_waste(inst, view, k), -k))
    else:
        c = rng.randrange(K)
    target = max(2, int(round(rng.uniform(lo, hi) * inst["n"])))
    k0, k1, got = c, c + 1, len(plan[c])
    while got < target and (k0 > 0 or k1 < K):
        if k1 < K and (k0 == 0 or rng.random() < 0.5):
            got += len(plan[k1])
            k1 += 1
        else:
            k0 -= 1
            got += len(plan[k0])
    return k0, k1


def rebuild(inst, trails, rng, ap, plan, k0, k1, c_hat):
    """The ant's rebuild of batches k0 .. k1 - 1 of ``plan`` (an AntResult; no evaluation is charged here)."""
    return construct(inst, trails, 1.0, rng, ap, c_hat, (plan, k0, k1))


def scout_window(plan, n, rng, lo, hi):
    """A random window for a C-end scout (the share of its destroy-and-rebuild)."""
    return pick_window(plan, n, rng, "window", lo, hi)
