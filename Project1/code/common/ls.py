"""Local search (Algorithm_Design.md §6.2, §7, §5.2).

local_search(mode='tabu')     PARETO-TABU-LS, selection rule (40a)-(40b)
local_search(mode='descent')  memoryless Pareto descent (40c)
intensify(lex='C'|'T')        extreme-point intensification (27b)-(27c), tabu or descent
"""
from common.evaluator import EPS
from common.moves import front_pT, gen_candidates
from common.pareto import dominates, nondominated_sort
from common.tabu import TabuMemory


def _choose_pareto(ctx, cur_f, evaluated):
    """(40a) / (40c): returns (entry, improving?)."""
    A = ctx.archive
    dom = [e for e in evaluated if dominates(e[1], cur_f)]
    if dom:
        return max(dom, key=lambda e: (A.contribution(e[1]), -A.delta_bar(e[1]))), True
    if not evaluated:
        return None, False
    ranks = nondominated_sort([e[1] for e in evaluated])
    nd = [e for e, r in zip(evaluated, ranks) if r == 0]
    return min(nd, key=lambda e: (A.delta_bar(e[1]), -A.contribution(e[1]))), False


def local_search(ctx, S, mode, iters, Lc, theta=0.5, eps_r=0.15, p_min=0.2, memory=None):
    """Pareto local search from schedule S. mode in {'tabu', 'descent'}. Returns best schedule."""
    inst, rng, A = ctx.inst, ctx.rng, ctx.archive
    mem = None
    if mode == "tabu":
        mem = memory or TabuMemory(inst["n"], theta, rng, reactive=False)
    cur, visited = S, [S]
    for _ in range(iters):
        pT = front_pT(A, cur.f, p_min)
        cands = gen_candidates(inst, cur, Lc, pT, rng, eps_r)
        if not cands:
            break
        evaluated = []
        for c in cands:
            f, w, entered = ctx.eval_cand(cur, c)
            if mem is None or entered or not mem.is_tabu(c):
                evaluated.append((c, f, w, entered))
        choice, improving = _choose_pareto(ctx, cur.f, evaluated)
        if choice is None or (mode == "descent" and not improving):
            break
        half = 0.5 * sum(cur.P) / cur.K
        cur = ctx.rebuild(choice[0].plan)
        visited.append(cur)
        if mem is not None:
            mem.add(choice[0], half)
            mem.tick()
    ranks = nondominated_sort([v.f for v in visited])
    best = [v for v, r in zip(visited, ranks) if r == 0]
    return max(best, key=lambda v: (A.contribution(v.f), -A.delta_bar(v.f)))


def intensify(ctx, S, lex, mode, iters, Lc, theta=0.5, eps_r=0.15):
    """Lexicographic search from an extreme point (27b), stopping at the lower bound (27c)."""
    inst, rng = ctx.inst, ctx.rng
    key = (lambda f: (f[0], f[1])) if lex == "C" else (lambda f: (f[1], f[0]))
    lb = inst["LB_C"] if lex == "C" else inst["LB_T"]
    pT = 0.0 if lex == "C" else 1.0
    mem = TabuMemory(inst["n"], theta, rng) if mode == "tabu" else None
    cur = best = S
    for _ in range(iters):
        if key(best.f)[0] <= lb + EPS:
            ctx.bump("lb_reached_" + lex)
            break
        cands = gen_candidates(inst, cur, Lc, pT, rng, eps_r)
        evaluated = []
        for c in cands:
            f, w, entered = ctx.eval_cand(cur, c)
            if mem is None or entered or not mem.is_tabu(c):
                evaluated.append((c, f))
        if not evaluated:
            break
        c, f = min(evaluated, key=lambda e: key(e[1]))
        if mem is None and key(f) >= key(cur.f):
            break
        half = 0.5 * sum(cur.P) / cur.K
        cur = ctx.rebuild(c.plan)
        if key(cur.f) < key(best.f):
            best = cur
        if mem is not None:
            mem.add(c, half)
            mem.tick()
    return best


def intensify_extremes(ctx, mode, iters, Lc, theta=0.5):
    """Run intensify from both ends of the archive (mode 'tabu' | 'descent' | 'off')."""
    if mode == "off" or len(ctx.archive) == 0:
        return
    ends = [("C", ctx.archive.entries[0][2]), ("T", ctx.archive.entries[-1][2])]
    for lex, plan in ends:
        intensify(ctx, ctx.rebuild(plan), lex, mode, iters, Lc, theta)
