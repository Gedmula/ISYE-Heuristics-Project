"""Dispatching-rule baselines (Algorithm_Design.md §4, §9): SPT, EDD, MWKR, ATC, CR, WINQ.

Static list versions: jobs are ordered by the rule; Stage 1 machine = earliest completion (ECT)
under list scheduling; Stage 2 batches are filled next-fit by capacity in order of Stage 1
completion.  Each plan is decoded twice:  ASAP (Stage 1 as early as possible, as in the IISE
baseline) and TJIT.  Thermal feasibility is reported for both."""
import math

from common.evaluator import prepare, sweep
from common.tjit import decode

RULES = ("SPT", "EDD", "MWKR", "ATC", "CR", "WINQ")


def rule_order(inst, rule, k_atc=2.0):
    n = inst["n"]
    tot = [inst["p1min"][j] + inst["p2"][j] for j in range(n)]
    pbar = sum(tot) / n
    keys = {
        "SPT": lambda j: tot[j],
        "EDD": lambda j: inst["d"][j],
        "MWKR": lambda j: -tot[j],
        "ATC": lambda j: -(1.0 / tot[j]) * math.exp(-max(inst["d"][j] - tot[j], 0.0) / (k_atc * pbar)),
        "CR": lambda j: inst["d"][j] / tot[j],
        "WINQ": lambda j: inst["p2"][j],
    }
    return sorted(range(n), key=lambda j: (keys[rule](j), j))


def rule_plan(inst, order):
    m, Q, p1, s = inst["m"], inst["Q"], inst["p1"], inst["s"]
    R = [0.0] * m
    done = []
    for j in order:                                   # ECT list scheduling at Stage 1
        mm = min(range(m), key=lambda x: (R[x] + p1[j][x], x))
        R[mm] += p1[j][mm]
        done.append((R[mm], j, mm))
    done.sort()
    plan, cur, size = [], (), 0
    for _, j, mm in done:                             # next-fit batching by Stage 1 completion
        if cur and size + s[j] > Q:
            plan.append(cur)
            cur, size = (), 0
        cur += ((j, mm),)
        size += s[j]
    plan.append(cur)
    return tuple(plan)


def baselines(inst):
    """Rows: rule, ASAP (cmax, tmax, feasible), TJIT (cmax, tmax, feasible)."""
    prepare(inst)
    rows = []
    for rule in RULES:
        plan = rule_plan(inst, rule_order(inst, rule))
        asap = decode([list(b) for b in plan], inst, jit=False)
        S = sweep(inst, plan)
        rows.append(dict(rule=rule, asap_cmax=asap["cmax"], asap_tmax=asap["tmax"],
                         asap_feasible=asap["feasible"], tjit_cmax=S.cmax, tjit_tmax=S.tmax,
                         tjit_feasible=S.feasible))
    return rows
