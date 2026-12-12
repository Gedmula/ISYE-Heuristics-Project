"""Does Lc need its own size multiplier inside the phase-2 design?  (run from code/:  python doe_rsm/lc_check.py)

Lc is the number of candidates asked of gen_candidates per local-search step; duplicates are dropped, so a list can
come back shorter than Lc.  Lc needs a size multiplier only if the top of its phase-2 range exceeds the candidate
neighbourhood of some instance size, i.e. the number of distinct moves the generators can reach from a schedule.

TJIT-MA is run at the phase-2 centre with Lc at the top of its range on one job-data replicate per size (3 classes).
Every 15th local-search step, the schedule's neighbourhood is measured by asking for 2,000 candidates, and the list
length is measured for a ladder of Lc values.  Writes results/doe_rsm/<phase>/lc_check.csv and prints the verdict.
"""
import os
import random
import statistics as st
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import ls                                            # noqa: E402
from common.instances import load                                # noqa: E402
from doe_rsm import config as cfg                                # noqa: E402
from doe_rsm.design import decode                         # noqa: E402
from tjitma import algorithm                                     # noqa: E402

LADDER = (8, 16, 24, 40, 64, 96, 150, 192)
ASK_ALL = 2000
BUDGET = 40_000
_orig = ls.gen_candidates


PHASE = cfg.PHASE if cfg.PHASE in cfg.RSM_PHASES else "phase2"
RANGES, SIZES = cfg.RSM_PHASES[PHASE]["ranges"], cfg.RSM_PHASES[PHASE]["sizes"]


def _probe(args):
    path, n = args
    lc_hi = RANGES["Lc"][1]
    states, calls = [], [0]

    def wrap(inst, S, k, pT, rng, eps_r=0.15):
        out = _orig(inst, S, k, pT, rng, eps_r)
        if k > 1:
            calls[0] += 1
            if calls[0] % 15 == 0:
                r = {K: len(_orig(inst, S, K, pT, random.Random(calls[0]), eps_r)) for K in LADDER}
                r["reachable"] = len(_orig(inst, S, ASK_ALL, pT, random.Random(-calls[0]), eps_r))
                states.append(r)
        return out
    ls.gen_candidates = wrap
    params = dict(decode({}, PHASE), Lc=lc_hi)
    algorithm.run(load(path), BUDGET, 7, **params)
    return n, states


def main():
    lc_hi = RANGES["Lc"][1]
    jobs = [(os.path.join(cfg.INSTANCES, f"TR{n}J_R1_{c}.json"), n)
            for n in SIZES for c in ("Loose", "Moderate", "Tight")]
    agg = {}
    with Pool(min(cfg.WORKERS, len(jobs))) as p:
        for n, s in p.imap_unordered(_probe, jobs):
            agg.setdefault(n, []).extend(s)
    rows = []
    for n in sorted(agg):
        S = agg[n]
        reach = sorted(r["reachable"] for r in S)
        q = lambda p: reach[int(p * (len(reach) - 1))]          # noqa: E731
        row = dict(n=n, states=len(S), reachable_min=reach[0], reachable_p10=q(0.1), reachable_median=q(0.5),
                   reachable_p90=q(0.9), Lc_top=lc_hi, exceeds=lc_hi > q(0.1))
        row.update({f"distinct_at_Lc{K}": round(st.mean(r[K] for r in S), 1) for K in LADDER})
        rows.append(row)
    os.makedirs(cfg.out_dir(PHASE), exist_ok=True)
    from doe_rsm.analyze import write
    write(os.path.join(cfg.out_dir(PHASE), "lc_check.csv"), rows)
    for r in rows:
        print(f"n = {r['n']:3d}: neighbourhood p10 {r['reachable_p10']}, median {r['reachable_median']} "
              f"(min {r['reachable_min']}); list length at Lc = {lc_hi}: {r.get(f'distinct_at_Lc{lc_hi}', '?')}")
    need = [r["n"] for r in rows if r["exceeds"]]
    print(f"Lc top {lc_hi} exceeds the neighbourhood (10th percentile) at n = {need}: own multiplier needed"
          if need else f"Lc top {lc_hi} is inside the neighbourhood at every size: no Lc multiplier "
                       f"({PHASE})")


if __name__ == "__main__":
    main()
