"""Exact Pareto fronts with the MILP (epsilon-constraint method, HiGHS).  All settings are in
milp/config.py.

    python milp/run.py
Outputs: <OUT>/milp/<TAG>/<Class>/<n>Jobs/<instance>/ and <OUT>/milp/<TAG>/summary.csv
(see milp/driver.py)."""
import os
import sys
import time
from concurrent.futures import as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import benchmark as bm                               # noqa: E402
from common.parallel import pool, resolve                        # noqa: E402
from common.runner import expand, name_of, read_runs             # noqa: E402
import milp.config as cfg                                         # noqa: E402
from milp.driver import (compare_row, print_summary, read_results, solve_instance,   # noqa: E402
                         write_summary)

SETTINGS = ("TIME_LIMIT", "POINT_LIMIT", "STEP", "REL_GAP", "ABS_GAP", "THREADS", "WARM_START")


def tjitma_results():
    """{instance: (front, plans)} of the TJIT-MA runs in cfg.TJITMA_RUNS (lowest seed)."""
    if not (cfg.TJITMA_RUNS and os.path.isdir(cfg.TJITMA_RUNS)):
        return {}
    out = {}
    for (g, seed), r in sorted(read_runs(cfg.TJITMA_RUNS).items(), key=lambda x: -x[0][1]):
        out[g] = (r["front"], r.get("plans", []))
    return out


def main():
    settings = {k: getattr(cfg, k) for k in SETTINGS}
    out = os.path.join(cfg.OUT, "milp", cfg.TAG or time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    paths = expand(cfg.INSTANCES)
    have = read_results(out)
    todo = paths if cfg.OVERWRITE else [p for p in paths if name_of(p) not in have]
    kept = len(paths) - len(todo)
    stale = [g for g in map(name_of, paths) if g in have and have[g].get("settings") != settings]
    print(f"MILP epsilon-constraint fronts, settings {settings}")
    print(f"{len(paths)} instance(s): {len(todo)} to solve"
          + (f", {kept} already solved and kept (OVERWRITE = True solves them again)" if kept else ""))
    if stale and not cfg.OVERWRITE:
        print(f"note: {len(stale)} kept result(s) were made with other settings: {', '.join(stale[:4])}"
              f"{' ...' if len(stale) > 4 else ''}")
    bp = tjitma_results() if (cfg.WARM_START or cfg.COMPARE) else {}
    bench = bm.load() if cfg.COMPARE else {}
    if cfg.COMPARE:
        print(f"comparison: TJIT-MA results for {sum(name_of(p) in bp for p in paths)} of {len(paths)} instance(s) "
              f"(from {cfg.TJITMA_RUNS}), benchmark for {sum(name_of(p) in bench for p in paths)}")

    def args(p):
        g = name_of(p)
        starts = bp[g][1] if cfg.WARM_START and g in bp else []
        return (p, settings, out, starts, cfg.FIGURES, bp[g][0] if cfg.COMPARE and g in bp else None,
                bench.get(g))

    todo.sort(key=lambda p: -os.path.getsize(p))           # largest first
    workers = max(1, min(resolve(cfg.WORKERS), len(todo))) if todo else 0
    if workers == 1:
        for p in todo:
            print(solve_instance(*args(p)), flush=True)
    elif todo:
        print(f"{workers} worker(s)")
        with pool(workers) as ex:
            futs = [ex.submit(solve_instance, *args(p)) for p in todo]
            for f in as_completed(futs):
                print(f.result(), flush=True)
    res = read_results(out)
    rows = [compare_row(res[g], bp.get(g, (None,))[0] if cfg.COMPARE else None, bench.get(g))
            for g in sorted(res, key=bm.natural)]
    if rows:
        print_summary(rows)
        print(f"summary: {write_summary(out, rows)}")
    print(f"results in {out}")


if __name__ == "__main__":
    main()
