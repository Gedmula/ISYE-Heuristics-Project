"""Redraw the result figures from the saved results, without running any search, so that every figure
carries the current method names (common/plots.NAMES).  Settings below; no command-line arguments.

    python replot.py

Runs (RUN_FIGURES): the folder is first brought into the instance layout of common/runner.py (run folders of
the earlier <instance>_s<seed> layout are moved to <Class>/<n>Jobs/<instance>/seeds/seed<k>.json and their
per-seed figures removed).  Then, for every instance, its best seed is picked and only that seed's outputs are
drawn in the instance folder: seeds.csv, front.csv, figures/ (front, convergence, front evolution, search
history, benchmark) and solutions/ (Gantt, thermal and batch figures and the assignment table of the
min-C_max, knee and min-T_max solutions), whether or not they existed before.

The DOE figures are drawn from the stored tables, which are left as they are; the benchmark and comparison
steps re-make their tables from the stored runs, with the same numbers."""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import benchmark as bm                          # noqa: E402
from common import plots                                   # noqa: E402
from common.paths import RESULTS, RUNS                     # noqa: E402
from common.runner import migrate_layout, plans_feasible, read_runs, report_instances   # noqa: E402

OFFICIAL = os.path.join(RUNS, "tjitma", "iise")   # the official 10-seed batch
ALG = "tjitma"
RUN_FIGURES = True     # per instance, best seed: tables, figures and solution figures
BENCHMARK = True       # the benchmark summary figures in OFFICIAL/benchmark
DOE = True             # screening and confirmation figures in results/figures
WORKERS = 16            # parallel processes for the per-instance figures; None -> all logical processors
_BENCH = None


def bench():
    global _BENCH
    if _BENCH is None:
        _BENCH = bm.load()
    return _BENCH


def stored_rows(stage):
    """The run table of a DOE stage as written when the stage was analysed.  Re-analysing would measure RHD
    against the reference fronts as they are now, which grew with every later stage."""
    def num(v):
        for cast in (int, float):
            try:
                return cast(v)
            except ValueError:
                pass
        return v
    with open(os.path.join(RESULTS, "tables", f"{stage}_runs.csv")) as f:
        return [{k: num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def doe_figures():
    from doe import pipeline as P
    from doe.config import GRIDS
    from doe.figures import fig_confirm, fig_screen
    fdir = os.path.join(RESULTS, "figures")
    rows = stored_rows("screen")
    for alg in sorted({r["alg"] for r in rows} & set(GRIDS)):
        ar = [r for r in rows if r["alg"] == alg]
        fig_screen(ar, P.summarize(ar, ["config"] + list(GRIDS[alg]) + ["switch"]), alg, list(GRIDS[alg]), fdir)
    rows = stored_rows("confirm")
    allr = P.load_results(False)
    fig_confirm(rows, P.summarize(rows, ["alg", "config", "switch"]), P.load_results(False, "confirm"),
                lambda r: P.reference(False, r["spec"]["instance"], r["spec"]["instance_path"], allr),
                P.front_metrics, fdir)
    print("DOE figures in", fdir)


def main():
    if RUN_FIGURES:
        moved = migrate_layout(OFFICIAL)
        if moved:
            print(f"moved {moved} run(s) of the earlier layout into <Class>/<n>Jobs/<instance>/seeds/ of {OFFICIAL}")
        runs = read_runs(OFFICIAL)
        print(f"{len(runs)} runs of {len({g for g, _ in runs})} instances in {OFFICIAL}")
        report_instances(OFFICIAL, ALG, plots.plot_ga_history, runs, bench(), figures=True, workers=WORKERS,
                         log=lambda m: print(m, flush=True))
    if BENCHMARK:
        runs = read_runs(OFFICIAL)
        bm.summarize(OFFICIAL, ALG, bench(),
                     {k: dict(front=r["front"], init=r["init_front"], feasible=plans_feasible(r),
                              seconds=r["seconds"]) for k, r in runs.items()}, True)
    if DOE:
        doe_figures()


if __name__ == "__main__":
    main()
