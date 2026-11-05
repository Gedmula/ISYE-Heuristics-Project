"""Redraw the result figures from the saved results, without running any search, so that every figure
carries the current method names (common/plots.NAMES).  Settings below; no command-line arguments.

    python replot.py

Only figures that already exist are redrawn.  The DOE figures are drawn from the stored tables, which
are left as they are; the benchmark and comparison steps re-make their tables from the stored runs, with
the same numbers."""
import csv
import glob
import json
import os
import sys
from concurrent.futures import as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import benchmark as bm                          # noqa: E402
from common import plots                                   # noqa: E402
from common.dispatch import baselines                      # noqa: E402
from common.evaluator import prepare, sweep                 # noqa: E402
from common.instances import load                          # noqa: E402
from common.parallel import pool, resolve                  # noqa: E402
from common.paths import INSTANCES, RESULTS, RUNS                    # noqa: E402
from common.runner import plans_feasible, read_runs        # noqa: E402
from common.schedule import representatives                # noqa: E402

OFFICIAL = os.path.join(RUNS, "tjitma", "iise")   # the official 10-seed batch
ALG = "tjitma"
RUN_FIGURES = True     # per-run figures: front, convergence, front evolution, search history, benchmark
BENCHMARK = True       # the benchmark summary figures in OFFICIAL/benchmark
DOE = True             # screening and confirmation figures in results/figures
WORKERS = 8            # parallel processes for the per-run figures; None -> all logical processors
_BENCH = None


def bench():
    global _BENCH
    if _BENCH is None:
        _BENCH = bm.load()
    return _BENCH


def redraw_run(folder, alg=ALG, new=False):
    """Redraw the figures/ of one run folder from its result.json (the solutions/ plots carry no name).
    new=True draws them for a run that has none yet: the benchmark figure and the solutions/ plots too.
    A discrete-time run is drawn with its windows rounded down, as it was run."""
    with open(os.path.join(folder, "result.json")) as f:
        res = json.load(f)
    path = glob.glob(os.path.join(INSTANCES, "*", res["instance"] + ".json"))[0]
    inst = prepare(load(path, res.get("discrete", False)))
    dt = ", discrete time" if res.get("discrete") else ""
    fig_dir = os.path.join(folder, "figures")
    color, name = plots.COLORS[alg], plots.NAMES[alg]
    pts = lambda f: [tuple(p) for p in f]                  # JSON stores points as lists
    front, init = pts(res["front"]), pts(res["init_front"])
    trace = [(e, x, pts(f)) for e, x, f in res["trace"]]
    tup = lambda plan: tuple(tuple(tuple(x) for x in b) for b in plan)
    entries = [[tuple(sweep(inst, tup(plan)).f), None, tup(plan)] for plan in res["plans"]]
    reps = {lab.replace("_", " "): e[0] for lab, e in representatives(entries).items()}
    plots.plot_front(os.path.join(fig_dir, "front.png"),
                     {"init": (init, plots.COLORS["init"], "initial front (STBC)"),
                      alg: (front, color, f"{name} final front")},
                     f"{inst['name']}: Pareto front ({name}, seed {res['seed']}{dt})",
                     rules=baselines(inst), highlight=reps)
    plots.plot_convergence(os.path.join(fig_dir, "convergence.png"), {alg: (trace, color, name)}, [init],
                           f"{inst['name']}: convergence{dt}")
    plots.plot_front_evolution(os.path.join(fig_dir, "front_evolution.png"), trace, init,
                               f"{inst['name']}: front evolution{dt}", color)
    plots.plot_ga_history(os.path.join(fig_dir, "search_history.png"), res["history"], front,
                          f"{inst['name']}: {name} search history{dt}")
    if new:
        plots.solution_figures(os.path.join(folder, "solutions"), inst, entries)
    if new or os.path.exists(os.path.join(fig_dir, "benchmark.png")):
        ref = bench().get(res["instance"])
        if bm.status(ref) == "compared":
            bm.plot_run(os.path.join(fig_dir, "benchmark.png"), res["instance"], alg, ref, front)
    return folder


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
        folders = sorted(os.path.dirname(d) for d in glob.glob(os.path.join(OFFICIAL, "*", "*", "*_s*", "figures")))
        print(f"redrawing the figures of {len(folders)} runs in {OFFICIAL}")
        with pool(max(1, min(resolve(WORKERS), len(folders)))) as ex:
            for k, f in enumerate(as_completed([ex.submit(redraw_run, d) for d in folders]), 1):
                f.result()
                if k % 25 == 0 or k == len(folders):
                    print(f"  {k}/{len(folders)}", flush=True)
    if BENCHMARK:
        runs = read_runs(OFFICIAL)
        bm.summarize(OFFICIAL, ALG, bench(),
                     {k: dict(front=r["front"], init=r["init_front"], feasible=plans_feasible(r),
                              seconds=r["seconds"]) for k, r in runs.items()}, True)
    if DOE:
        doe_figures()


if __name__ == "__main__":
    main()
