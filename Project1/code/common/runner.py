"""Shared driver for single algorithm runs (used by tjitma/run.py).

For every instance x seed it writes to <out>/<Class>/<n>Jobs/<instance>_s<seed>/ (Class = Loose,
Moderate or Tight, from the instance name or its meta data; folders of the old flat layout
<out>/<instance>_s<seed>/ are moved there when a run starts):
    result.json, front.csv
    figures/front.png            final front vs initial STBC front and dispatching rules
    figures/convergence.png      archive hypervolume vs evaluations
    figures/front_evolution.png  archive front at successive checkpoints
    figures/search_history.png   population snapshots and front growth
    solutions/<min_Cmax|knee|min_Tmax>_{gantt,thermal,batches}.png and _assignment.csv
    figures/benchmark.png        (official instances) front and weighted read-out vs the benchmark results
and a summary.csv over all runs in <out>, plus <out>/benchmark/ (tables and figures comparing all runs
with the established benchmark results in Data/; see common/benchmark.py).

A run counts as done when its result.json exists (written last).  overwrite=False keeps done runs and
runs only the others; overwrite=True runs everything again and replaces them.  summary.csv and the
benchmark comparison always cover every run in <out> made with the current algorithm settings."""
import csv
import glob
import json
import os
import re
import shutil
import time
from concurrent.futures import as_completed

from common import benchmark as bm
from common import plots
from common.dispatch import baselines
from common.evaluator import plan_feasible, prepare
from common.instances import load
from common.parallel import pool, resolve
from common.pareto import hypervolume, nondominated
from common.paths import INSTANCES, RESULTS


def expand(paths):
    out = []
    for p in paths:
        out += sorted(glob.glob(os.path.join(p, "*.json"))) if os.path.isdir(p) else [p]
    return out


def tuned_params(alg):
    """Tuned configuration of ``alg`` from the DOE, or None: the §9.3 selection rule applied to the
    confirmation results (selection.json), else the best mean RHD of confirmation or screening."""
    sel = os.path.join(RESULTS, "selection.json")
    if os.path.exists(sel):
        with open(sel) as f:
            best = json.load(f).get("best_per_alg", {}).get(alg)
        if best:
            return best["params"], f"DOE selection: {best['config']} ({best['switch']})"
    for stage in ("confirm", "screen"):
        path = os.path.join(RESULTS, "tables", f"{stage}_{alg}_summary.csv")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            best = next(csv.DictReader(f), None)
        if best is None:
            continue
        files = glob.glob(os.path.join(RESULTS, stage, alg, f"{best['config']}__{best['switch']}__*.json"))
        if files:
            with open(files[0]) as f:
                return json.load(f)["spec"]["params"], f"{stage} best: {best['config']} ({best['switch']})"
    return None


def name_of(path):
    return os.path.splitext(os.path.basename(path))[0]


def subdir(name, path=None):
    """<Class>/<n>Jobs for an instance: from an official name (20Jobs_Instance3_Tight), else from the
    meta data of its file (``path``, or looked up by name in the instance folders); "" if unknown."""
    m = bm.STEM.match(name)
    if m:
        return os.path.join(m.group(3), f"{m.group(1)}Jobs")
    if path is None or not os.path.exists(path):
        found = glob.glob(os.path.join(INSTANCES, "*", name + ".json"))
        path = found[0] if found else None
    if path:
        with open(path) as f:
            d = json.load(f)
        if d.get("meta", {}).get("thermal"):
            return os.path.join(d["meta"]["thermal"].capitalize(), f"{d['n']}Jobs")
    return ""


def run_dir(out_root, name, seed, path=None):
    return os.path.join(out_root, subdir(name, path), f"{name}_s{seed}")


def migrate_flat(out_root):
    """Move run folders of the old flat layout (<out>/<instance>_s<seed>) into <out>/<Class>/<n>Jobs/.
    Returns the number moved; a folder whose target already exists is left where it is."""
    moved = 0
    for d in sorted(glob.glob(os.path.join(out_root, "*_s[0-9]*"))):
        m = re.match(r"^(.+)_s(\d+)$", os.path.basename(d))
        if not (m and os.path.isdir(d)):
            continue
        sub = subdir(m.group(1))
        dest = os.path.join(out_root, sub, os.path.basename(d))
        if not sub or os.path.exists(dest):
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.move(d, dest)
        moved += 1
    return moved


def read_runs(out_root):
    """{(instance, seed): result dict} of every finished run folder below ``out_root``."""
    out = {}
    for p in glob.glob(os.path.join(out_root, "**", "result.json"), recursive=True):
        try:
            with open(p) as f:
                r = json.load(f)
        except (OSError, ValueError):                 # unreadable: not a finished run
            continue
        for k in ("front", "init_front"):             # JSON has no tuples; the Pareto code needs them
            r[k] = [tuple(pt) for pt in r[k]]
        out[(r["instance"], r["seed"])] = r
    return out


def differences(res, alg, budget, params, fingerprint=None, discrete=False):
    """How a stored result differs from the current settings (empty list = same settings)."""
    diff = []
    if bool(res.get("discrete", False)) != discrete:
        diff.append(f"{'discrete' if res.get('discrete') else 'continuous'} time vs "
                    f"{'discrete' if discrete else 'continuous'}")
    if res.get("alg") != alg:
        diff.append(f"algorithm {res.get('alg')} vs {alg}")
    if res.get("budget") != budget:
        diff.append(f"budget {res.get('budget')} vs {budget}")
    if res.get("params") != params:
        diff.append(f"parameters {res.get('params')} vs {params}")
    if fingerprint and res.get("fingerprint") and res["fingerprint"] != fingerprint:
        diff.append("the instance data changed")
    return diff


def summary_row(res):
    front, init = res["front"], res["init_front"]
    pts = nondominated(front + init)
    ideal = (min(p[0] for p in pts), min(p[1] for p in pts))
    nadir = (max(p[0] for p in pts), max(p[1] for p in pts))
    hv0, hv1 = hypervolume(init, ideal, nadir), hypervolume(front, ideal, nadir)
    return dict(instance=res["instance"], seed=res["seed"], evals=res["evals"], seconds=round(res["seconds"], 2),
                front_size=len(front), best_Cmax=min(c for c, _ in front), best_Tmax=min(t for _, t in front),
                init_best_Cmax=min(c for c, _ in init) if init else None,
                init_best_Tmax=min(t for _, t in init) if init else None,
                dHV_pct=round(100 * (hv1 - hv0) / hv0, 2) if hv0 > 0 else None)


def plans_feasible(res):
    """Are all archived plans feasible?  Stored by new runs; recomputed for older results; None if the
    instance file cannot be found."""
    if "all_plans_feasible" in res:
        return res["all_plans_feasible"]
    paths = glob.glob(os.path.join(INSTANCES, "*", res["instance"] + ".json"))
    if not paths:
        return None
    inst = prepare(load(paths[0]))
    return all(plan_feasible(inst, plan) for plan in res["plans"])


def run_single(alg, run_fn, history_plot, path, budget, seed, params, out_root, figures=True, ref=None,
               discrete=False):
    """One instance x seed run: search, result files and figures; returns a one-line message.
    ``ref`` = the benchmark results of this instance (or None).  result.json is written last, so
    its existence means the run is complete.  Self-contained so it can run in a worker process."""
    inst = prepare(load(path, discrete))
    color = plots.COLORS[alg]
    t0 = time.perf_counter()
    ctx = run_fn(inst, budget, seed, **params)
    secs = time.perf_counter() - t0
    folder = run_dir(out_root, inst["name"], seed, path)
    os.makedirs(folder, exist_ok=True)
    front = ctx.archive.front()
    init = ctx.stats.get("init_front", [])
    hist = dict(ctx.history)
    if "traj" in hist and len(hist["traj"]) > 5000:
        step = len(hist["traj"]) // 5000 + 1
        hist["traj"] = hist["traj"][::step]
    res = dict(alg=alg, instance=inst["name"], fingerprint=inst["fingerprint"], seed=seed, budget=budget,
               params=params, discrete=discrete, evals=ctx.evals, seconds=round(secs, 3), front=front, init_front=init,
               all_plans_feasible=all(plan_feasible(inst, e[2]) for e in ctx.archive.entries),
               stats={k: v for k, v in ctx.stats.items() if k != "init_front"},
               history=hist, trace=ctx.trace,
               plans=[[list(map(list, b)) for b in e[2]] for e in ctx.archive.entries])
    with open(os.path.join(folder, "front.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["C_max", "T_max"])
        w.writerows(front)
    row = summary_row(res)
    msg = (f"  {inst['name']:18s} seed {seed}: front {len(front):2d} points, best C_max "
           f"{row['best_Cmax']:.1f} (start {row['init_best_Cmax']}), best T_max {row['best_Tmax']:.1f} "
           f"(start {row['init_best_Tmax']}), {secs:.1f}s  -> {folder}")
    if figures:
        fig_dir = os.path.join(folder, "figures")
        reps = {}
        from common.schedule import representatives
        for lab, e in representatives(ctx.archive.entries).items():
            reps[lab.replace("_", " ")] = e[0]
        plots.plot_front(os.path.join(fig_dir, "front.png"),
                         {"init": (init, plots.COLORS["init"], "initial front (STBC)"),
                          alg: (front, color, f"{plots.NAMES[alg]} final front")},
                         f"{inst['name']}: Pareto front ({plots.NAMES[alg]}, seed {seed})",
                         rules=baselines(inst), highlight=reps)
        plots.plot_convergence(os.path.join(fig_dir, "convergence.png"),
                               {alg: (ctx.trace, color, plots.NAMES[alg])}, [init],
                               f"{inst['name']}: convergence")
        plots.plot_front_evolution(os.path.join(fig_dir, "front_evolution.png"), ctx.trace, init,
                                   f"{inst['name']}: front evolution", color)
        history_plot(os.path.join(fig_dir, "search_history.png"), ctx.history, front,
                     f"{inst['name']}: {plots.NAMES[alg]} search history")
        plots.solution_figures(os.path.join(folder, "solutions"), inst, ctx.archive.entries)
        if bm.status(ref) == "compared":
            bm.plot_run(os.path.join(fig_dir, "benchmark.png"), inst["name"], alg, ref, front)
    tmp = os.path.join(folder, "result.json.tmp")
    with open(tmp, "w") as f:
        json.dump(res, f)
    os.replace(tmp, os.path.join(folder, "result.json"))        # complete: mark the run as done
    return msg


def run_and_report(alg, run_fn, history_plot, inst_paths, budget, seeds, params, out_root, figures=True,
                   workers=None, benchmark=False, overwrite=False, discrete=False):
    """Run every instance x seed; runs are spread over ``workers`` processes (None -> all logical
    processors).  ``run_fn`` and ``history_plot`` must be module-level functions (picklable).

    overwrite=False: runs that already have a result in ``out_root`` are kept and only the others are
    run (an existing result made with other settings stops the run: use another folder or overwrite);
    overwrite=True: every run is made again and replaces its old result.
    benchmark=True also compares the results with the benchmark workbooks in Data/."""
    os.makedirs(out_root, exist_ok=True)
    moved = migrate_flat(out_root)
    if moved:
        print(f"moved {moved} run folder(s) of the old flat layout into <Class>/<n>Jobs subfolders of {out_root}")
    jobs = [(path, seed) for path in expand(inst_paths) for seed in seeds]
    have = read_runs(out_root)
    done = [j for j in jobs if (name_of(j[0]), j[1]) in have]
    if overwrite:
        todo = jobs
        if done:
            print(f"OVERWRITE: {len(done)} existing result(s) in {out_root} will be replaced")
    else:
        stale = []
        for path, seed in done:
            with open(path) as f:
                fp = json.load(f).get("fingerprint")
            d = differences(have[(name_of(path), seed)], alg, budget, params, fp, discrete)
            if d:
                stale.append(f"{name_of(path)} seed {seed}: {'; '.join(d)}")
        if stale:
            raise SystemExit(f"{len(stale)} of the {len(done)} existing result(s) in {out_root} were made with "
                             f"other settings than the current ones, so they are neither reused nor overwritten:\n  "
                             + "\n  ".join(stale[:5]) + ("\n  ..." if len(stale) > 5 else "")
                             + "\nUse another TAG, or set OVERWRITE = True to replace them.")
        todo = [j for j in jobs if j not in done]
    # largest instances first so the pool does not end with a few big runs on otherwise idle cores
    todo.sort(key=lambda j: -os.path.getsize(j[0]))
    workers = max(1, min(resolve(workers), len(todo)))
    kept = 0 if overwrite else len(done)
    print(f"{len(jobs)} requested run(s): {len(todo)} to run"
          + (f", {kept} already done and kept (OVERWRITE = True runs them again)" if kept else "")
          + (f", {workers} worker(s)" if todo else ""))
    bench = bm.load() if benchmark else {}
    ref_of = lambda path: bench.get(name_of(path))
    if todo and workers == 1:
        for path, seed in todo:
            print(run_single(alg, run_fn, history_plot, path, budget, seed, params, out_root, figures,
                             ref_of(path), discrete), flush=True)
    elif todo:
        with pool(workers) as ex:
            futs = [ex.submit(run_single, alg, run_fn, history_plot, path, budget, seed, params, out_root,
                              figures, ref_of(path), discrete) for path, seed in todo]
            for f in as_completed(futs):
                print(f.result(), flush=True)
    # summary and benchmark comparison over every run in the folder made with the current settings
    runs = read_runs(out_root)
    mine = {k: r for k, r in runs.items() if not differences(r, alg, budget, params, discrete=discrete)}
    if len(mine) < len(runs):
        print(f"note: {len(runs) - len(mine)} result(s) in {out_root} were made with other settings; "
              f"they stay on disk and are not part of the summary")
    summary = [summary_row(mine[k]) for k in sorted(mine, key=lambda k: (bm.natural(k[0]), k[1]))]
    if summary:
        with open(os.path.join(out_root, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0]))
            w.writeheader()
            w.writerows(summary)
    if benchmark and mine:
        if figures:                                    # per-run figure for results made without the benchmark
            for (g, seed), r in mine.items():
                fig = os.path.join(run_dir(out_root, g, seed), "figures", "benchmark.png")
                if bm.status(bench.get(g)) == "compared" and not os.path.exists(fig):
                    bm.plot_run(fig, g, alg, bench[g], r["front"])
        bm.summarize(out_root, alg, bench, {k: dict(front=r["front"], init=r["init_front"], feasible=plans_feasible(r),
                                                   seconds=r["seconds"])
                                            for k, r in mine.items()}, figures)
    return summary
