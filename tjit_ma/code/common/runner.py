"""Shared driver for single algorithm runs (used by tjitma/run.py; replot.py redraws with the same code).

Layout: one folder per instance, <out>/<Class>/<n>Jobs/<instance>/ (Class = Loose, Moderate or Tight, from the
instance name or its meta data), holding its seeds together and the outputs of its best seed only:
    seeds/seed<k>.json           the raw result of each seed (front, plans, trace, history, settings)
    seeds.csv                    one row per seed: front size, best C_max / T_max, hypervolume, RHD, time;
                                 "best" marks the seed whose outputs are below
    front.csv                    the best seed's Pareto front
    figures/front.png            final front vs initial STBC front and dispatching rules
    figures/convergence.png      archive hypervolume vs evaluations
    figures/front_evolution.png  archive front at successive checkpoints
    figures/search_history.png   population snapshots and front growth
    figures/benchmark.png        (official instances) front and weighted read-out vs the benchmark results
    solutions/<min_Cmax|knee|min_Tmax>_{gantt,thermal,batches}.png and _assignment.csv
and over all instances in <out>: summary.csv (one row per instance x seed), best_seeds.csv (one row per
instance) and benchmark/ (all runs vs the established benchmark results in Data/; see common/benchmark.py).

Best seed of an instance: the largest hypervolume, measured in one box for all its seeds (ideal and nadir of
the union of their final fronts, the nadir also over their initial fronts), i.e. the smallest RHD against the
best front any seed found; runs with an infeasible plan only if no seed is feasible; ties go to the lower seed.
The best seed is known only when every seed has finished, so the instance outputs are written after the runs.

A run counts as done when its seeds/seed<k>.json exists (written last).  overwrite=False keeps done runs and
runs only the others; overwrite=True runs everything again and replaces them.  summary.csv and the benchmark
comparison always cover every run in <out> made with the current algorithm settings.  Run folders of the
earlier layouts (<out>/<instance>_s<seed>/ and <out>/<Class>/<n>Jobs/<instance>_s<seed>/) are moved into this
one when a run starts: their result.json becomes seeds/seed<k>.json, their per-seed figures are removed."""
import csv
import glob
import json
import os
import re
import shutil
import stat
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


def instance_dir(out_root, name, path=None):
    return os.path.join(out_root, subdir(name, path), name)


def seed_file(out_root, name, seed, path=None):
    return os.path.join(instance_dir(out_root, name, path), "seeds", f"seed{seed}.json")


def migrate_layout(out_root):
    """Move run folders of the earlier layouts (<out>/<instance>_s<seed>/ and <out>/<Class>/<n>Jobs/
    <instance>_s<seed>/) into <out>/<Class>/<n>Jobs/<instance>/seeds/seed<seed>.json.  Only result.json is
    kept: the per-seed front.csv, figures/ and solutions/ are removed (the instance outputs are drawn for the
    best seed).  Returns the number moved; a folder whose target already exists, or whose instance class is
    unknown, is left where it is."""
    moved, left = 0, []
    for res in sorted(glob.glob(os.path.join(out_root, "**", "*_s[0-9]*", "result.json"), recursive=True)):
        d = os.path.dirname(res)
        m = re.match(r"^(.+)_s(\d+)$", os.path.basename(d))
        if not m or not subdir(m.group(1)):
            continue
        dest = seed_file(out_root, m.group(1), int(m.group(2)))
        if os.path.exists(dest):
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.move(res, dest)
        moved += 1
    # the old run folders whose result now lives in seeds/: remove them (front.csv, figures/, solutions/)
    for d in sorted(glob.glob(os.path.join(out_root, "**", "*_s[0-9]*"), recursive=True)):
        m = re.match(r"^(.+)_s(\d+)$", os.path.basename(d))
        if (m and os.path.isdir(d) and not os.path.exists(os.path.join(d, "result.json")) and subdir(m.group(1))
                and os.path.exists(seed_file(out_root, m.group(1), int(m.group(2))))):
            if not _remove_tree(d):
                left.append(d)
    if left:
        print(f"note: {len(left)} emptied old run folder(s) could not be removed now (in use?); they are removed "
              f"on the next run or replot, e.g. {left[0]}")
    return moved


def _remove_tree(d, tries=4):
    """shutil.rmtree that also removes read-only files and folders (Windows refuses to delete them: the attribute
    is cleared first), with a few retries for a folder that stays locked for a moment (file watchers, indexing)."""
    def clear_and_retry(func, path, _exc):
        os.chmod(path, stat.S_IWRITE)
        func(path)
    for k in range(tries):
        try:
            shutil.rmtree(d, onexc=clear_and_retry)
        except OSError:
            pass
        if not os.path.exists(d):
            return True
        time.sleep(0.2 * (k + 1))
    return False


def read_runs(out_root):
    """{(instance, seed): result dict} of every finished run below ``out_root``."""
    out = {}
    for p in glob.glob(os.path.join(out_root, "**", "seeds", "seed*.json"), recursive=True):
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


def run_single(alg, run_fn, path, budget, seed, params, out_root, discrete=False):
    """One instance x seed run: search and its raw result seeds/seed<k>.json (written last, so its existence
    means the run is complete); returns a one-line message.  Self-contained so it can run in a worker process.
    The figures and tables are drawn per instance, for its best seed, once all its seeds are done."""
    inst = prepare(load(path, discrete))
    t0 = time.perf_counter()
    ctx = run_fn(inst, budget, seed, **params)
    secs = time.perf_counter() - t0
    out = seed_file(out_root, inst["name"], seed, path)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    front = ctx.archive.front()
    init = ctx.stats.get("init_front", [])
    hist = dict(ctx.history)
    if "traj" in hist and len(hist["traj"]) > 5000:
        step = len(hist["traj"]) // 5000 + 1
        hist["traj"] = hist["traj"][::step]
    res = dict(alg=alg, instance=inst["name"], instance_path=os.path.abspath(path), fingerprint=inst["fingerprint"],
               seed=seed, budget=budget, params=params, discrete=discrete, evals=ctx.evals, seconds=round(secs, 3),
               front=front, init_front=init,
               all_plans_feasible=all(plan_feasible(inst, e[2]) for e in ctx.archive.entries),
               stats={k: v for k, v in ctx.stats.items() if k != "init_front"},
               history=hist, trace=ctx.trace,
               plans=[[list(map(list, b)) for b in e[2]] for e in ctx.archive.entries])
    row = summary_row(res)
    msg = (f"  {inst['name']:18s} seed {seed}: front {len(front):2d} points, best C_max "
           f"{row['best_Cmax']:.1f} (start {row['init_best_Cmax']}), best T_max {row['best_Tmax']:.1f} "
           f"(start {row['init_best_Tmax']}), {secs:.1f}s")
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f)
    os.replace(tmp, out)                                         # complete: mark the run as done
    return msg


# ============================================================================ per instance: the best seed
def rank_seeds(results):
    """results {seed: result} of one instance -> (best seed, one row per seed).  Every seed is measured in one
    box: ideal and nadir of the union of the final fronts, the nadir also over the initial fronts; RHD is the
    hypervolume deficit against the best front of all seeds (union)."""
    ref = nondominated([tuple(p) for r in results.values() for p in r["front"]])
    box = ref + nondominated([tuple(p) for r in results.values() for p in r["init_front"]])
    ideal = (min(p[0] for p in ref), min(p[1] for p in ref))
    nadir = (max(p[0] for p in box), max(p[1] for p in box))
    hv_ref = hypervolume(ref, ideal, nadir)
    rows = []
    for s in sorted(results):
        r = results[s]
        hv = hypervolume([tuple(p) for p in r["front"]], ideal, nadir)
        rows.append(dict(seed=s, feasible=r.get("all_plans_feasible"), front_size=len(r["front"]),
                         best_Cmax=min(c for c, _ in r["front"]), best_Tmax=min(t for _, t in r["front"]),
                         HV=hv, RHD=100 * (hv_ref - hv) / hv_ref if hv_ref > 0 else 0.0,
                         seconds=round(r["seconds"], 2)))
    ok = [x for x in rows if x["feasible"] is not False] or rows
    best = min(ok, key=lambda x: (x["RHD"], x["seed"]))["seed"]
    for x in rows:
        x["best"] = "best" if x["seed"] == best else ""
    return best, rows


def instance_path(res):
    p = res.get("instance_path")
    if p and os.path.exists(p):
        return p
    found = glob.glob(os.path.join(INSTANCES, "*", res["instance"] + ".json"))
    if not found:
        raise FileNotFoundError(f"instance file of {res['instance']} not found under {INSTANCES}")
    return found[0]


def draw_best(folder, res, alg, history_plot, ref=None, n_seeds=None):
    """figures/ and solutions/ of one instance, from the stored result of its best seed (any earlier figures of
    the instance are removed first, so nothing of another seed is left).  A discrete-time run is drawn with its
    windows rounded down, as it was run."""
    from common.evaluator import sweep
    from common.schedule import representatives
    inst = prepare(load(instance_path(res), res.get("discrete", False)))
    for sub in ("figures", "solutions"):
        shutil.rmtree(os.path.join(folder, sub), ignore_errors=True)
    fig_dir = os.path.join(folder, "figures")
    color, name = plots.COLORS[alg], plots.NAMES[alg]
    tag = f"seed {res['seed']}" + (f", best of {n_seeds}" if n_seeds else "")
    dt = ", discrete time" if res.get("discrete") else ""
    pts = lambda f: [tuple(p) for p in f]                      # JSON stores points as lists
    front, init = pts(res["front"]), pts(res["init_front"])
    trace = [(e, x, pts(f)) for e, x, f in res["trace"]]
    tup = lambda plan: tuple(tuple(tuple(x) for x in b) for b in plan)
    entries = [[tuple(sweep(inst, tup(plan)).f), None, tup(plan)] for plan in res["plans"]]
    reps = {lab.replace("_", " "): e[0] for lab, e in representatives(entries).items()}
    plots.plot_front(os.path.join(fig_dir, "front.png"),
                     {"init": (init, plots.COLORS["init"], "initial front (STBC)"),
                      alg: (front, color, f"{name} final front")},
                     f"{inst['name']}: Pareto front ({name}, {tag}{dt})", rules=baselines(inst), highlight=reps)
    plots.plot_convergence(os.path.join(fig_dir, "convergence.png"), {alg: (trace, color, name)}, [init],
                           f"{inst['name']}: convergence ({tag}{dt})")
    plots.plot_front_evolution(os.path.join(fig_dir, "front_evolution.png"), trace, init,
                               f"{inst['name']}: front evolution ({tag}{dt})", color)
    history_plot(os.path.join(fig_dir, "search_history.png"), res["history"], front,
                 f"{inst['name']}: {name} search history ({tag}{dt})")
    plots.solution_figures(os.path.join(folder, "solutions"), inst, entries)
    if bm.status(ref) == "compared":
        bm.plot_run(os.path.join(fig_dir, "benchmark.png"), inst["name"], alg, ref, front)


def report_instance(folder, results, alg, history_plot, ref=None, figures=True):
    """Instance outputs for its best seed: seeds.csv, front.csv and (figures=True) figures/ and solutions/.
    Returns the best_seeds.csv row of the instance.  Module-level, so it can run in a worker process."""
    best, rows = rank_seeds(results)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "seeds.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    res = results[best]
    with open(os.path.join(folder, "front.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["C_max", "T_max"])
        w.writerows(sorted(tuple(p) for p in res["front"]))
    if figures:
        draw_best(folder, res, alg, history_plot, ref, len(results))
    b = next(r for r in rows if r["seed"] == best)
    return dict(instance=res["instance"], seeds=len(rows), best_seed=best, front_size=b["front_size"],
                best_Cmax=b["best_Cmax"], best_Tmax=b["best_Tmax"], RHD_vs_all_seeds=round(b["RHD"], 4),
                mean_RHD_all_seeds=round(sum(r["RHD"] for r in rows) / len(rows), 4))


def report_instances(out_root, alg, history_plot, runs, bench=None, figures=True, workers=None, names=None,
                     log=print):
    """report_instance for every instance in ``runs`` ({(instance, seed): result}), or only those in ``names``,
    in parallel; then <out>/best_seeds.csv over every instance of ``runs``."""
    by_inst = {}
    for (g, s), r in runs.items():
        by_inst.setdefault(g, {})[s] = r
    todo = sorted(by_inst if names is None else set(names) & set(by_inst), key=bm.natural)
    bench = bench or {}
    rows = {}
    if todo:
        log(f"best-seed tables{' and figures' if figures else ''} of {len(todo)} instance(s)")
        args = [(instance_dir(out_root, g, instance_path(next(iter(by_inst[g].values())))), by_inst[g], alg,
                 history_plot, bench.get(g), figures) for g in todo]
        n = max(1, min(resolve(workers), len(args)))
        if n == 1:
            for a, g in zip(args, todo):
                rows[g] = report_instance(*a)
        else:
            with pool(n) as ex:
                futs = {ex.submit(report_instance, *a): g for a, g in zip(args, todo)}
                for k, f in enumerate(as_completed(futs), 1):
                    rows[futs[f]] = f.result()
                    if k % 25 == 0 or k == len(futs):
                        log(f"  {k}/{len(futs)}")
    for g in by_inst:                                  # best_seeds.csv covers every instance, drawn now or before
        if g not in rows:
            best, rr = rank_seeds(by_inst[g])
            b = next(r for r in rr if r["seed"] == best)
            rows[g] = dict(instance=g, seeds=len(rr), best_seed=best, front_size=b["front_size"],
                           best_Cmax=b["best_Cmax"], best_Tmax=b["best_Tmax"], RHD_vs_all_seeds=round(b["RHD"], 4),
                           mean_RHD_all_seeds=round(sum(r["RHD"] for r in rr) / len(rr), 4))
    if rows:
        out = [rows[g] for g in sorted(rows, key=bm.natural)]
        with open(os.path.join(out_root, "best_seeds.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)


def run_and_report(alg, run_fn, history_plot, inst_paths, budget, seeds, params, out_root, figures=True,
                   workers=None, benchmark=False, overwrite=False, discrete=False):
    """Run every instance x seed; runs are spread over ``workers`` processes (None -> all logical
    processors).  ``run_fn`` and ``history_plot`` must be module-level functions (picklable).

    overwrite=False: runs that already have a result in ``out_root`` are kept and only the others are
    run (an existing result made with other settings stops the run: use another folder or overwrite);
    overwrite=True: every run is made again and replaces its old result.
    benchmark=True also compares the results with the benchmark workbooks in Data/."""
    os.makedirs(out_root, exist_ok=True)
    moved = migrate_layout(out_root)
    if moved:
        print(f"moved {moved} run(s) of the earlier layout into <Class>/<n>Jobs/<instance>/seeds/ of {out_root}")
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
    n_run = max(1, min(resolve(workers), len(todo)))
    kept = 0 if overwrite else len(done)
    print(f"{len(jobs)} requested run(s): {len(todo)} to run"
          + (f", {kept} already done and kept (OVERWRITE = True runs them again)" if kept else "")
          + (f", {n_run} worker(s)" if todo else ""))
    bench = bm.load() if benchmark else {}
    if todo and n_run == 1:
        for path, seed in todo:
            print(run_single(alg, run_fn, path, budget, seed, params, out_root, discrete), flush=True)
    elif todo:
        with pool(n_run) as ex:
            futs = [ex.submit(run_single, alg, run_fn, path, budget, seed, params, out_root, discrete)
                    for path, seed in todo]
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
    # instance outputs (best seed): instances with a seed run now, and those whose outputs are missing
    ran = {name_of(p) for p, _ in todo}
    need = {g for g, _ in mine if g in ran or not os.path.exists(
        os.path.join(instance_dir(out_root, g), "figures" if figures else "seeds.csv"))}
    report_instances(out_root, alg, history_plot, mine, bench, figures, workers, names=need)
    if benchmark and mine:
        bm.summarize(out_root, alg, bench, {k: dict(front=r["front"], init=r["init_front"], feasible=plans_feasible(r),
                                                   seconds=r["seconds"])
                                            for k, r in mine.items()}, figures)
    return summary
