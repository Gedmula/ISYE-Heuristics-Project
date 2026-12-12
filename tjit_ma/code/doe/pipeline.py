"""Experimental pipeline (called by doe/run.py) (Algorithm_Design.md §9): Stage 0 pilot, screening DOEs, confirmation
with tabu switches, method selection, final runs and baselines.

    cmd_baselines   dispatching rules + STBC on all instances
    cmd_pilot       Stage 0: candidate-list size L_c
    cmd_screen      3^3 DOE per algorithm at 50k evaluations
    cmd_analyze     tables, blocked ANOVA, main-effect plots
    cmd_confirm     top-3 per algorithm x switch settings at 200k
    cmd_select      §9.3 selection rule -> results/selection.json
    cmd_final       frozen winner on a test-instance folder
quick=True gives a fast smoke test (results go to results_quick/).

Runs are independent and resumable: a run whose JSON file exists is skipped."""
import glob
import itertools
import json
import math
import os
import time
import zlib
from concurrent.futures import as_completed

import numpy as np

from common.parallel import pool
from doe.config import (BUDGET, CALIBRATION_DIR as CAL_DIR, DEFAULT_LC, DEFAULT_SWITCH, GRIDS,
                        PILOT_LC, QUICK_DIR, REPS, RESULTS_DIR, SPEED, SWITCHES, TOL_PP, TOP_K)
from common.paths import INSTANCES as INST_DIR


# ============================================================================ running
def results_dir(quick):
    return QUICK_DIR if quick else RESULTS_DIR


def run_pts(inst, budget, seed, Lc=16, L_TS=30, theta=0.5):
    """Pilot algorithm: multi-start Pareto tabu search (restarts from STBC or the archive)."""
    from common.context import BudgetReached, Context
    from common.ls import local_search
    from common.stbc import deterministic_set, randomized
    ctx = Context(inst, budget, seed)
    try:
        starts = deterministic_set(ctx.inst)
        for p in starts:
            ctx.eval_plan(p)
        ctx.stats["init_front"] = ctx.archive.front()
        while True:
            if ctx.rng.random() < 0.5:
                S = ctx.rebuild(ctx.rng.choice(ctx.archive.entries)[2])
            else:
                S, _ = ctx.eval_plan(randomized(ctx.inst, ctx.rng))
            local_search(ctx, S, "tabu", L_TS, Lc, theta)
    except BudgetReached:
        pass
    return ctx


def run_one(spec):
    """Execute one run spec and write its JSON result."""
    import tjitma.algorithm as tjitma
    from common.instances import load
    out = spec["out"]
    if os.path.exists(out):
        return out
    inst = load(spec["instance_path"])
    t0 = time.perf_counter()
    runner = {"tjitma": tjitma.run, "pts": run_pts}[spec["alg"]]
    ctx = runner(inst, spec["budget"], spec["seed"], **spec["params"])
    res = dict(spec=spec, front=ctx.archive.front(), evals=ctx.evals,
               seconds=round(time.perf_counter() - t0, 3),
               init_front=ctx.stats.get("init_front", []),
               stats={k: v for k, v in ctx.stats.items() if k != "init_front"},
               trace=[(e, s, f) for e, s, f in ctx.trace])
    if spec.get("keep_plans"):
        res["plans"] = [[list(map(list, b)) for b in e[2]] for e in ctx.archive.entries]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f)
    os.replace(tmp, out)
    return out


def execute(specs, workers):
    todo = [s for s in specs if not os.path.exists(s["out"])]
    # longest runs first so the pool does not end with a few big runs on otherwise idle cores
    todo.sort(key=lambda s: (-s["budget"], -os.path.getsize(s["instance_path"])))
    print(f"{len(specs)} runs, {len(specs) - len(todo)} already done, {len(todo)} to run "
          f"with {workers} worker(s)")
    workers = max(1, min(workers, len(todo)))
    t0 = time.perf_counter()
    if workers <= 1:
        for i, s in enumerate(todo, 1):
            run_one(s)
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  {time.perf_counter() - t0:.0f}s", flush=True)
        return
    with pool(workers) as ex:
        futs = [ex.submit(run_one, s) for s in todo]
        for i, f in enumerate(as_completed(futs), 1):
            f.result()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  {time.perf_counter() - t0:.0f}s", flush=True)


def seed_of(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


def make_spec(stage, alg, config_id, switch, params, inst_path, rep, budget, quick, keep=False):
    name = os.path.basename(inst_path)[:-5]
    out = os.path.join(results_dir(quick), stage, alg, f"{config_id}__{switch}__{name}__r{rep}.json")
    if alg == "tjitma":            # this DOE was run on the previous defaults: keep its configurations as they were
        from tjitma.algorithm import LEGACY_DEFAULTS
        params = dict(LEGACY_DEFAULTS, **params)
    return dict(stage=stage, alg=alg, config_id=config_id, switch=switch, params=params,
                instance=name, instance_path=inst_path, rep=rep, budget=budget,
                seed=seed_of(stage, alg, config_id, switch, name, rep), out=out, keep_plans=keep)


def instances(folder, quick):
    """Instance files of a folder, or the given list of files."""
    if isinstance(folder, (list, tuple)):
        paths = sorted(os.path.abspath(p) for p in folder)
    else:
        paths = sorted(glob.glob(os.path.join(folder, "*.json")))
    return paths[:2] if quick else paths


def budget_reps(stage, quick):
    return (max(2000, BUDGET[stage] // 25), 1) if quick else (BUDGET[stage], REPS[stage])


def grid_configs(alg, quick):
    keys = list(GRIDS[alg])
    combos = list(itertools.product(*[GRIDS[alg][k] for k in keys]))
    cfgs = [(f"C{i + 1:02d}", dict(zip(keys, c))) for i, c in enumerate(combos)]
    return cfgs[:3] if quick else cfgs


def chosen_Lc(quick):
    p = os.path.join(results_dir(quick), "pilot_choice.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)["Lc"]
    return DEFAULT_LC


# ============================================================================ metrics
def local_path(path):
    """Instance path on this machine.  Results may come from another computer (absolute paths of
    that machine), so a missing path is re-rooted at <instances>/<folder>/<file> of this project."""
    if os.path.exists(path):
        return path
    folder, fname = path.replace("\\", "/").split("/")[-2:]
    alt = os.path.join(INST_DIR, folder, fname)
    return alt if os.path.exists(alt) else path


def load_results(quick, stage=None):
    pat = os.path.join(results_dir(quick), stage or "*", "*", "*.json")
    out = []
    for p in sorted(glob.glob(pat)):
        with open(p) as f:
            r = json.load(f)
        if not (isinstance(r, dict) and "spec" in r):     # not a run of this DOE (e.g. results/doe_rsm/<phase>/design.json)
            continue
        r["spec"]["instance_path"] = local_path(r["spec"]["instance_path"])
        out.append(r)
    return out


def baseline_fronts(inst_path):
    """(dispatching-rule TJIT points + STBC points, STBC deterministic points)."""
    from common.dispatch import baselines
    from common.evaluator import prepare, sweep
    from common.instances import load
    from common.stbc import deterministic_set
    inst = prepare(load(inst_path))
    stbc_pts = [sweep(inst, p).f for p in deterministic_set(inst)]
    rule_pts = [(round(r["tjit_cmax"], 6), round(r["tjit_tmax"], 6)) for r in baselines(inst) if r["tjit_feasible"]]
    return rule_pts + stbc_pts, stbc_pts


_REF_CACHE = {}
_BASE_CACHE = {}


def reference(quick, inst_name, inst_path, all_results):
    """Reference front = non-dominated union of every front found for the instance and the
    baselines.  Normalisation box (Eq. 33): ideal of the reference front; nadir = component-wise
    worst point of the reference front and the STBC deterministic front.  Every method starts from
    that front and its archive can only improve on it, so all fronts lie inside the box and the
    deficit stays graded even when the reference front has a single point."""
    from common.pareto import nondominated
    pts = []
    for r in all_results:
        if r["spec"]["instance"] == inst_name:
            pts += [tuple(p) for p in r["front"]]
    key = (inst_name, len(pts))
    if key not in _REF_CACHE:
        if inst_path not in _BASE_CACHE:
            _BASE_CACHE[inst_path] = baseline_fronts(inst_path)
        base, stbc_pts = _BASE_CACHE[inst_path]
        ref = nondominated(pts + base)
        box = ref + nondominated(stbc_pts)
        ideal = (min(p[0] for p in ref), min(p[1] for p in ref))
        nadir = (max(p[0] for p in box), max(p[1] for p in box))
        _REF_CACHE[key] = (ref, ideal, nadir)
    return _REF_CACHE[key]


def front_metrics(front, ref, ideal, nadir):
    """Eqs. 45-51 (MID/SNS/spacing/MS on normalised objectives)."""
    from common.pareto import hypervolume, nondominated
    front = nondominated([tuple(p) for p in front])
    hv_ref = hypervolume(ref, ideal, nadir)
    hv = hypervolume(front, ideal, nadir)
    rc, rt = max(nadir[0] - ideal[0], 1e-9), max(nadir[1] - ideal[1], 1e-9)
    nf = [((c - ideal[0]) / rc, (t - ideal[1]) / rt) for c, t in front]
    D = [math.hypot(x, y) for x, y in nf]
    N = len(nf)
    mid = sum(D) / N
    sns = math.sqrt(sum((d - mid) ** 2 for d in D) / (N - 1)) if N > 1 else 0.0
    if N > 1:
        dmin = [min(abs(a[0] - b[0]) + abs(a[1] - b[1]) for b in nf if b is not a) for a in nf]
        dbar = sum(dmin) / N
        spacing = math.sqrt(sum((dbar - x) ** 2 for x in dmin) / (N - 1))
    else:
        spacing = 0.0
    ms = math.sqrt((max(x for x, _ in nf) - min(x for x, _ in nf)) ** 2 +
                   (max(y for _, y in nf) - min(y for _, y in nf)) ** 2)
    refset = set(ref)
    rec = sum(1 for p in front if p in refset) / len(ref)
    return dict(HV=hv, RHD=100 * (hv_ref - hv) / hv_ref if hv_ref > 0 else 0.0, NNDS=N, MID=mid,
                SNS=sns, spacing=spacing, MS=ms, Rec=rec)


def improvement(init, final, ref):
    """% hypervolume improvement of the final front over the initial one (Eq. 52), measured in a
    box that contains the reference front AND the initial front (so the initial HV is > 0)."""
    from common.pareto import hypervolume
    pts = [tuple(p) for p in init] + [tuple(p) for p in ref]
    ideal = (min(p[0] for p in pts), min(p[1] for p in pts))
    nadir = (max(p[0] for p in pts), max(p[1] for p in pts))
    h0 = hypervolume([tuple(p) for p in init], ideal, nadir)
    h1 = hypervolume([tuple(p) for p in final], ideal, nadir)
    return 100 * (h1 - h0) / h0 if h0 > 0 else float("nan")


def run_table(quick, stage):
    """One row per run of a stage, with metrics against the current reference fronts."""
    allr = load_results(quick)
    rows = []
    for r in load_results(quick, stage):
        sp = r["spec"]
        ref, ideal, nadir = reference(quick, sp["instance"], sp["instance_path"], allr)
        m = front_metrics(r["front"], ref, ideal, nadir)
        row = dict(stage=sp["stage"], alg=sp["alg"], config=sp["config_id"], switch=sp["switch"],
                   instance=sp["instance"], rep=sp["rep"], seconds=r["seconds"], evals=r["evals"],
                   dHV_pct=improvement(r.get("init_front") or r["front"], r["front"], ref))
        row.update(sp["params"])
        row.update(m)
        rows.append(row)
    return rows


def write_csv(rows, path):
    import csv
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _nanmean(v):
    v = [x for x in v if x == x]
    return float(np.mean(v)) if v else float("nan")


def summarize(rows, by):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in by), []).append(r)
    out = []
    for key, rs in groups.items():
        rh = [r["RHD"] for r in rs]
        out.append(dict(zip(by, key), runs=len(rs), mean_RHD=float(np.mean(rh)),
                        worst_RHD=float(np.max(rh)), sd_RHD=float(np.std(rh, ddof=1)) if len(rh) > 1 else 0.0,
                        within1=float(np.mean([x <= 1.0 for x in rh])),
                        mean_dHV_pct=_nanmean([r["dHV_pct"] for r in rs]),
                        mean_seconds=float(np.mean([r["seconds"] for r in rs]))))
    out.sort(key=lambda r: (r["mean_RHD"], r["worst_RHD"]))
    return out


def blocked_anova(rows, factors):
    """Blocked factorial ANOVA (Eq. 53): instance blocks, main effects, two-factor interactions.
    Sequential sums of squares (balanced design); F tests against the full-model residual."""
    from scipy import stats
    y = np.array([r["RHD"] for r in rows], dtype=float)

    def dummies(col):
        levels = sorted(set(col), key=str)
        return np.array([[1.0 if v == l else 0.0 for l in levels[1:]] for v in col]).reshape(len(col), -1)

    blocks = dummies([r["instance"] for r in rows])
    F = {f: dummies([r[f] for r in rows]) for f in factors}
    terms = [("block", blocks)] + [(f, F[f]) for f in factors]
    for a, b in itertools.combinations(factors, 2):
        inter = np.hstack([F[a][:, [i]] * F[b][:, [j]] for i in range(F[a].shape[1])
                           for j in range(F[b].shape[1])])
        terms.append((f"{a} x {b}", inter))
    X = np.ones((len(y), 1))
    sse_prev = float(((y - y.mean()) ** 2).sum())
    table = []
    for name, M in terms:
        X = np.hstack([X, M])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        sse = float(((y - X @ beta) ** 2).sum())
        table.append([name, M.shape[1], sse_prev - sse])
        sse_prev = sse
    df_res = len(y) - np.linalg.matrix_rank(X)
    mse = sse_prev / df_res if df_res > 0 else float("nan")
    out = []
    for name, df, ss in table:
        Fv = (ss / df) / mse if df and mse > 0 else float("nan")
        p = float(stats.f.sf(Fv, df, df_res)) if df_res > 0 and not math.isnan(Fv) else float("nan")
        out.append(dict(term=name, df=df, SS=ss, F=Fv, p=p))
    out.append(dict(term="residual", df=df_res, SS=sse_prev, F=float("nan"), p=float("nan")))
    return out


# ============================================================================ stages
def cmd_baselines(quick):
    from common.dispatch import baselines
    from common.evaluator import prepare, sweep
    from common.instances import load
    from common.stbc import deterministic_set
    rows = []
    for folder in ("calibration", "holdout_provisional"):
        for p in sorted(glob.glob(os.path.join(INST_DIR, folder, "*.json"))):
            inst = prepare(load(p))
            for r in baselines(inst):
                rows.append(dict(set=folder, instance=inst["name"], method=r["rule"], **r))
            for i, plan in enumerate(deterministic_set(inst)):
                S = sweep(inst, plan)
                rows.append(dict(set=folder, instance=inst["name"], method=f"STBC{i + 1}",
                                 tjit_cmax=S.cmax, tjit_tmax=S.tmax, tjit_feasible=S.feasible))
    path = os.path.join(results_dir(quick), "baselines.csv")
    write_csv(rows, path)
    asap = [r for r in rows if "asap_feasible" in r]
    print(f"wrote {path}: ASAP feasible {sum(r['asap_feasible'] for r in asap)}/{len(asap)}, "
          f"TJIT feasible {sum(r['tjit_feasible'] for r in asap)}/{len(asap)} dispatching plans")


def cmd_pilot(quick, workers):
    budget, reps = budget_reps("pilot", quick)
    specs = [make_spec("pilot", "pts", f"Lc{lc}", "tabu", dict(Lc=lc), p, r, budget, quick)
             for lc in PILOT_LC for p in instances(CAL_DIR, quick) for r in range(reps)]
    execute(specs, workers)
    rows = run_table(quick, "pilot")
    summ = summarize(rows, ["config"])
    write_csv(rows, os.path.join(results_dir(quick), "tables", "pilot_runs.csv"))
    write_csv(summ, os.path.join(results_dir(quick), "tables", "pilot_summary.csv"))
    best = summ[0]
    lc = int(best["config"][2:])
    with open(os.path.join(results_dir(quick), "pilot_choice.json"), "w") as f:
        json.dump(dict(Lc=lc, summary=summ), f, indent=1)
    from doe.figures import fig_pilot
    fig_pilot(summ, os.path.join(results_dir(quick), "figures", "pilot_Lc.png"))
    for s in summ:
        print(f"  {s['config']:5s} mean RHD {s['mean_RHD']:6.2f}%  worst {s['worst_RHD']:6.2f}%  "
              f"{s['mean_seconds']:.1f}s")
    print(f"selected L_c = {lc}")


def cmd_screen(quick, workers, which="both"):
    budget, reps = budget_reps("screen", quick)
    lc = chosen_Lc(quick)
    specs = []
    for alg in algs(which):
        sw = DEFAULT_SWITCH[alg]
        for cid, params in grid_configs(alg, quick):
            prm = dict(params, Lc=lc, **SWITCHES[alg][sw])
            specs += [make_spec("screen", alg, cid, sw, prm, p, r, budget, quick)
                      for p in instances(CAL_DIR, quick) for r in range(reps)]
    execute(specs, workers)
    cmd_analyze(quick, "screen")


def cmd_analyze(quick, stage):
    rows = run_table(quick, stage)
    if not rows:
        print("no results for stage", stage)
        return
    tdir = os.path.join(results_dir(quick), "tables")
    fdir = os.path.join(results_dir(quick), "figures")
    write_csv(rows, os.path.join(tdir, f"{stage}_runs.csv"))
    for alg in sorted(set(r["alg"] for r in rows)):
        ar = [r for r in rows if r["alg"] == alg]
        by = ["config"] + (list(GRIDS[alg]) if alg in GRIDS else []) + ["switch"]
        summ = summarize(ar, by)
        write_csv(summ, os.path.join(tdir, f"{stage}_{alg}_summary.csv"))
        print(f"\n{stage} / {alg}: top configurations (of {len(summ)})")
        for s in summ[:5]:
            print("  " + "  ".join(f"{k}={s[k]}" for k in by) +
                  f"  mean RHD {s['mean_RHD']:.2f}%  worst {s['worst_RHD']:.2f}%  "
                  f"dHV {s['mean_dHV_pct']:.1f}%  {s['mean_seconds']:.1f}s")
        if stage == "screen" and alg in GRIDS and len(set(r["config"] for r in ar)) == 27:
            factors = list(GRIDS[alg])
            an = blocked_anova(ar, factors)
            write_csv(an, os.path.join(tdir, f"screen_{alg}_anova.csv"))
            print("  blocked ANOVA:")
            for a in an:
                print(f"    {a['term']:18s} df={a['df']:3d}  F={a['F']:8.2f}  p={a['p']:.4f}")
        if stage == "screen" and alg in GRIDS:
            from doe.figures import fig_screen
            fig_screen(ar, summ, alg, list(GRIDS[alg]), fdir)
    if stage == "confirm":
        from doe.figures import fig_confirm
        allr = load_results(quick)
        res = load_results(quick, "confirm")
        summ = summarize(rows, ["alg", "config", "switch"])
        fig_confirm(rows, summ, res, lambda r: reference(quick, r["spec"]["instance"],
                                                         r["spec"]["instance_path"], allr),
                    front_metrics, fdir)
    print(f"\ntables in {tdir}\nfigures in {fdir}")


def cmd_confirm(quick, workers, which="both"):
    budget, reps = budget_reps("confirm", quick)
    lc = chosen_Lc(quick)
    specs = []
    tdir = os.path.join(results_dir(quick), "tables")
    for alg in algs(which):
        path = os.path.join(tdir, f"screen_{alg}_summary.csv")
        if not os.path.exists(path):
            raise SystemExit(f"run screening for {alg} first")
        import csv
        with open(path) as f:
            top = list(csv.DictReader(f))[:TOP_K]
        cfgs = dict(grid_configs(alg, False))
        for t in top:
            for sw, swp in SWITCHES[alg].items():
                prm = dict(cfgs[t["config"]], Lc=lc, **swp)
                specs += [make_spec("confirm", alg, t["config"], sw, prm, p, r, budget, quick)
                          for p in instances(CAL_DIR, quick) for r in range(reps)]
    execute(specs, workers)
    cmd_analyze(quick, "confirm")


def apply_rule(summ):
    """§9.3 selection rule on a summary ranked by mean RHD: a configuration within TOL_PP of the
    best mean RHD and at least SPEED faster than the current pick replaces it."""
    best = pick = summ[0]
    for s in summ[1:]:
        if s["mean_RHD"] <= best["mean_RHD"] + TOL_PP and s["mean_seconds"] <= (1 - SPEED) * pick["mean_seconds"]:
            pick = s
    return pick


def selected_params(s, quick):
    return dict(dict(grid_configs(s["alg"], False))[s["config"]], Lc=chosen_Lc(quick),
                **SWITCHES[s["alg"]][s["switch"]])


def cmd_select(quick):
    from scipy import stats
    rows = run_table(quick, "confirm")
    if not rows:
        raise SystemExit("run the confirmation stage first")
    summ = summarize(rows, ["alg", "config", "switch"])
    pick = apply_rule(summ)
    runner = next((s for s in summ if s is not pick), None)

    def runs(s):
        return {(r["instance"], r["rep"]): r["RHD"] for r in rows
                if (r["alg"], r["config"], r["switch"]) == (s["alg"], s["config"], s["switch"])}
    test = None
    if runner:
        a, b = runs(pick), runs(runner)
        common = sorted(set(a) & set(b))
        if len(common) >= 5 and any(a[k] != b[k] for k in common):
            test = float(stats.wilcoxon([a[k] for k in common], [b[k] for k in common]).pvalue)
    per_alg = {}                         # same rule within each algorithm (used by run.py)
    for alg in sorted(set(s["alg"] for s in summ)):
        p = apply_rule([s for s in summ if s["alg"] == alg])
        per_alg[alg] = dict(config=p["config"], switch=p["switch"], params=selected_params(p, quick),
                            mean_RHD=p["mean_RHD"], mean_seconds=p["mean_seconds"])
    sel = dict(alg=pick["alg"], config=pick["config"], switch=pick["switch"],
               params=selected_params(pick, quick),
               mean_RHD=pick["mean_RHD"], mean_seconds=pick["mean_seconds"],
               runner_up=runner, wilcoxon_p_vs_runner_up=test, best_per_alg=per_alg, ranking=summ)
    path = os.path.join(results_dir(quick), "selection.json")
    with open(path, "w") as f:
        json.dump(sel, f, indent=1)
    write_csv(summ, os.path.join(results_dir(quick), "tables", "confirm_ranking.csv"))
    print("ranking (mean RHD over instance x replication):")
    for s in summ:
        print(f"  {s['alg']:7s} {s['config']} {s['switch']:8s} mean RHD {s['mean_RHD']:6.2f}%  "
              f"worst {s['worst_RHD']:6.2f}%  {s['mean_seconds']:6.1f}s")
    for alg, p in per_alg.items():
        print(f"best {alg}: {p['config']} ({p['switch']}), params {p['params']}")
    print(f"\nSELECTED: {sel['alg']} {sel['config']} ({sel['switch']}), params {sel['params']}")
    if test is not None:
        print(f"Wilcoxon signed-rank vs runner-up: p = {test:.4f}")
    print(f"written to {path}")


def cmd_final(quick, workers, instances_dir):       # a folder or a list of instance files
    path = os.path.join(results_dir(quick), "selection.json")
    if not os.path.exists(path):
        raise SystemExit("run `select` first (the method must be frozen before testing)")
    with open(path) as f:
        sel = json.load(f)
    budget, reps = budget_reps("final", quick)
    folder = instances_dir if isinstance(instances_dir, (list, tuple)) else os.path.abspath(instances_dir)
    specs = [make_spec("final", sel["alg"], sel["config"], sel["switch"], sel["params"], p, r,
                       budget, quick, keep=True)
             for p in instances(folder, quick) for r in range(reps)]
    execute(specs, workers)
    rows = run_table(quick, "final")
    allr = load_results(quick, "final")
    for r in rows:                       # post-hoc weighted read-outs (Eq. 44), for IISE comparison
        res = next(x for x in allr if x["spec"]["instance"] == r["instance"] and x["spec"]["rep"] == r["rep"])
        for a in (0.0, 0.25, 0.5, 0.75, 1.0):
            r[f"Z_{a}"] = min(a * c + (1 - a) * t for c, t in res["front"])
        r["best_Cmax"] = min(c for c, _ in res["front"])
        r["best_Tmax"] = min(t for _, t in res["front"])
    write_csv(rows, os.path.join(results_dir(quick), "tables", "final_runs.csv"))
    summ = summarize(rows, ["instance"])
    write_csv(summ, os.path.join(results_dir(quick), "tables", "final_summary.csv"))
    from common.evaluator import prepare
    from common.instances import load
    from doe.figures import fig_final
    allres = load_results(quick)
    fig_final(rows, allr, lambda r: reference(quick, r["spec"]["instance"], r["spec"]["instance_path"], allres),
              os.path.join(results_dir(quick), "figures"), lambda p: prepare(load(p)))
    for s in sorted(summ, key=lambda x: x["instance"]):
        print(f"  {s['instance']:18s} RHD mean {s['mean_RHD']:5.2f}% worst {s['worst_RHD']:5.2f}%  "
              f"dHV vs initial {s['mean_dHV_pct']:6.1f}%  {s['mean_seconds']:.1f}s")


def algs(which):
    return ["tjitma"] if which == "both" else [which]
