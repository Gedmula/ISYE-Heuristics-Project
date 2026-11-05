"""Comparison with the established benchmark results in Data/.

The benchmark is the weighted-sum PSO of the reference paper.  For each weight alpha in
{0, .25, .5, .75, 1} (objective F = alpha*Cmax + (1-alpha)*Tmax) and each of 5 replications:
5 alpha-runs x 200 particles x 200 iterations = 200,000 evaluations, the budget of one of our runs
(Algorithm_Design.md 11.2).  Two workbooks are used:
  Results_Hybrid_Thermal_Summary_FINAL_CLEAN.xlsx  best solution of every alpha-run, its feasibility
      and run time (all 25 alpha-runs, infeasible ones included)  -> weighted read-out and effort
  Results_Hybrid_Thermal_Pareto_FINAL_CLEAN.xlsx   every point of the final repository of each
      feasible alpha-run (it contains the Summary's best point)   -> fronts, RHD and coverage
Infeasible alpha-runs (penalised objective) are counted, not compared.  The dispatching-rule
workbook and the MIP comparison in Data/ are not part of the benchmark.  Three readings:

* Weighted read-out (Eq. 44).  Z_alpha(front) = min over the front of alpha*Cmax + (1-alpha)*Tmax.
  Benchmark value = mean over replications of the best point of its own alpha-run.  Ours = Z_alpha
  of our single front (one run serves every alpha).  Improvement = 100*(Z_bench - Z_ours)/Z_bench,
  positive when we are better.  No reference front is involved.
* Front quality.  Relative hypervolume deficit (RHD) of a front against the best known front of the
  instance = non-dominated union of every feasible point found by anyone (all our runs of the
  instance in this invocation and all benchmark points).  Nadir = worst point of that front, our
  initial fronts and the benchmark's own fronts (so none of its points is clipped out of the box).
  The benchmark front of replication r is the non-dominated union of the repositories of its 5
  alpha-runs; its RHD is the mean over replications.  Because the best known front contains our own
  points, RHD values are comparable between "ours" and "benchmark" within one invocation, not between invocations.
  Coverage C(A, B) = share of B's points weakly dominated by a point of A (reference-free).
* Effort.  Share of the benchmark's 25 alpha-runs that ended feasible, and run time: ours per run,
  the benchmark's = mean over replications of the summed time of its 5 alpha-runs (one replication
  spends the same 200,000 evaluations as one of our runs; different machines, so indicative only).

Instances without benchmark data are listed, not compared: the workbooks hold no 200-job results,
and for 12 instances the benchmark found no feasible solution at all.  Output (in <out>/benchmark/):
by_run.csv, by_class.csv, rhd_by_class.png, gain_by_alpha.png, fronts_overview.png; the per-run
figure is <run>/figures/benchmark.png."""
import csv
import os
import re

import numpy as np

from common.pareto import hypervolume, nondominated, weakly
from common.paths import IISE_PARETO, IISE_SUMMARY

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
STEM = re.compile(r"^(\d+)Jobs_Instance(\d+)_(Loose|Moderate|Tight)$")
SCEN = ("Loose", "Moderate", "Tight")


def natural(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


# ============================================================================ data
def _rows(path):
    import openpyxl                                    # only needed when the benchmark is used
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    it = wb.active.iter_rows(values_only=True)
    head = list(next(it))
    out = [dict(zip(head, r)) for r in it if r and r[0] is not None]
    wb.close()
    return out


def load(summary_path=IISE_SUMMARY, pareto_path=IISE_PARETO):
    """{instance name: {"best": {(alpha, rep): [(C, T)]}, "repo": {(alpha, rep): [(C, T)]}, "runs": int,
    "feasible_runs": int, "seconds": {rep: summed time of its alpha-runs}}}.  "best" (Summary) and
    "repo" (Pareto, plus the best point should a repository be missing) cover feasible alpha-runs
    only; names without ".xlsx"."""
    bench = {}
    for r in _rows(summary_path):
        e = bench.setdefault(r["Instance"][:-5], {"best": {}, "repo": {}, "runs": 0, "feasible_runs": 0,
                                                  "seconds": {}})
        rp = int(r["Replication"])
        e["runs"] += 1
        e["seconds"][rp] = e["seconds"].get(rp, 0.0) + float(r["Runtime"])
        if r["Feasible"] == 1:
            e["feasible_runs"] += 1
            e["best"][(float(r["Alpha"]), rp)] = [(float(r["Cmax"]), float(r["Tmax"]))]
    for r in _rows(pareto_path):
        e = bench.get(r["Instance"][:-5])
        k = (float(r["Alpha"]), int(r["Replication"]))
        if e is not None and r["Feasible"] == 1 and k in e["best"]:
            e["repo"].setdefault(k, []).append((float(r["Cmax"]), float(r["Tmax"])))
    for e in bench.values():
        for k, pts in e["best"].items():
            e["repo"][k] = list(dict.fromkeys(e["repo"].get(k, []) + pts))
    return bench


def status(ref):
    if ref is None:
        return "no benchmark data"
    return "compared" if ref["best"] else "benchmark found no feasible solution"


# ============================================================================ metrics
def z(front, a):
    return min(a * c + (1 - a) * t for c, t in front)


def coverage(a, b):
    return sum(any(weakly(x, y) for x in a) for y in b) / len(b)


def rep_fronts(ref):
    """{rep: non-dominated union of that replication's alpha-runs}."""
    reps = sorted({r for _, r in ref["repo"]})
    return {r: nondominated([p for (a, rr), pts in ref["repo"].items() if rr == r for p in pts]) for r in reps}


def union_front(ref):
    return nondominated([p for f in rep_fronts(ref).values() for p in f])


def z_bench(ref):
    """Benchmark Z_alpha: mean over replications of the best point of its own alpha-run."""
    out = {}
    for a in ALPHAS:
        v = [z(pts, a) for (aa, _), pts in ref["best"].items() if aa == a]
        out[a] = float(np.mean(v)) if v else float("nan")
    return out


def gains(ref, front):
    """{alpha: (Z ours, Z benchmark, improvement %)}."""
    zb, out = z_bench(ref), {}
    for a in ALPHAS:
        zo = z(front, a)
        out[a] = (zo, zb[a], 100 * (zb[a] - zo) / zb[a] if zb[a] > 0 else float("nan"))
    return out


def rhd(front, best, ideal, nadir):
    hv_best = hypervolume(best, ideal, nadir)
    return 100 * (hv_best - hypervolume(front, ideal, nadir)) / hv_best if hv_best > 0 else 0.0


def instance_rows(g, alg, ref, runs):
    """One row per run of instance g.  runs = [(seed, {"front", "init", "feasible", "seconds"})]."""
    mt = STEM.match(g)
    n, scen = (int(mt.group(1)), mt.group(3)) if mt else (None, None)
    rows = []
    for seed, v in runs:
        rows.append(dict(instance=g, n=n, scenario=scen, alg=alg, seed=seed, status=status(ref),
                         front_size=len(v["front"]), best_Cmax=min(c for c, _ in v["front"]),
                         best_Tmax=min(t for _, t in v["front"]), all_plans_feasible="" if v["feasible"] is None else int(v["feasible"]),
                         seconds_ours=v.get("seconds", float("nan"))))
    if ref is not None:
        for row in rows:
            row.update(bench_feasible_pct=100 * ref["feasible_runs"] / ref["runs"],
                       seconds_bench=float(np.mean(list(ref["seconds"].values()))))
    if status(ref) != "compared":
        return rows
    rf, ub = rep_fronts(ref), union_front(ref)
    ours = [[tuple(p) for p in v["front"]] for _, v in runs]
    best = nondominated([p for f in ours for p in f] + [p for pts in ref["repo"].values() for p in pts])
    starts = [tuple(p) for _, v in runs for p in v["init"]] + [p for f in rf.values() for p in f]
    ideal = (min(p[0] for p in best), min(p[1] for p in best))
    nadir = (max(p[0] for p in best + starts), max(p[1] for p in best + starts))
    rhd_b = float(np.mean([rhd(f, best, ideal, nadir) for f in rf.values()]))
    for row, f, (_, v) in zip(rows, ours, runs):
        row.update(bench_alpha_runs=len(ref["best"]), bench_front_size=len(ub),
                   RHD_ours=rhd(f, best, ideal, nadir), RHD_bench=rhd_b,
                   cover_ours_over_bench=coverage(f, ub), cover_bench_over_ours=coverage(ub, f),
                   ours_dominates_bench=int(coverage(f, ub) == 1.0))
        for a, (zo, zb, gp) in gains(ref, f).items():
            row[f"Z{a:g}_ours"], row[f"Z{a:g}_bench"], row[f"gain{a:g}_pct"] = zo, zb, gp
    return rows


def by_class(rows):
    """Mean over the compared runs of each (n, scenario) class, of each n, of each scenario and of all."""
    rows = [r for r in rows if r["status"] == "compared"]
    if not rows:
        return []
    num = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and k not in ("n", "seed")]
    groups = {}
    for r in rows:
        for k in ((r["n"], r["scenario"]), (r["n"], "all"), ("all", r["scenario"]), ("all", "all")):
            groups.setdefault(k, []).append(r)
    out = []
    for k in sorted(groups, key=lambda k: (k[0] == "all", 0 if k[0] == "all" else k[0],
                                           k[1] == "all", SCEN.index(k[1]) if k[1] in SCEN else 9)):
        g = groups[k]
        row = dict(n=k[0], scenario=k[1], instances=len({r["instance"] for r in g}), runs=len(g))
        for c in num:
            v = [r[c] for r in g if r.get(c) == r.get(c) and r.get(c) is not None]
            row[c] = float(np.mean(v)) if v else float("nan")
        out.append(row)
    return out


# ============================================================================ figures
from matplotlib.patches import Patch   # noqa: E402  (plots selects the Agg backend when it is imported)


def _plt():
    from common.plots import COLORS, GRID, INK, MUTED, NAMES, _grid, plt, save, staircase
    return COLORS, GRID, INK, MUTED, NAMES, _grid, plt, save, staircase


def _bench_layer(ax, ref, staircase, COLORS, MUTED, plt, points=True):
    """Benchmark repository points of every alpha-run (shaded by alpha) and its best front."""
    cmap = plt.get_cmap("Greys")
    if points:
        for i, a in enumerate(ALPHAS):
            pts = [p for (aa, _), v in ref["repo"].items() if aa == a for p in v]
            if pts:
                ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=14, color=cmap(0.35 + 0.13 * i), alpha=0.85,
                           edgecolor="none", zorder=2)
    staircase(ax, union_front(ref), COLORS["stbc"], "benchmark best front", marker="s", ms=5, lw=1.4)


def plot_run(path, g, alg, ref, front):
    """Our front against the benchmark of one instance, and the improvement per weight alpha."""
    COLORS, GRID, INK, MUTED, NAMES, _grid, plt, save, staircase = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw=dict(width_ratios=[1.7, 1]))
    _grid(ax)
    _bench_layer(ax, ref, staircase, COLORS, MUTED, plt)
    ax.plot([], [], "o", color="#8E8E8E", ms=3, label="benchmark repository points")
    staircase(ax, front, COLORS[alg], f"{NAMES[alg]} front", ms=6)
    ax.set_xlabel(r"$C_{\max}$ (makespan)")
    ax.set_ylabel(r"$T_{\max}$ (maximum tardiness)")
    ax.set_title("Pareto fronts")
    ax.legend(fontsize=7)
    _grid(bx)
    gn = gains(ref, front)
    vals = [gn[a][2] for a in ALPHAS]
    bx.bar(range(5), [0 if v != v else v for v in vals], color=[COLORS[alg] if v == v and v >= 0 else COLORS["rules"] for v in vals],
           width=0.6)
    for i, v in enumerate(vals):
        bx.annotate("n/a" if v != v else f"{v:.1f}", (i, 0 if v != v else v), ha="center", fontsize=7, color=INK,
                    va="bottom" if v != v or v >= 0 else "top", xytext=(0, 2 if v != v or v >= 0 else -2),
                    textcoords="offset points")
    bx.axhline(0, color=MUTED, lw=0.8)
    bx.set_xticks(range(5))
    bx.set_xticklabels([f"{a:g}" for a in ALPHAS])
    bx.set_xlabel(r"weight $\alpha$ in $Z_\alpha=\alpha C_{\max}+(1-\alpha)T_{\max}$")
    bx.set_ylabel("improvement over benchmark (%)")
    bx.set_title("Weighted read-out (positive = better than benchmark)")
    fig.suptitle(f"{g}: {NAMES[alg]} vs benchmark", fontweight="bold")
    return save(fig, path)


def _panels(scens):
    COLORS, GRID, INK, MUTED, NAMES, _grid, plt, save, staircase = _plt()
    fig, axes = plt.subplots(1, len(scens), figsize=(4.6 * len(scens), 3.8), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], scens):
        _grid(ax)
        ax.set_title(s)
    return fig, axes[0]


def plot_summary(out_dir, alg, rows, runs, bench):
    """rhd_by_class.png, gain_by_alpha.png, fronts_overview.png for the compared runs."""
    COLORS, GRID, INK, MUTED, NAMES, _grid, plt, save, staircase = _plt()
    cmp_rows = [r for r in rows if r["status"] == "compared"]
    scens = [s for s in SCEN if any(r["scenario"] == s for r in cmp_rows)]
    sizes = sorted({r["n"] for r in cmp_rows})
    # 1. RHD by class
    fig, axes = _panels(scens)
    w = 0.38
    for ax, s in zip(axes, scens):
        for i, n in enumerate(sizes):
            sel = [r for r in cmp_rows if r["scenario"] == s and r["n"] == n]
            if not sel:
                continue
            for k, (key, col) in enumerate((("RHD_ours", COLORS[alg]), ("RHD_bench", COLORS["stbc"]))):
                v = float(np.mean([r[key] for r in sel]))
                ax.bar(i + (k - 0.5) * w, v, width=w, color=col)
                ax.annotate(f"{v:.1f}", (i + (k - 0.5) * w, v), ha="center", va="bottom", fontsize=7, color=INK,
                            xytext=(0, 2), textcoords="offset points")
        ax.set_xticks(range(len(sizes)))
        ax.set_xticklabels([f"{n} jobs" for n in sizes])
    axes[0].set_ylabel("mean RHD (%)  - lower is better")
    axes[-1].legend(handles=[Patch(color=COLORS[alg], label=NAMES[alg]), Patch(color=COLORS["stbc"], label="benchmark")],
                    fontsize=8)
    fig.suptitle("Relative hypervolume deficit against the best known front", fontweight="bold")
    save(fig, os.path.join(out_dir, "rhd_by_class.png"))
    # 2. weighted read-out improvement per alpha
    fig, axes = _panels(scens)
    for ax, s in zip(axes, scens):
        data = [[r[f"gain{a:g}_pct"] for r in cmp_rows if r["scenario"] == s and r[f"gain{a:g}_pct"] == r[f"gain{a:g}_pct"]]
                for a in ALPHAS]
        if any(data):
            bp = ax.boxplot([d or [np.nan] for d in data], patch_artist=True, widths=0.55,
                            medianprops=dict(color=INK), flierprops=dict(markersize=3, markeredgecolor=MUTED))
            for p in bp["boxes"]:
                p.set_facecolor(COLORS[alg])
                p.set_alpha(0.7)
        ax.axhline(0, color=MUTED, lw=0.9)
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels([f"{a:g}" for a in ALPHAS])
        ax.set_xlabel(r"weight $\alpha$  ($\alpha=0$: $T_{\max}$ only, $\alpha=1$: $C_{\max}$ only)")
    axes[0].set_ylabel("improvement of $Z_\\alpha$ over benchmark (%)")
    fig.suptitle(f"{NAMES[alg]}: improvement over the benchmark's weighted results (above 0 = better)", fontweight="bold")
    save(fig, os.path.join(out_dir, "gain_by_alpha.png"))
    # 3. fronts of one instance per class
    first = {}
    for r in sorted(cmp_rows, key=lambda r: natural(r["instance"])):
        first.setdefault((r["n"], r["scenario"]), r["instance"])
    picks = list(first.values())
    if len(picks) > 12:
        picks = [picks[round(i * (len(picks) - 1) / 11)] for i in range(12)]
    cols = min(3, len(picks))
    nrow = -(-len(picks) // cols)
    fig, axes = plt.subplots(nrow, cols, figsize=(4.4 * cols, 3.5 * nrow), squeeze=False)
    for ax, g in zip(axes.flat, picks):
        _grid(ax)
        _bench_layer(ax, bench[g], staircase, COLORS, MUTED, plt)
        seed = min(s for (gg, s) in runs if gg == g)
        staircase(ax, runs[(g, seed)]["front"], COLORS[alg], NAMES[alg], ms=5)
        ax.set_title(g, fontsize=9)
        ax.set_xlabel(r"$C_{\max}$")
        ax.set_ylabel(r"$T_{\max}$")
    for ax in list(axes.flat)[len(picks):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=6)
    fig.suptitle(f"{NAMES[alg]} against the benchmark (grey points: its repository points)",
                 fontweight="bold")
    save(fig, os.path.join(out_dir, "fronts_overview.png"))


# ============================================================================ driver
def write_csv(rows, path):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def summarize(out_root, alg, bench, runs, figures=True):
    """Tables, figures and a console summary for all runs of this invocation.

    runs: {(instance, seed): {"front", "init", "feasible", "seconds"}}"""
    out = os.path.join(out_root, "benchmark")
    by_inst = {}
    for (g, seed), v in runs.items():
        by_inst.setdefault(g, []).append((seed, v))
    rows = []
    for g in sorted(by_inst, key=natural):
        rows += instance_rows(g, alg, bench.get(g), sorted(by_inst[g], key=lambda x: x[0]))
    write_csv(rows, os.path.join(out, "by_run.csv"))
    cls = by_class(rows)
    if cls:
        write_csv(cls, os.path.join(out, "by_class.csv"))
    cmp_rows = [r for r in rows if r["status"] == "compared"]
    names = {st: sorted({r["instance"] for r in rows if r["status"] == st}, key=natural)
             for st in ("compared", "benchmark found no feasible solution", "no benchmark data")}
    print(f"\nBenchmark comparison (Data/ results of the reference method): "
          f"{len(names['compared'])} of {len(by_inst)} instances compared")
    if cls:
        print(f"  {'class':20s}{'inst':>5s}{'RHD ours':>10s}{'RHD bench':>11s}"
              + "".join(f"{'gain a=' + format(a, 'g'):>12s}" for a in ALPHAS) + f"{'dominates':>11s}"
              + f"{'s ours':>9s}{'s bench':>9s}{'bench feas':>11s}")
        for r in cls:
            lab = f"{'all sizes' if r['n'] == 'all' else str(r['n']) + ' jobs'} {r['scenario']}"
            print(f"  {lab:20s}{r['instances']:5d}{r['RHD_ours']:10.2f}{r['RHD_bench']:11.2f}"
                  + "".join(f"{r[f'gain{a:g}_pct']:11.1f}%" for a in ALPHAS) + f"{100 * r['ours_dominates_bench']:10.0f}%"
                  + f"{r['seconds_ours']:9.1f}{r['seconds_bench']:9.1f}{r['bench_feasible_pct']:10.0f}%")
        print("  (gain = improvement of the weighted objective over the benchmark, positive = better; "
              "dominates = share of runs whose front weakly dominates every benchmark point;\n"
              "   s = run time in seconds, benchmark = its 5 alpha-runs together, other machine; "
              "bench feas = share of its alpha-runs that ended feasible)")
    if names["benchmark found no feasible solution"]:
        bad = names["benchmark found no feasible solution"]
        print(f"  The benchmark found NO feasible solution on {len(bad)} instance(s): {', '.join(bad)}")
        ok = [r for r in rows if r["status"] == "benchmark found no feasible solution"]
        verified = sum(r["all_plans_feasible"] == 1 for r in ok)
        print(f"  ... our plans were verified feasible on {verified} of these {len(ok)} run(s)")
    if names["no benchmark data"]:
        nb = names["no benchmark data"]
        print(f"  No benchmark data for {len(nb)} instance(s) (the workbook holds no 200-job or non-official "
              f"instances): {', '.join(nb[:4])}{' ...' if len(nb) > 4 else ''}")
    if any(r["all_plans_feasible"] == 0 for r in rows):
        print("  WARNING: some archived plans failed the independent feasibility check")
    if figures and cmp_rows:
        plot_summary(out, alg, rows, runs, bench)
    print(f"  benchmark tables and figures in {out}")
    return rows
