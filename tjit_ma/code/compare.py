"""Front-quality comparison of the methods on the official instances: NNDS, MID, Spacing, MS, HV, RHD and Rec
(common/metrics.py).  Settings below; no command-line arguments.

    python compare.py

Methods (a run = one final front, made with the same 200,000-evaluation budget):
    TJIT-MA    every seed of the official batch (runs/tjitma/iise/<Class>/<n>Jobs/<instance>/seeds/)
    PSO        the benchmark of Data/: one run = one replication, the non-dominated union of the repositories
               of its 5 alpha-runs (common/benchmark.py; infeasible alpha-runs are left out)
    TJIT-ABAC  optional (ABAC_RUNS): the runs.jsonl log of a TJIT-ABAC run set, one line per run

Per instance, every front is measured against the reference front of all methods together (common/metrics.py),
so the numbers depend on which methods are compared: adding TJIT-ABAC later moves the reference front and with
it RHD, Rec and MID.  A method's value on an instance is the mean over its runs.

Output (OUT):
    by_run.csv          one row per method x instance x run: every metric
    by_instance.csv     one row per method x instance: mean and SD over the runs; plus the reference front
    instances/<Class>/<n>Jobs/<instance>.csv   the comparison table of one instance: one row per metric, one
                        column per method (mean over its runs) and the reference front, the goal and the best method
    by_class.csv        per size x class (and over all): mean of the instance values, on the instances every
                        method has data for; objective-unit metrics only within one size, normalised ones always
    tests.csv           every pair of methods per size and overall: mean difference, instances won / tied / lost
                        (in the metric's better direction), Wilcoxon signed-rank p, Holm-adjusted over the metrics
    summary.md          the tables above in words
    fig_metrics_by_size.png   mean of each (normalised) metric by size per method, 95 % bootstrap interval"""
import csv
import json
import math
import os
import sys
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                          # noqa: E402

from common import benchmark as bm                          # noqa: E402
from common.metrics import GOAL_TEXT, METRICS, SCALED, context, front_metrics, names   # noqa: E402
from common.paths import PROJECT, RUNS                      # noqa: E402
from common.runner import read_runs                         # noqa: E402

TJITMA_RUNS = os.path.join(RUNS, "tjitma", "iise")          # None = leave TJIT-MA out
PSO = True                                                  # the benchmark workbooks in Data/
ABAC_RUNS = None   # TJIT-ABAC runs.jsonl, e.g. os.path.join(os.path.dirname(PROJECT), "tjit_abac", "results", "limit2n", "runs.jsonl")
OUT = os.path.join(RUNS, "comparison", "iise")
FIGURES = True
ALPHA = 0.05
COLORS = {"TJIT-MA": "#D9822B", "PSO": "#5B6475", "TJIT-ABAC": "#2F6DB5"}   # the project palette (common/plots.py)
MARKERS = {"TJIT-MA": "o", "PSO": "s", "TJIT-ABAC": "^"}
REF = "Reference front"


# ============================================================================ sources: {method: {instance: {run: front}}}
def load_tjitma(folder):
    out = {}
    for (g, seed), r in read_runs(folder).items():
        out.setdefault(g, {})[seed] = r["front"]
    return out


def load_pso():
    out = {}
    for g, ref in bm.load().items():
        if bm.status(ref) == "compared":
            out[g] = {rep: f for rep, f in bm.rep_fronts(ref).items() if f}
    return {g: v for g, v in out.items() if v}


def load_abac(path):
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("front"):
                    out.setdefault(r["instance"], {})[r["seed"]] = [tuple(p) for p in r["front"]]
    return out


def sources():
    src = {}
    if TJITMA_RUNS:
        src["TJIT-MA"] = load_tjitma(TJITMA_RUNS)
    if PSO:
        src["PSO"] = load_pso()
    if ABAC_RUNS:
        src["TJIT-ABAC"] = load_abac(ABAC_RUNS)
    return {m: v for m, v in src.items() if v}


# ============================================================================ tables
def meta(g):
    m = bm.STEM.match(g)
    return (int(m.group(1)), m.group(3)) if m else (None, None)


def measure(src):
    """by_run rows and by_instance rows (with the reference front) over every instance any method has."""
    runs, inst = [], []
    for g in sorted({g for v in src.values() for g in v}, key=bm.natural):
        n, scen = meta(g)
        have = {m: src[m][g] for m in src if g in src[m]}
        ref, ideal, nadir = context([f for v in have.values() for f in v.values()])
        for m, rr in have.items():
            ms = []
            for k in sorted(rr):
                x = front_metrics(rr[k], ref, ideal, nadir)
                ms.append(x)
                runs.append(dict(instance=g, n=n, scenario=scen, method=m, run=k, **x))
            row = dict(instance=g, n=n, scenario=scen, method=m, runs=len(ms), methods=len(have))
            for c in names():
                v = [x[c] for x in ms]
                ok = [y for y in v if y == y]                    # Spacing is NaN for fronts of 1-2 points
                row[f"{c}_mean"] = float(np.mean(ok)) if ok else float("nan")
                row[f"{c}_sd"] = float(np.std(ok, ddof=1)) if len(ok) > 1 else 0.0
            inst.append(row)
        x = front_metrics(ref, ref, ideal, nadir)
        inst.append(dict(instance=g, n=n, scenario=scen, method=REF, runs=1, methods=len(have),
                         **{f"{c}_mean": x[c] for c in names()}, **{f"{c}_sd": 0.0 for c in names()}))
    return runs, inst


def write_csv(rows, path):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def best_method(vals, goal):
    """Method(s) with the best value (ties listed together), or "" for a context-dependent metric."""
    if goal == 0 or len(vals) < 2:                    # no winner without at least two values to compare
        return ""
    target = max(vals.values()) if goal > 0 else min(vals.values())
    return " / ".join(m for m, v in vals.items() if abs(v - target) <= 1e-9 * max(1.0, abs(target)))


def instance_tables(inst, methods, out):
    by = {}
    for r in inst:
        by.setdefault(r["instance"], {})[r["method"]] = r
    for g, rows in by.items():
        n, scen = meta(g)
        cols = [m for m in methods if m in rows]
        table = []
        for c, (label, goal) in METRICS.items():
            vals = {m: rows[m][f"{c}_mean"] for m in cols}
            shown = lambda v: "0.0000*" if v != v else round(v, 4)          # NaN: Spacing of a 1-2 point front
            line = {"Metric": label, **{m: shown(v) for m, v in vals.items()},
                    REF: shown(rows[REF][f"{c}_mean"]), "Best goal": GOAL_TEXT[goal],
                    "Best method": best_method({m: v for m, v in vals.items() if v == v}, goal) if len(cols) > 1 else ""}
            table.append(line)
        table.append({"Metric": "* Spacing is 0 by construction for a front of 1-2 points (every run of the method); "
                                "such fronts are left out of the Spacing comparison."})
        sub = os.path.join(out, "instances", scen or "other", f"{n}Jobs" if n else "")
        write_csv(table, os.path.join(sub, f"{g}.csv"))


def complete(inst, methods):
    """Instance rows of the instances every method has (the fair comparison set)."""
    have = {}
    for r in inst:
        have.setdefault(r["instance"], set()).add(r["method"])
    keep = {g for g, ms in have.items() if set(methods) <= ms}
    return [r for r in inst if r["instance"] in keep]


def groups(rows):
    out = {}
    for r in rows:
        for k in ((r["n"], r["scenario"]), (r["n"], "all"), ("all", r["scenario"]), ("all", "all")):
            out.setdefault(k, []).append(r)
    order = lambda k: (k[0] == "all", 0 if k[0] == "all" else k[0], k[1] == "all",
                       bm.SCEN.index(k[1]) if k[1] in bm.SCEN else 9)
    return {k: out[k] for k in sorted(out, key=order)}


def by_class(rows, methods):
    out = []
    for (n, scen), g in groups(rows).items():
        for m in methods + [REF]:
            rr = [r for r in g if r["method"] == m]
            if not rr:
                continue
            row = dict(n=n, scenario=scen, method=m, instances=len(rr))
            for c in names():
                if n == "all" and c in SCALED:        # objective units: not comparable across sizes
                    continue
                v = [r[f"{c}_mean"] for r in rr if r[f"{c}_mean"] == r[f"{c}_mean"]]
                row[c] = float(np.mean(v)) if v else float("nan")
            out.append(row)
    return out


def holm(p):
    idx = sorted(range(len(p)), key=lambda i: p[i])
    out, run = [None] * len(p), 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        out[i] = run
    return out


def tests(rows, methods):
    """Every pair of methods per size (and over all), on instance means; normalised metrics."""
    from scipy.stats import wilcoxon
    out = []
    cols = [(c, f"{c}_norm" if c in SCALED else c, goal) for c, (_, goal) in METRICS.items() if goal != 0]
    for (n, scen), g in groups(rows).items():
        if scen != "all":
            continue
        val = {}
        for r in g:
            val.setdefault(r["method"], {})[r["instance"]] = r
        for a, b in combinations(methods, 2):
            both = sorted(set(val.get(a, {})) & set(val.get(b, {})))
            if len(both) < 2:
                continue
            block = []
            for c, col, goal in cols:
                common = [i for i in both if val[a][i][f"{col}_mean"] == val[a][i][f"{col}_mean"]
                          and val[b][i][f"{col}_mean"] == val[b][i][f"{col}_mean"]]   # Spacing: both defined
                if len(common) < 2:
                    continue
                d = np.array([val[a][i][f"{col}_mean"] - val[b][i][f"{col}_mean"] for i in common])
                better = goal * d > 1e-9
                worse = goal * d < -1e-9
                nz = d[np.abs(d) > 1e-12]
                p = float(wilcoxon(nz).pvalue) if len(nz) > 0 and np.ptp(np.r_[nz, 0]) > 0 else 1.0
                block.append(dict(n=n, a=a, b=b, metric=c, column=col, goal=GOAL_TEXT[goal], instances=len(common),
                                  mean_a=float(np.mean([val[a][i][f"{col}_mean"] for i in common])),
                                  mean_b=float(np.mean([val[b][i][f"{col}_mean"] for i in common])),
                                  mean_diff=float(d.mean()), a_better=int(better.sum()),
                                  ties=int(len(d) - better.sum() - worse.sum()), b_better=int(worse.sum()), p=p))
            for r, h in zip(block, holm([r["p"] for r in block])):
                r["p_holm"] = h
                r["verdict"] = ("" if h >= ALPHA else
                                f"{r['a']} better" if goal_sign(r) * r["mean_diff"] > 0 else f"{r['b']} better")
            out += block
    return out


def goal_sign(r):
    return +1 if r["goal"] == "Higher" else -1


# ============================================================================ figure
def figure(rows, methods, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from common.plots import GRID, INK, MUTED
    panels = [("NNDS", "NNDS (no. of solutions)"), ("MID_norm", "MID, normalised"),
              ("Spacing_norm", "Spacing, normalised"), ("MS_norm", "Max spread, normalised"), ("HV", "Hypervolume"),
              ("RHD", "RHD (%)"), ("Rec", "Rec (ref. points found)")]
    sizes = sorted({r["n"] for r in rows})
    x = np.arange(len(sizes))
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2))
    dodge = np.linspace(-0.12, 0.12, len(methods))
    for ax, (col, title) in zip(axes.flat, panels):
        for k, m in enumerate(methods):
            mean, lo, hi = [], [], []
            for n in sizes:
                v = np.array([r[f"{col}_mean"] for r in rows if r["method"] == m and r["n"] == n
                              and r[f"{col}_mean"] == r[f"{col}_mean"]])
                if len(v) == 0:
                    mean.append(np.nan); lo.append(0); hi.append(0)
                    continue
                bs = rng.choice(v, size=(1000, len(v))).mean(axis=1)
                mean.append(v.mean())
                lo.append(v.mean() - np.percentile(bs, 2.5))
                hi.append(np.percentile(bs, 97.5) - v.mean())
            ax.errorbar(x + dodge[k], mean, yerr=[lo, hi], color=COLORS.get(m, INK), marker=MARKERS.get(m, "o"),
                        ms=5, lw=1.8, elinewidth=1.2, capsize=0, label=m, mec="white", mew=0.8)
        goal = METRICS[col.replace("_norm", "")][1]
        ax.set_title(f"{title}  ({'higher' if goal > 0 else 'lower' if goal < 0 else 'no'} better)"
                     if goal else f"{title}  (context dependent)", fontsize=8.5,
                     color=INK, loc="left")
        ax.set_xticks(x, [str(n) for n in sizes])
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=7.5, colors=MUTED)
    for ax in axes.flat[len(panels):]:                # spare panel slot(s) hold the legend
        ax.axis("off")
    for ax in axes.flat[len(panels) - axes.shape[1]:len(panels)]:
        ax.set_xlabel("jobs n", fontsize=8, color=MUTED)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(methods), frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"Front-quality metrics by instance size: mean over instances of each method's mean over its runs "
                 f"(95 % bootstrap interval); {len({r['instance'] for r in rows})} instances every method solved",
                 fontsize=9, color=INK, y=0.945)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(out, "fig_metrics_by_size.png"), dpi=150)
    plt.close(fig)


# ============================================================================ report
def _fmt(v):
    return "n/a" if v != v else f"{v:.4f}"


def _cells(vals, goal, methods):
    """Markdown cells of one metric row; the best method in bold."""
    best = best_method({m: v for m, v in vals.items() if v == v}, goal).split(" / ")
    return [f"**{_fmt(vals[m])}**" if m in best and len(vals) > 1 and goal else _fmt(vals[m]) for m in methods]


def summary(out, methods, src, inst, fair, cls, tst):
    every = sorted({g for v in src.values() for g in v})
    L = [f"# Front-quality comparison: {', '.join(methods)}", "",
         f"Instances with data: " + ", ".join(f"{m} {len(src[m])}" for m in methods)
         + f"; compared (every method has data): {len({r['instance'] for r in fair})} of {len(every)}.",
         "Runs per instance: " + ", ".join(f"{m} {round(np.mean([len(v) for v in src[m].values()]), 1)}" for m in methods)
         + ". A method's value on an instance is the mean over its runs; the reference front is the non-dominated "
           "union of every method's points on the instance.", ""]
    missing = {m: sorted(set(every) - set(src[m]), key=bm.natural) for m in methods}
    for m, gs in missing.items():
        if gs:
            L.append(f"- {m} has no data for {len(gs)} instance(s) (e.g. {', '.join(gs[:3])}); those are not compared.")
    L += ["", "## All compared instances (normalised metrics: comparable across sizes)", "",
          "| Metric | " + " | ".join(methods) + f" | {REF} | Best goal |", "|---" * (len(methods) + 3) + "|"]
    allrow = {r["method"]: r for r in cls if r["n"] == "all" and r["scenario"] == "all"}
    for c, (label, goal) in METRICS.items():
        col = f"{c}_norm" if c in SCALED else c
        vals = {m: allrow[m][col] for m in methods if m in allrow}
        L.append(f"| {label}{' (norm.)' if c in SCALED else ''} | " + " | ".join(_cells(vals, goal, methods))
                 + f" | {_fmt(allrow[REF][col])} | {GOAL_TEXT[goal]} |")
    L += ["", "Bold = best method (mean over instances). Spacing is 0 by construction for a front of 1-2 points, which "
              "would reward tiny fronts; such fronts are left out of the Spacing means and tests (the tests use the "
              "instances where both methods have fronts of 3 or more points; see the instances column of tests.csv).", "",
          "## Per size, objective units (mean over the instances of that size)", ""]
    for n in sorted({r["n"] for r in cls if r["n"] != "all"}):
        rows = {r["method"]: r for r in cls if r["n"] == n and r["scenario"] == "all"}
        L += [f"**{n} jobs** ({rows[methods[0]]['instances']} instances)", "",
              "| Metric | " + " | ".join(methods) + f" | {REF} | Best goal |", "|---" * (len(methods) + 3) + "|"]
        for c, (label, goal) in METRICS.items():
            vals = {m: rows[m][c] for m in methods if m in rows}
            L.append(f"| {label} | " + " | ".join(_cells(vals, goal, methods)) + f" | {_fmt(rows[REF][c])} | "
                     f"{GOAL_TEXT[goal]} |")
        L.append("")
    if tst:
        L += ["## Paired tests (instance means, normalised metrics; Wilcoxon signed-rank, Holm over the metrics)", "",
              "| Jobs | Pair | Metric | Mean a | Mean b | a better / tie / b better | Holm p | Verdict |",
              "|---|---|---|---|---|---|---|---|"]
        for r in tst:
            L.append(f"| {r['n']} | {r['a']} vs {r['b']} | {r['metric']} | {r['mean_a']:.4f} | {r['mean_b']:.4f} | "
                     f"{r['a_better']} / {r['ties']} / {r['b_better']} | {r['p_holm']:.2g} | {r['verdict']} |")
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main():
    src = sources()
    methods = [m for m in ("TJIT-MA", "PSO", "TJIT-ABAC") if m in src]
    if not methods:
        raise SystemExit("no method has data: check TJITMA_RUNS, PSO and ABAC_RUNS")
    print("methods: " + ", ".join(f"{m} ({len(src[m])} instances, "
                                  f"{sum(len(v) for v in src[m].values())} runs)" for m in methods))
    os.makedirs(OUT, exist_ok=True)
    runs, inst = measure(src)
    write_csv(runs, os.path.join(OUT, "by_run.csv"))
    write_csv(inst, os.path.join(OUT, "by_instance.csv"))
    instance_tables(inst, methods, OUT)
    fair = complete(inst, methods)
    cls = by_class(fair, methods)
    write_csv(cls, os.path.join(OUT, "by_class.csv"))
    tst = tests(fair, methods) if len(methods) > 1 else []
    write_csv(tst, os.path.join(OUT, "tests.csv"))
    summary(OUT, methods, src, inst, fair, cls, tst)
    if FIGURES and fair:
        figure(fair, methods, OUT)
    print(f"compared on {len({r['instance'] for r in fair})} instances; tables and figure in {OUT}")
    with open(os.path.join(OUT, "summary.md"), encoding="utf-8") as f:
        print(f.read())


if __name__ == "__main__":
    main()
