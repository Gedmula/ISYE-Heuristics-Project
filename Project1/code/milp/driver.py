"""Driver of the MILP runs (used by milp/run.py).

For every instance it writes to <out>/<Class>/<n>Jobs/<instance>/:
    result.json     front, every point with its plan, every solve (status, time, bound), settings
    front.csv       the Pareto front (C_max, T_max) and whether each point is proven optimal
    figures/front.png             MILP front against the TJIT-MA front and the benchmark (if available)
    solutions/<min_Cmax|knee|min_Tmax>_{gantt,thermal,batches}.png and _assignment.csv
and over all instances in <out>: summary.csv (front, status, time and the comparison below).

Comparison (when the TJIT-MA results and/or the benchmark exist for the instance):
    found_by_tjitma   MILP points that the TJIT-MA front reaches (weakly dominates)
    RHD_*             relative hypervolume deficit (%) against the best known front = non-dominated
                      union of the MILP, TJIT-MA and benchmark points; 0 = equal to it.  When the
                      MILP front is proven, the best known front is the exact front.
    gapZ<a>_*         100 * (Z_a(front) - Z_a(MILP)) / Z_a(MILP), Z_a = min over the front of
                      a*C_max + (1-a)*T_max; benchmark Z_a = mean over its replications (as in
                      common/benchmark.py).  0 = optimal for that weight (when the MILP is proven)."""
import csv
import json
import os

from common import benchmark as bm
from common import plots
from common.evaluator import prepare
from common.instances import load
from common.pareto import hypervolume, nondominated, weakly
from common.runner import subdir
from milp.front import pareto_front

ALPHAS = bm.ALPHAS


def inst_dir(out_root, name, path=None):
    return os.path.join(out_root, subdir(name, path), name)


def read_results(out_root):
    """{instance: result dict} of every finished MILP run below out_root."""
    import glob
    out = {}
    for p in glob.glob(os.path.join(out_root, "**", "result.json"), recursive=True):
        try:
            with open(p) as f:
                r = json.load(f)
        except (OSError, ValueError):
            continue
        r["front"] = [tuple(x) for x in r["front"]]
        out[r["instance"]] = r
    return out


def solve_instance(path, settings, out_root, starts, figures=True, bp_front=None, ref=None):
    """Front of one instance, its files and figures; returns a one-line message.  Self-contained so it
    runs in a worker process.  starts: plans (JSON form) for warm starts."""
    inst = prepare(load(path))
    folder = inst_dir(out_root, inst["name"], path)
    os.makedirs(folder, exist_ok=True)
    res = pareto_front(inst, settings["TIME_LIMIT"], settings["POINT_LIMIT"], settings["STEP"],
                       settings["REL_GAP"], settings["ABS_GAP"], settings["THREADS"], starts,
                       log=lambda s: print(s, flush=True))
    res.update(instance=inst["name"], n=inst["n"], m=inst["m"], fingerprint=inst["fingerprint"],
               settings=settings, warm_start_plans=len(starts))
    with open(os.path.join(folder, "front.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["C_max", "T_max", "proven_optimal"])
        for p in res["points"]:
            if (p["C"], p["T"]) in res["front"]:
                w.writerow([p["C"], p["T"], int(p["optimal"])])
    if figures and res["points"]:
        plot_instance(os.path.join(folder, "figures", "front.png"), inst["name"], res, bp_front, ref)
        entries = [[(p["C"], p["T"]), p["wait"], tuple(tuple(tuple(x) for x in b) for b in p["plan"])]
                   for p in res["points"] if (p["C"], p["T"]) in res["front"]]
        plots.solution_figures(os.path.join(folder, "solutions"), inst, entries)
    tmp = os.path.join(folder, "result.json.tmp")
    with open(tmp, "w") as f:
        json.dump(res, f)
    os.replace(tmp, os.path.join(folder, "result.json"))   # written last: the run is complete
    state = "proven exact" if res["proven"] else f"NOT proven ({res['ended']})"
    return (f"  {inst['name']:20s} {len(res['front']):2d} Pareto points, {state}, {len(res['solves'])} solves, "
            f"{res['seconds']:.1f}s  -> {folder}")


# ============================================================================ comparison
def z(front, a):
    return min(a * c + (1 - a) * t for c, t in front)


def compare_row(r, bp_front=None, ref=None):
    """summary.csv row of one MILP result."""
    mt = bm.STEM.match(r["instance"])
    front = r["front"]
    row = dict(instance=r["instance"], n=r["n"], scenario=mt.group(3) if mt else "", points=len(front),
               proven=int(r["proven"]), ended=r["ended"], seconds=r["seconds"], solves=len(r["solves"]),
               binaries=r["binaries"], min_Cmax=min((c for c, _ in front), default=None),
               min_Tmax=min((t for _, t in front), default=None),
               front=" ".join(f"({c:g},{t:g})" for c, t in front))
    if not front:
        return row
    others = {}
    if bp_front:
        others["tjitma"] = [tuple(p) for p in bp_front]
    if ref is not None and bm.status(ref) == "compared":
        others["bench"] = bm.union_front(ref)
    if not others:
        return row
    best = nondominated(list(front) + [p for f in others.values() for p in f])
    allp = best + list(front) + [p for f in others.values() for p in f]
    ideal = (min(p[0] for p in best), min(p[1] for p in best))
    nadir = (max(p[0] for p in allp), max(p[1] for p in allp))
    hv_best = hypervolume(best, ideal, nadir)

    def rhd(f):
        return 100 * (hv_best - hypervolume(f, ideal, nadir)) / hv_best if hv_best > 0 else 0.0
    row["RHD_milp"] = rhd(front)
    for k, f in others.items():
        row[f"RHD_{k}"] = rhd(f)
    if "tjitma" in others:
        bp = others["tjitma"]
        row["tjitma_points"] = len(bp)
        row["found_by_tjitma"] = sum(any(weakly(q, p) for q in bp) for p in front)
        row["tjitma_better_points"] = sum(not any(weakly(p, q) for p in front) for q in bp)
    zb = bm.z_bench(ref) if "bench" in others else None
    for a in ALPHAS:
        zm = z(front, a)
        if "tjitma" in others:
            row[f"gapZ{a:g}_tjitma"] = 100 * (z(others["tjitma"], a) - zm) / zm if zm > 0 else 0.0
        if zb is not None and zb[a] == zb[a]:
            row[f"gapZ{a:g}_bench"] = 100 * (zb[a] - zm) / zm if zm > 0 else 0.0
    return row


def plot_instance(path, name, res, bp_front=None, ref=None):
    fig, ax = plots.plt.subplots(figsize=(6.4, 4.4))
    plots._grid(ax)
    if ref is not None and bm.status(ref) == "compared":
        pts = [p for v in ref["repo"].values() for p in v]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=10, color="#B8BDC7", zorder=2,
                   label="benchmark repository points")
        plots.staircase(ax, bm.union_front(ref), plots.COLORS["stbc"], "benchmark best front", marker="s", ms=5,
                        lw=1.3)
    if bp_front:
        plots.staircase(ax, bp_front, plots.COLORS["tjitma"], "TJIT-MA front", ms=7, lw=1.4)
    lab = "MILP front (proven exact)" if res["proven"] else "MILP front (not proven: time limit)"
    plots.staircase(ax, res["front"], plots.INK, lab, marker="D", ms=4, lw=1.1, zorder=5)
    ax.set_xlabel(r"$C_{\max}$ (makespan)")
    ax.set_ylabel(r"$T_{\max}$ (maximum tardiness)")
    ax.set_title(f"{name}: exact front vs heuristics")
    ax.legend(fontsize=7)
    return plots.save(fig, path)


def write_summary(out_root, rows):
    if not rows:
        return None
    keys = list(dict.fromkeys(k for r in rows for k in r))
    path = os.path.join(out_root, "summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    return path


def print_summary(rows):
    print(f"\n{'instance':22s}{'pts':>4s}{'proven':>8s}{'time s':>9s}{'TJIT-MA found':>15s}"
          f"{'RHD BP':>8s}{'RHD bench':>10s}{'gapZ0.5 BP':>12s}{'gapZ0.5 bench':>15s}")

    def f(v, fmt):
        return format(v, fmt) if isinstance(v, (int, float)) else "-"
    for r in rows:
        found = f"{r['found_by_tjitma']}/{r['points']}" if "found_by_tjitma" in r else "-"
        print(f"{r['instance']:22s}{r['points']:4d}{'yes' if r['proven'] else 'no':>8s}{r['seconds']:9.1f}"
              f"{found:>15s}{f(r.get('RHD_tjitma'), '8.2f'):>8s}{f(r.get('RHD_bench'), '10.2f'):>10s}"
              f"{f(r.get('gapZ0.5_tjitma'), '11.2f'):>11s}%{f(r.get('gapZ0.5_bench'), '14.2f'):>14s}%")
    print("(found = MILP Pareto points that TJIT-MA's front reaches; RHD = hypervolume deficit (%) against the best "
          "known front;\n gapZ0.5 = how far the best a=0.5 weighted value is above the MILP's (%); with a proven "
          "front, 0 means optimal)")
