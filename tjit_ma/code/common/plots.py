"""Shared figures: Pareto fronts, convergence, front evolution, Gantt chart, thermal margins,
batch composition, and the algorithm-specific search-history plots."""
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.patches import Patch                 # noqa: E402
from matplotlib.ticker import MaxNLocator            # noqa: E402

from common.pareto import hypervolume, nondominated  # noqa: E402

INK, MUTED, GRID = "#1F2A44", "#5B6475", "#D9DDE5"
COLORS = {"blue": "#2F6DB5", "tjitma": "#D9822B", "stbc": "#8A909C", "rules": "#C2452D",
          "ref": INK, "init": "#8A909C"}
NAMES = {"tjitma": "TJIT-MA (GA)", "stbc": "STBC start", "ref": "reference"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold",
                     "axes.titlesize": 10, "legend.frameon": False, "figure.dpi": 110})


def _grid(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def staircase(ax, pts, color, label, marker="o", lw=1.6, ms=5, alpha=1.0, zorder=3):
    """Draw a front as an attainment staircase with markers."""
    pts = nondominated([tuple(p) for p in pts])
    if not pts:
        return
    xs, ys = [], []
    for i, (c, t) in enumerate(pts):
        if i:
            xs.append(c)
            ys.append(pts[i - 1][1])
        xs.append(c)
        ys.append(t)
    ax.plot(xs, ys, color=color, lw=lw, alpha=alpha, zorder=zorder, drawstyle="default")
    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker, color=color, ms=ms, label=label,
            alpha=alpha, zorder=zorder + 1, ls="none", markeredgecolor="white", markeredgewidth=0.6)


# ----------------------------------------------------------------------------- fronts
def plot_front(path, fronts, title, rules=None, highlight=None):
    """fronts: {name: (points, color, label)}; rules: dispatching rows (ASAP + TJIT points);
    highlight: {label: f} representative solutions."""
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    _grid(ax)
    for name, (pts, color, label) in fronts.items():
        staircase(ax, pts, color, label, ms=6 if name != "init" else 4,
                  alpha=1.0 if name != "init" else 0.8)
    if rules:
        for r in rules:
            if r.get("tjit_feasible"):
                ax.plot(r["tjit_cmax"], r["tjit_tmax"], "x", color=COLORS["rules"], ms=6)
                ax.annotate(r["rule"], (r["tjit_cmax"], r["tjit_tmax"]), fontsize=7, color=COLORS["rules"],
                            xytext=(3, 3), textcoords="offset points")
        ax.plot([], [], "x", color=COLORS["rules"], label="dispatching rules (TJIT-decoded)")
    if highlight:
        for lab, f in highlight.items():
            ax.annotate(lab, f, xytext=(8, 8), textcoords="offset points", fontsize=8, color=INK,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    ax.set_xlabel(r"$C_{\max}$ (makespan)")
    ax.set_ylabel(r"$T_{\max}$ (maximum tardiness)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return save(fig, path)


def box_of(fronts):
    pts = [tuple(p) for f in fronts for p in f]
    nd = nondominated(pts)
    ideal = (min(p[0] for p in nd), min(p[1] for p in nd))
    nadir = (max(p[0] for p in pts), max(p[1] for p in pts))
    return ideal, nadir


def plot_convergence(path, traces, init_fronts, title):
    """Hypervolume of the archive vs evaluations. traces: {name: (trace, color, label)} where
    trace = [(evals, seconds, front)]; the box spans all final and initial fronts."""
    allf = [tr[-1][2] for tr, _, _ in traces.values() if tr] + list(init_fronts)
    ideal, nadir = box_of(allf)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    _grid(ax)
    for name, (tr, color, label) in traces.items():
        if not tr:
            continue
        ax.plot([e for e, _, _ in tr], [hypervolume(f, ideal, nadir) for _, _, f in tr],
                color=color, lw=1.8, label=label)
    ax.set_xlabel("evaluations")
    ax.set_ylabel("archive hypervolume")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return save(fig, path)


def plot_front_evolution(path, trace, init_front, title, color):
    """Archive front at successive checkpoints (light = early, dark = late)."""
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    _grid(ax)
    staircase(ax, init_front, COLORS["init"], "initial (STBC)", ms=4)
    if trace:
        picks = sorted(set([0, len(trace) // 8, len(trace) // 4, len(trace) // 2, len(trace) - 1]))
        cmap = plt.get_cmap("Blues" if color == COLORS["blue"] else "Oranges")
        for i, idx in enumerate(picks):
            e, _, f = trace[idx]
            staircase(ax, f, cmap(0.35 + 0.65 * i / max(1, len(picks) - 1)), f"after {e:,} evals", ms=4)
    ax.set_xlabel(r"$C_{\max}$")
    ax.set_ylabel(r"$T_{\max}$")
    ax.set_title(title)
    ax.legend(fontsize=7)
    return save(fig, path)


# ----------------------------------------------------------------------------- algorithm-specific
def plot_ga_history(path, hist, archive_front, title):
    """TJIT-MA: population snapshots in objective space; rank-1 and archive size per generation."""
    gens = hist.get("gens", [])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax = axes[0]
    _grid(ax)
    if gens:
        picks = sorted(set([0, len(gens) // 4, len(gens) // 2, len(gens) - 1]))
        cmap = plt.get_cmap("Oranges")
        for i, g in enumerate(picks):
            pop = gens[g]["pop"]
            ax.scatter([f[0] for f in pop], [f[1] for f in pop], s=14,
                       color=cmap(0.3 + 0.7 * i / max(1, len(picks) - 1)), alpha=0.8, linewidths=0,
                       label=f"generation {g}")
    staircase(ax, archive_front, INK, "final archive", ms=5)
    ax.set_xlabel(r"$C_{\max}$")
    ax.set_ylabel(r"$T_{\max}$")
    ax.set_title("Population in objective space")
    ax.legend(fontsize=7)
    ax = axes[1]
    _grid(ax)
    if gens:
        g = list(range(len(gens)))
        ax.plot(g, [x["rank1"] for x in gens], color=COLORS["tjitma"], lw=1.6, label="rank-1 individuals")
        ax.plot(g, [x["archive"] for x in gens], color=INK, lw=1.6, label="archive size")
        for e in hist.get("immigrations", []):
            gi = next((i for i, x in enumerate(gens) if x["evals"] >= e), None)
            if gi is not None:
                ax.axvline(gi, color=COLORS["rules"], lw=0.6, alpha=0.6)
    ax.set_xlabel("generation")
    ax.set_ylabel("count")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title("Front growth (red: immigrations)")
    ax.legend(fontsize=7)
    fig.suptitle(title, fontweight="bold")
    return save(fig, path)


# ----------------------------------------------------------------------------- solutions
def _text_on(rgba):
    r, g, b = rgba[:3]
    return INK if 0.299 * r + 0.587 * g + 0.114 * b > 0.6 else "white"


def _batch_colors(K):
    """Consecutive batches get clearly different colours: the 10 dark tab20 hues, then the 10
    light ones (tab20 pairs a dark and a light shade of each hue)."""
    cmap = plt.get_cmap("tab20")
    order = list(range(0, 20, 2)) + list(range(1, 20, 2))
    return [cmap(order[k % 20]) for k in range(K)]


def plot_gantt(path, inst, det, title):
    """Stage 1 machines and the chamber.  Every Stage 1 job is coloured by its batch and labelled
    with its job number; chamber bars carry the batch number.  A line in the batch colour runs from
    each job's Stage 1 completion (the thermal wait) to the batch start and down to the chamber, so
    the jobs of a batch visibly join in one chamber bar."""
    m, bs = inst["m"], det["batches"]
    colors = _batch_colors(len(bs))
    width = max(12.0, 3 + 0.17 * inst["n"])
    xmax = det["cmax"] * 1.01
    pt_x = width * 72 * 0.9 / xmax                   # points per time unit (approx.)
    FS, ROW, BH, CH = 6.0, 0.42, 0.62, 0.8           # font size, inches per row, machine / chamber bar height
    rows = {mm: CH / 2 + 0.95 + (m - 1 - mm) for mm in range(m)}     # machines above the chamber
    y0, y1 = -CH / 2 - 0.2, rows[0] + 0.55
    fig, ax = plt.subplots(figsize=(width, (y1 - y0) * ROW + 1.0))   # plus title and axis label

    top = {}                                         # highest member row of each batch
    for r in det["jobs"]:
        y, k, col = rows[r["machine"]], r["batch"], colors[r["batch"]]
        top[k] = max(top.get(k, y), y)
        ax.barh(y, r["C1"] - r["S1"], left=r["S1"], height=BH, color=col, edgecolor="white", lw=0.6, zorder=3)
        if (r["C1"] - r["S1"]) * pt_x >= 12:
            ax.text((r["S1"] + r["C1"]) / 2, y, f"J{r['job'] + 1}", ha="center", va="center",
                    fontsize=6, color=_text_on(col), zorder=4)
        ax.plot([r["C1"], r["batch_start"]], [y - BH / 2 - 0.06] * 2, color=col, lw=1.0,
                ls=(0, (2, 1)), zorder=2)            # thermal wait
    for b in bs:
        k, col = b["batch"], colors[b["batch"]]
        ax.plot([b["start"]] * 2, [top[k] - BH / 2 - 0.06, CH / 2], color=col, lw=1.0, zorder=1)
        late = b["lateness"] > 1e-6
        ax.barh(0, b["P"], left=b["start"], height=CH, color=col,
                edgecolor=COLORS["rules"] if late else "white", lw=1.4 if late else 0.6, zorder=3)
        label = f"B{k + 1}"
        if b["P"] * pt_x >= 0.62 * FS * len(label) + 4:
            ax.text(b["start"] + b["P"] / 2, 0, label, ha="center", va="center", fontsize=FS,
                    fontweight="bold", color=_text_on(col), zorder=4)
    ax.set_yticks([0] + [rows[mm] for mm in range(m)])
    ax.set_yticklabels(["Chamber"] + [f"M{mm + 1}" for mm in range(m)])
    ax.set_ylim(y0, y1)
    ax.set_xlabel("time")
    ax.set_xlim(0, xmax)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(f"{title}   (C_max = {det['cmax']:.1f}, T_max = {det['tmax']:.1f})\n"
                 f"colour = batch; dashed = thermal wait; "
                 f"red outline = batch with a tardy job", fontsize=9)
    return save(fig, path)


def plot_thermal(path, inst, det, title):
    """Per job: waiting time vs its window W_j, and chamber-entry temperature vs T_min."""
    jobs = sorted(det["jobs"], key=lambda r: (r["batch"], r["job"]))
    x = range(len(jobs))
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.2), sharex=True)
    ax = axes[0]
    _grid(ax)
    ax.bar(x, [r["W"] for r in jobs], color=GRID, width=0.8, label=r"window $W_j^{\max}$")
    ax.bar(x, [r["wait"] for r in jobs], color=COLORS["blue"], width=0.5, label=r"wait $w_j$")
    ax.set_ylabel("time")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title(f"{title}: thermal margins (jobs ordered by batch)")
    ax = axes[1]
    _grid(ax)
    ax.bar(x, [r["T_entry"] for r in jobs], color=COLORS["tjitma"], width=0.6)
    ax.axhline(det["Tmin"], color=COLORS["rules"], lw=1.2, ls="--", label=r"$T_{\min}$")
    ax.set_ylim(det["Tmin"] * 0.9, inst["T0"] * 1.02)
    ax.set_ylabel("entry temperature (°C)")
    ax.set_xlabel("job (grouped by batch)")
    step = max(1, len(jobs) // 40)
    ax.set_xticks(list(x)[::step])
    ax.set_xticklabels([f"J{jobs[i]['job'] + 1}" for i in list(x)[::step]], rotation=90, fontsize=6)
    ax.legend(fontsize=8)
    return save(fig, path)


def plot_batches(path, inst, det, title):
    """Per batch: capacity use, processing time and lateness."""
    bs = det["batches"]
    k = [b["batch"] + 1 for b in bs]
    fig, axes = plt.subplots(3, 1, figsize=(12, 6), sharex=True)
    ax = axes[0]
    _grid(ax)
    ax.bar(k, [b["size"] / b["Q"] for b in bs], color=COLORS["blue"], width=0.7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("capacity used")
    ax.set_title(f"{title}: batch composition")
    ax = axes[1]
    _grid(ax)
    ax.bar(k, [b["P"] for b in bs], color=COLORS["tjitma"], width=0.7)
    ax.set_ylabel(r"$P_k$")
    ax = axes[2]
    _grid(ax)
    ax.bar(k, [b["lateness"] for b in bs], width=0.7,
           color=[COLORS["rules"] if b["lateness"] > 0 else COLORS["stbc"] for b in bs])
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylabel(r"$A_k - D_k$")
    ax.set_xlabel("batch")
    ax.legend(handles=[Patch(color=COLORS["rules"], label="late"), Patch(color=COLORS["stbc"], label="on time")],
              fontsize=8, ncol=2)
    return save(fig, path)


def solution_figures(folder, inst, entries, prefix=""):
    """Gantt, thermal and batch figures + assignment CSV for the representative solutions."""
    from common.schedule import detail, representatives, write_assignment_csv
    out = {}
    for label, e in representatives(entries).items():
        det = detail(inst, e[2])
        base = os.path.join(folder, f"{prefix}{label}")
        tt = f"{inst['name']} – {label.replace('_', ' ')}"
        out[label] = dict(f=e[0], gantt=plot_gantt(base + "_gantt.png", inst, det, tt),
                          thermal=plot_thermal(base + "_thermal.png", inst, det, tt),
                          batches=plot_batches(base + "_batches.png", inst, det, tt))
        write_assignment_csv(det, base + "_assignment.csv")
    return out
