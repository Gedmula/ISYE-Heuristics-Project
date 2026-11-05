"""DOE figures (written to results/figures/):

pilot      pilot_Lc.png                       mean RHD (± sd) and runtime per candidate-list size
screen     screen_<alg>_main_effects.png      main effects of the three factors
           screen_<alg>_interactions.png      two-factor interaction plots
           screen_<alg>_top_configs.png       RHD distribution of the 10 best configurations
           screen_<alg>_by_instance.png       mean RHD per calibration instance, top 5 configurations
confirm    confirm_boxplot.png                RHD per (algorithm, configuration, switch)
           confirm_switch_ablation.png        tabu on/off effect per algorithm (mean ± sd)
           confirm_tradeoff.png               mean RHD vs mean runtime
           confirm_convergence.png            mean RHD vs evaluations (anytime), best configuration
           confirm_fronts.png                 per instance: reference front, best fronts of both algorithms
final      final_fronts.png                   per instance: reference, winner's fronts
           final_rhd_by_instance.png          RHD distribution per test instance
           final_solutions/<instance>/...     Gantt, thermal, batches, assignment CSV of the best run
"""
import itertools
import math
import os

import numpy as np

from common import plots
from common.plots import COLORS, GRID, INK, MUTED, NAMES, plt, save, staircase

LS = {"on": "-", "tabu": "-", "off": "--", "descent": "--", "none": ":"}
ORDER = {"on": 0, "tabu": 0, "off": 1, "descent": 1, "none": 2}   # with tabu first / darkest


def _grid(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def plot_main_effects(rows, factors, title, path):
    fig, axes = plt.subplots(1, len(factors), figsize=(4 * len(factors), 3.2), sharey=True)
    for ax, f in zip(np.atleast_1d(axes), factors):
        _grid(ax)
        levels = sorted(set(r[f] for r in rows))
        means = [np.mean([r["RHD"] for r in rows if r[f] == l]) for l in levels]
        sds = [np.std([r["RHD"] for r in rows if r[f] == l]) / math.sqrt(max(1, sum(r[f] == l for r in rows)))
               for l in levels]
        ax.errorbar([str(l) for l in levels], means, yerr=sds, marker="o", color=INK, lw=2, capsize=3)
        ax.set_xlabel(f)
    np.atleast_1d(axes)[0].set_ylabel("mean RHD (%)  ± s.e.")
    fig.suptitle(title, fontweight="bold")
    return save(fig, path)


def plot_interactions(rows, factors, title, path):
    pairs = list(itertools.combinations(factors, 2))
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.2 * len(pairs), 3.3))
    cmap = plt.get_cmap("viridis")
    for ax, (a, b) in zip(np.atleast_1d(axes), pairs):
        _grid(ax)
        la, lb = sorted(set(r[a] for r in rows)), sorted(set(r[b] for r in rows))
        for i, l2 in enumerate(lb):
            ax.plot([str(x) for x in la],
                    [np.mean([r["RHD"] for r in rows if r[a] == x and r[b] == l2]) for x in la],
                    marker="o", color=cmap(0.15 + 0.7 * i / max(1, len(lb) - 1)), label=f"{b} = {l2}")
        ax.set_xlabel(a)
        ax.legend(fontsize=7)
    np.atleast_1d(axes)[0].set_ylabel("mean RHD (%)")
    fig.suptitle(title, fontweight="bold")
    return save(fig, path)


def fig_pilot(summary, path):
    s = sorted(summary, key=lambda r: int(r["config"][2:]))
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    labels = [r["config"].replace("Lc", "L_c = ") for r in s]
    _grid(axes[0])
    axes[0].bar(labels, [r["mean_RHD"] for r in s], yerr=[r["sd_RHD"] for r in s], capsize=4,
                color=COLORS["blue"], width=0.55)
    axes[0].set_ylabel("mean RHD (%)  ± sd")
    axes[0].set_title("Quality")
    _grid(axes[1])
    axes[1].bar(labels, [r["mean_seconds"] for r in s], color=COLORS["stbc"], width=0.55)
    axes[1].set_ylabel("mean run time (s)")
    axes[1].set_title("Run time")
    fig.suptitle("Stage 0 pilot: candidate-list size (multi-start Pareto tabu search)", fontweight="bold")
    return save(fig, path)


def fig_screen(rows, summ, alg, factors, fdir):
    out = [plot_main_effects(rows, factors, f"{NAMES[alg]}: screening main effects",
                             os.path.join(fdir, f"screen_{alg}_main_effects.png")),
           plot_interactions(rows, factors, f"{NAMES[alg]}: screening interactions",
                             os.path.join(fdir, f"screen_{alg}_interactions.png"))]
    top = summ[:10]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    _grid(ax)
    data = [[r["RHD"] for r in rows if r["config"] == t["config"]] for t in top]
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops=dict(color=INK))
    for p in bp["boxes"]:
        p.set_facecolor(COLORS[alg])
        p.set_alpha(0.55)
    ax.set_xticks(range(1, len(top) + 1))
    ax.set_xticklabels([f"{t['config']}\n" + ", ".join(f"{f}={t[f]}" for f in factors) for t in top],
                       fontsize=6.5)
    ax.set_ylabel("RHD (%)")
    ax.set_title(f"{NAMES[alg]}: 10 best screening configurations")
    out.append(save(fig, os.path.join(fdir, f"screen_{alg}_top_configs.png")))
    insts = sorted(set(r["instance"] for r in rows))
    fig, ax = plt.subplots(figsize=(9, 3.4))
    _grid(ax)
    w = 0.8 / min(5, len(top))
    cmap = plt.get_cmap("viridis")
    for i, t in enumerate(top[:5]):
        ax.bar([k + i * w for k in range(len(insts))],
               [np.mean([r["RHD"] for r in rows if r["config"] == t["config"] and r["instance"] == g]) for g in insts],
               width=w, color=cmap(0.1 + 0.8 * i / 4), label=t["config"])
    ax.set_xticks([k + 0.4 - w / 2 for k in range(len(insts))])
    ax.set_xticklabels(insts)
    ax.set_ylabel("mean RHD (%)")
    ax.set_title(f"{NAMES[alg]}: top-5 configurations by calibration instance")
    ax.legend(fontsize=7, ncol=5)
    out.append(save(fig, os.path.join(fdir, f"screen_{alg}_by_instance.png")))
    return out


def _label(s):
    return f"{s['alg'].upper()} {s['config']} {s['switch']}"


def fig_confirm(rows, summ, results, ref_fn, metrics_fn, fdir):
    out = []
    # 1. boxplot per (alg, config, switch)
    fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(summ)), 3.8))
    _grid(ax)
    data = [[r["RHD"] for r in rows if (r["alg"], r["config"], r["switch"]) == (s["alg"], s["config"], s["switch"])]
            for s in summ]
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops=dict(color=INK))
    for p, s in zip(bp["boxes"], summ):
        p.set_facecolor(COLORS[s["alg"]])
        p.set_alpha(0.75 if s["switch"] in ("on", "tabu") else 0.35)
    ax.set_xticks(range(1, len(summ) + 1))
    ax.set_xticklabels([_label(s) for s in summ], rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("RHD (%)")
    ax.set_title("Confirmation (200k): ranked by mean RHD — dark = with tabu, light = without")
    out.append(save(fig, os.path.join(fdir, "confirm_boxplot.png")))
    # 2. switch ablation
    algs = sorted(set(s["alg"] for s in summ))
    fig, axes = plt.subplots(1, len(algs), figsize=(5 * len(algs), 3.4), squeeze=False)
    for ax, alg in zip(axes[0], algs):
        _grid(ax)
        sws = sorted(set(s["switch"] for s in summ if s["alg"] == alg), key=lambda x: ORDER.get(x, 3))
        cfgs = sorted(set(s["config"] for s in summ if s["alg"] == alg))
        w = 0.8 / len(sws)
        for i, sw in enumerate(sws):
            vals = [[r["RHD"] for r in rows if (r["alg"], r["config"], r["switch"]) == (alg, c, sw)] for c in cfgs]
            ax.bar([k + i * w for k in range(len(cfgs))], [np.mean(v) if v else 0 for v in vals],
                   yerr=[np.std(v) if v else 0 for v in vals], width=w, capsize=3,
                   color=COLORS[alg], alpha=[0.9, 0.55, 0.3][i % 3], label=sw)
        ax.set_xticks([k + 0.4 - w / 2 for k in range(len(cfgs))])
        ax.set_xticklabels(cfgs)
        ax.set_ylabel("mean RHD (%)  ± sd")
        ax.set_title(f"{NAMES[alg]}: effect of the tabu component")
        ax.legend(fontsize=8)
    out.append(save(fig, os.path.join(fdir, "confirm_switch_ablation.png")))
    # 3. quality vs time
    fig, ax = plt.subplots(figsize=(6, 4))
    _grid(ax)
    for s in summ:
        ax.scatter(s["mean_seconds"], s["mean_RHD"], color=COLORS[s["alg"]], s=40,
                   marker="o" if s["switch"] in ("on", "tabu") else ("s" if s["switch"] in ("off", "descent") else "^"),
                   edgecolor="white")
        ax.annotate(f"{s['config']} {s['switch']}", (s["mean_seconds"], s["mean_RHD"]), fontsize=6,
                    xytext=(3, 3), textcoords="offset points", color=MUTED)
    for alg in algs:
        ax.scatter([], [], color=COLORS[alg], label=NAMES[alg])
    ax.set_xlabel("mean run time (s)")
    ax.set_ylabel("mean RHD (%)")
    ax.set_title("Quality vs run time (circle: tabu, square: off/descent, triangle: none)")
    ax.legend(fontsize=8)
    out.append(save(fig, os.path.join(fdir, "confirm_tradeoff.png")))
    # 4. anytime convergence of each algorithm's best configuration, every switch
    fig, ax = plt.subplots(figsize=(7, 4))
    _grid(ax)
    for alg in algs:
        best_cfg = next(s["config"] for s in summ if s["alg"] == alg)
        for sw in sorted(set(s["switch"] for s in summ if s["alg"] == alg), key=lambda x: ORDER.get(x, 3)):
            runs = [r for r in results if r["spec"]["alg"] == alg and r["spec"]["config_id"] == best_cfg
                    and r["spec"]["switch"] == sw and r.get("trace")]
            if not runs:
                continue
            curves = []
            for r in runs:
                ref, ideal, nadir = ref_fn(r)
                curves.append([(e, metrics_fn(f, ref, ideal, nadir)["RHD"]) for e, _, f in r["trace"] if f])
            n = min(len(c) for c in curves)
            xs = [curves[0][i][0] for i in range(n)]
            ys = [np.mean([c[i][1] for c in curves]) for i in range(n)]
            ax.plot(xs, ys, color=COLORS[alg], ls=LS.get(sw, "-"), lw=1.8, label=f"{NAMES[alg]} {best_cfg} {sw}")
    ax.set_xlabel("evaluations")
    ax.set_ylabel("mean RHD (%)")
    ax.set_ylim(bottom=0)
    ax.set_title("Anytime behaviour (mean over instances × replications)")
    ax.legend(fontsize=7)
    out.append(save(fig, os.path.join(fdir, "confirm_convergence.png")))
    # 5. fronts per instance: best replication of each algorithm's best (config, switch)
    insts = sorted(set(r["instance"] for r in rows))
    out.append(_fronts_grid(insts, rows, results, ref_fn, summ, os.path.join(fdir, "confirm_fronts.png"),
                            "Confirmation: best fronts per calibration instance"))
    return out


def _fronts_grid(insts, rows, results, ref_fn, summ, path, title, winner_only=False):
    cols = 3
    nrow = math.ceil(len(insts) / cols)
    fig, axes = plt.subplots(nrow, cols, figsize=(4.4 * cols, 3.5 * nrow), squeeze=False)
    algs = sorted(set(s["alg"] for s in summ))
    for ax, g in zip(axes.flat, insts):
        _grid(ax)
        some = next(r for r in results if r["spec"]["instance"] == g)
        ref, ideal, nadir = ref_fn(some)
        staircase(ax, some.get("init_front") or [], COLORS["init"], "start (STBC)", ms=3)
        for alg in algs:
            s = next((x for x in summ if x["alg"] == alg), None)
            if s is None:
                continue
            cand = [r for r in rows if (r["alg"], r["config"], r["switch"], r["instance"]) ==
                    (alg, s["config"], s["switch"], g)]
            if not cand:
                continue
            best = min(cand, key=lambda r: r["RHD"])
            res = next(r for r in results if r["spec"]["alg"] == alg and r["spec"]["config_id"] == s["config"]
                       and r["spec"]["switch"] == s["switch"] and r["spec"]["instance"] == g
                       and r["spec"]["rep"] == best["rep"])
            staircase(ax, res["front"], COLORS[alg], f"{NAMES[alg]} (RHD {best['RHD']:.1f}%)", ms=4)
        staircase(ax, ref, INK, "reference", ms=3, lw=0.8, alpha=0.7, zorder=2)
        ax.set_title(g)
        ax.set_xlabel(r"$C_{\max}$")
        ax.set_ylabel(r"$T_{\max}$")
        ax.legend(fontsize=6)
    for ax in list(axes.flat)[len(insts):]:
        ax.axis("off")
    fig.suptitle(title, fontweight="bold")
    return save(fig, path)


def fig_final(rows, results, ref_fn, fdir, inst_loader):
    out = []
    insts = sorted(set(r["instance"] for r in rows))
    summ = [dict(alg=rows[0]["alg"], config=rows[0]["config"], switch=rows[0]["switch"])]
    out.append(_fronts_grid(insts, rows, results, ref_fn, summ, os.path.join(fdir, "final_fronts.png"),
                            f"Final runs: best front per test instance ({NAMES[rows[0]['alg']]})"))
    fig, ax = plt.subplots(figsize=(max(7, 0.7 * len(insts)), 3.6))
    _grid(ax)
    bp = ax.boxplot([[r["RHD"] for r in rows if r["instance"] == g] for g in insts], patch_artist=True,
                    widths=0.55, medianprops=dict(color=INK))
    for p in bp["boxes"]:
        p.set_facecolor(COLORS[rows[0]["alg"]])
        p.set_alpha(0.6)
    ax.set_xticks(range(1, len(insts) + 1))
    ax.set_xticklabels(insts, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("RHD (%)")
    ax.set_title("Final runs: RHD over replications per test instance")
    out.append(save(fig, os.path.join(fdir, "final_rhd_by_instance.png")))
    for g in insts:                                   # solution figures for the best replication
        best = min((r for r in rows if r["instance"] == g), key=lambda r: r["RHD"])
        res = next(r for r in results if r["spec"]["instance"] == g and r["spec"]["rep"] == best["rep"])
        if not res.get("plans"):
            continue
        inst = inst_loader(res["spec"]["instance_path"])
        entries = [[tuple(f), 0.0, tuple(tuple(tuple(x) for x in b) for b in plan)]
                   for f, plan in zip(res["front"], res["plans"])]
        plots.solution_figures(os.path.join(fdir, "final_solutions", g), inst, entries)
        plots.plot_front(os.path.join(fdir, "final_solutions", g, "front.png"),
                         {"init": (res.get("init_front") or [], COLORS["init"], "initial front (STBC)"),
                          res["spec"]["alg"]: (res["front"], COLORS[res["spec"]["alg"]], "final front")},
                         f"{g}: best final run (rep {best['rep']})")
    return out
