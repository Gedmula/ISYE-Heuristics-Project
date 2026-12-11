"""Analysis of a stage of the DOE extension (settings in doe_ext/config.py; no command-line options).

    python doe_ext/analyze.py        (from the code/ folder)

Reads results/doe_ext_<stage>/runs.jsonl and writes, to the same folder: metrics.csv (RHD of every run), summary.md,
and for stage "extend": effects.csv (main effects on RHD and log time, overall and by instance size), quadratic.csv
(curvature at the tuned setting), arms_vs_centre.csv (every design point against the tuned setting), recommendation.json
(the candidates for stage 7) and figures/; for stage "confirm": confirm.csv and figures/.

Definitions (as in the five-stage DOE): per instance, the shared reference front is the non-dominated union of every run
of the stage; ideal and nadir are the best and worst values over all those points; RHD = 100 (HV_ref - HV) / HV_ref with
the normalised hypervolume (reference point 1.1).  Runs are averaged over seeds per (arm, instance) first; inference
treats instances as the units (t-intervals and Wilcoxon tests over instances).  Time is analysed as log seconds.
"""
import collections
import csv
import json
import math
import os
import statistics as st
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from doe_ext import config as cfg                               # noqa: E402
from abac.pareto import hypervolume, nondominated               # noqa: E402

LARGE = 100                 # instances with at least this many jobs form the "large" group


def read(stage):
    path = os.path.join(cfg.out_dir(stage), "runs.jsonl")
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


def add_rhd(runs):
    by = collections.defaultdict(list)
    for r in runs:
        by[r["instance"]].append(r)
    for g, rs in by.items():
        pts = [tuple(p) for r in rs for p in r["front"]]
        ideal = [min(p[k] for p in pts) for k in (0, 1)]
        nadir = [max(p[k] for p in pts) for k in (0, 1)]
        for k in (0, 1):
            if nadir[k] <= ideal[k]:
                nadir[k] = ideal[k] + max(1, abs(ideal[k]) * .01)
        best = hypervolume(nondominated(pts), ideal, nadir)
        for r in rs:
            r["rhd"] = 100 * max(0.0, best - hypervolume([tuple(p) for p in r["front"]], ideal, nadir)) / best
    return runs


def t_ci(v):
    v = list(v)
    m = st.mean(v)
    if len(v) < 2:
        return m, m, m, float("nan")
    from scipy import stats
    se = st.stdev(v) / math.sqrt(len(v))
    t = stats.t.ppf(0.975, len(v) - 1)
    p = float(2 * stats.t.sf(abs(m) / se, len(v) - 1)) if se > 0 else (0.0 if m else 1.0)
    return m, m - t * se, m + t * se, p


def wilcoxon(d):
    nz = [x for x in d if abs(x) > 1e-12]
    if len(nz) < 6:
        return float("nan")
    from scipy.stats import wilcoxon as w
    return float(w(nz).pvalue)


def cells(runs):
    c = collections.defaultdict(list)
    for r in runs:
        c[(r["arm"], r["instance"])].append(r)
    return {k: dict(rhd=st.mean(x["rhd"] for x in v), logt=st.mean(math.log(x["seconds"]) for x in v), n=v[0]["n"],
                    runs=len(v), coded=v[0].get("coded"), rhd_sd=st.stdev([x["rhd"] for x in v]) if len(v) > 1 else 0.0)
            for k, v in c.items()}


def analyze_extend(runs, out):
    names = list(cfg.FACTORS)
    C = cells(runs)
    arms_ = sorted({a for a, _ in C})
    design = [a for a in arms_ if C[(a, next(g for b, g in C if b == a))]["coded"]]
    insts = sorted({g for _, g in C})
    groups = {"all": insts, "small (n < 100)": [g for g in insts if C[("centre", g)]["n"] < LARGE],
              "large (n >= 100)": [g for g in insts if C[("centre", g)]["n"] >= LARGE]}
    X = np.array([[1.0] + [C[(a, insts[0])]["coded"][f] for f in names] for a in design])
    # main effects per instance (effect = 2 x coefficient: change from the low to the high level)
    coef = {}
    for g in insts:
        for resp in ("rhd", "logt"):
            y = np.array([C[(a, g)][resp] for a in design])
            b, *_ = np.linalg.lstsq(X, y, rcond=None)
            coef[(g, resp)] = b
    eff = []
    for grp, gs in groups.items():
        if not gs:
            continue
        for i, f in enumerate(names, 1):
            lo, mid, hi = cfg.FACTORS[f]
            m, l, h, p = t_ci(2 * coef[(g, "rhd")][i] for g in gs)
            mt, lt, ht, pt = t_ci(2 * coef[(g, "logt")][i] for g in gs)
            eff.append(dict(group=grp, instances=len(gs), factor=f, low=lo, tuned=mid, high=hi, rhd_effect=m, rhd_lo=l, rhd_hi=h,
                            rhd_p=p, time_ratio=math.exp(mt), time_lo=math.exp(lt), time_hi=math.exp(ht), time_p=pt))
    write(os.path.join(out, "effects.csv"), eff)
    # curvature at the tuned setting: main effects + the pure quadratic of each factor, one factor at a time
    quad = []
    for i, f in enumerate(names, 1):
        Xq = np.column_stack([X, X[:, i] ** 2])
        vals = []
        for g in insts:
            y = np.array([C[(a, g)]["rhd"] for a in design])
            b, *_ = np.linalg.lstsq(Xq, y, rcond=None)
            vals.append(b[-1])
        m, l, h, p = t_ci(vals)
        quad.append(dict(factor=f, quadratic=m, lo=l, hi=h, p=p,
                         meaning="positive: the tuned level is a minimum along this factor (moving either way is worse)"))
    write(os.path.join(out, "quadratic.csv"), quad)
    # every design point against the tuned setting (the centre), paired by instance
    vs = []
    for a in design:
        if a == "centre":
            continue
        d = [C[(a, g)]["rhd"] - C[("centre", g)]["rhd"] for g in insts]
        tr = [C[(a, g)]["logt"] - C[("centre", g)]["logt"] for g in insts]
        m, l, h, _ = t_ci(d)
        vs.append(dict(arm=a, **{f: cfg.FACTORS[f][1 + C[(a, insts[0])]["coded"][f]] if C[(a, insts[0])]["coded"][f] in (-1, 0, 1) else None for f in names},
                       rhd_diff=m, ci_lo=l, ci_hi=h, wilcoxon_p=wilcoxon(d), time_ratio=math.exp(st.mean(tr)),
                       better=sum(x < 0 for x in d), worse=sum(x > 0 for x in d),
                       large_diff=st.mean(d[k] for k, g in enumerate(insts) if g in groups["large (n >= 100)"]) if groups["large (n >= 100)"] else None))
    vs.sort(key=lambda r: r["rhd_diff"])
    write(os.path.join(out, "arms_vs_centre.csv"), vs)
    # noise: the tuned setting's seed-to-seed spread (pure error) per instance
    noise = st.mean(C[("centre", g)]["rhd_sd"] for g in insts)
    # recommendation: move a factor only when the evidence says so
    rec, notes = {}, []
    for e in [x for x in eff if x["group"] == "all"]:
        f = e["factor"]
        better = "high" if e["rhd_effect"] < 0 else "low"
        level = cfg.FACTORS[f][2] if better == "high" else cfg.FACTORS[f][0]
        slower = e["time_p"] < cfg.ALPHA and ((e["time_ratio"] > 1) == (better == "high"))
        if e["rhd_p"] < cfg.ALPHA:
            rec.setdefault("quality", {})[f] = level
            notes.append(f"{f}: {better} level ({level}) improves RHD by {abs(e['rhd_effect']):.2f} (p {e['rhd_p']:.3g})"
                         + (f", at {e['time_ratio'] if better == 'high' else 1 / e['time_ratio']:.2f}x the time" if slower else ""))
        elif e["time_p"] < cfg.ALPHA and abs(e["rhd_effect"]) < noise:
            fast = "high" if e["time_ratio"] < 1 else "low"
            rec.setdefault("speed", {})[f] = cfg.FACTORS[f][2] if fast == "high" else cfg.FACTORS[f][0]
            notes.append(f"{f}: {fast} level saves time ({e['time_ratio'] if fast == 'high' else 1 / e['time_ratio']:.2f}x) "
                         f"with no significant RHD effect")
    best_point = vs[0] if vs else None
    cand = {}
    if rec.get("quality"):
        cand["cand_quality"] = dict(rec["quality"])
    if rec.get("quality") or rec.get("speed"):
        cand["cand_both"] = {**rec.get("speed", {}), **rec.get("quality", {})}
    if best_point and best_point["ci_hi"] < 0:
        cand["best_point_" + best_point["arm"]] = {f: best_point[f] for f in names if best_point[f] is not None}
    with open(os.path.join(out, "recommendation.json"), "w") as f:
        json.dump(dict(candidates=cand, notes=notes, centre_seed_sd=noise), f, indent=1)
    figures_extend(eff, quad, vs, out)
    L = ["# DOE extension, stage 6 (region extension around the tuned setting)", "",
         f"{len(insts)} instances ({len(groups['large (n >= 100)'])} with at least {LARGE} jobs), {len(design)} design points "
         f"(definitive screening design of {len(names)} factors centred on the tuned setting), {len(runs)} runs at "
         f"{runs[0]['budget']:,} evaluations.  RHD against the stage's shared front per instance.  Seed-to-seed SD of the "
         f"tuned setting's RHD: {noise:.2f} points (mean over instances).", "",
         "## Main effects (all instances; RHD effect = high minus low level, negative favours the high level)", "",
         "| Factor | low / tuned / high | RHD effect [95 % CI] | p | time ratio high/low | p (time) | large-instance RHD effect |",
         "|---|---|---|---|---|---|---|"]
    lg = {e["factor"]: e for e in eff if e["group"] == "large (n >= 100)"}
    for e in [x for x in eff if x["group"] == "all"]:
        le = lg.get(e["factor"])
        L.append(f"| {e['factor']} | {e['low']} / {e['tuned']} / {e['high']} | {e['rhd_effect']:+.2f} [{e['rhd_lo']:+.2f}, {e['rhd_hi']:+.2f}] | "
                 f"{e['rhd_p']:.3g} | {e['time_ratio']:.3f} | {e['time_p']:.3g} | "
                 + (f"{le['rhd_effect']:+.2f} (p {le['rhd_p']:.3g})" if le else "–") + " |")
    L += ["", "## Curvature at the tuned setting (pure quadratic coefficient on RHD)", "", "| Factor | quadratic [95 % CI] | p |", "|---|---|---|"]
    L += [f"| {q['factor']} | {q['quadratic']:+.2f} [{q['lo']:+.2f}, {q['hi']:+.2f}] | {q['p']:.3g} |" for q in quad]
    L += ["", "## Best design points against the tuned setting (paired by instance)", "", "| Point | RHD difference [95 % CI] | Wilcoxon p | time ratio | better / worse |", "|---|---|---|---|---|"]
    L += [f"| {v['arm']} | {v['rhd_diff']:+.2f} [{v['ci_lo']:+.2f}, {v['ci_hi']:+.2f}] | {v['wilcoxon_p']:.3g} | {v['time_ratio']:.2f} | {v['better']} / {v['worse']} |" for v in vs[:8]]
    L += ["", "## Recommendation for stage 7", ""] + [f"- {n}" for n in notes] + ["", "Candidates (paste into config.CANDIDATES):", "",
                                                                                "```", json.dumps(cand, indent=1), "```"]
    if not cand:
        L += ["", "No factor moved significantly: the tuned setting is confirmed as locally optimal within the extended region."]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("wrote", os.path.join(out, "summary.md"))


def figures_extend(eff, quad, vs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = os.path.join(out, "figures")
    os.makedirs(fd, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    names = list(cfg.FACTORS)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 4.2), sharey=True)
    for k, (grp, col, dy) in enumerate((("all", "#2F6DB5", 0.0), ("large (n >= 100)", "#C2452D", 0.22))):
        E = {e["factor"]: e for e in eff if e["group"] == grp}
        if not E:
            continue
        for i, f in enumerate(names):
            e = E[f]
            y = i + dy
            sig = e["rhd_p"] < cfg.ALPHA
            a1.plot([e["rhd_lo"], e["rhd_hi"]], [y, y], color=col, lw=1.5)
            a1.scatter([e["rhd_effect"]], [y], color=col if sig else "white", edgecolors=col, zorder=3, s=22,
                       label=grp if i == 0 else None)
            sigt = e["time_p"] < cfg.ALPHA
            a2.plot([e["time_lo"], e["time_hi"]], [y, y], color=col, lw=1.5)
            a2.scatter([e["time_ratio"]], [y], color=col if sigt else "white", edgecolors=col, zorder=3, s=22)
    a1.axvline(0, color="k", lw=0.8)
    a2.axvline(1, color="k", lw=0.8)
    a1.set_yticks(range(len(names)), [f"{f} ({cfg.FACTORS[f][0]} → {cfg.FACTORS[f][2]})" for f in names])
    a1.invert_yaxis()
    a1.set_xlabel("RHD effect, high − low (points)\n< 0: the high level is better")
    a2.set_xlabel("run-time ratio high / low\n< 1: the high level is faster")
    a2.set_xscale("log")
    a1.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "effects.png"), dpi=180)
    plt.close(fig)
    if vs:
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        ax.scatter([v["time_ratio"] for v in vs], [v["rhd_diff"] for v in vs], s=18, color="#2F6DB5")
        for v in vs[:5]:
            ax.annotate(v["arm"], (v["time_ratio"], v["rhd_diff"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(1, color="k", lw=0.8)
        ax.set_xlabel("time ratio to the tuned setting")
        ax.set_ylabel("RHD difference to the tuned setting\n(negative: better than tuned)")
        fig.tight_layout()
        fig.savefig(os.path.join(fd, "points_vs_tuned.png"), dpi=180)
        plt.close(fig)


def analyze_confirm(runs, out):
    C = cells(runs)
    insts = sorted({g for _, g in C})
    rows = []
    for a in sorted({a for a, _ in C} - {"tuned"}):
        for grp, gs in (("all", insts), ("large (n >= 100)", [g for g in insts if C[("tuned", g)]["n"] >= LARGE]),
                        ("small (n < 100)", [g for g in insts if C[("tuned", g)]["n"] < LARGE])):
            if not gs:
                continue
            d = [C[(a, g)]["rhd"] - C[("tuned", g)]["rhd"] for g in gs]
            m, l, h, _ = t_ci(d)
            rows.append(dict(candidate=a, group=grp, instances=len(gs), rhd_diff=m, ci_lo=l, ci_hi=h, wilcoxon_p=wilcoxon(d),
                             time_ratio=math.exp(st.mean(C[(a, g)]["logt"] - C[("tuned", g)]["logt"] for g in gs)),
                             better=sum(x < 0 for x in d), worse=sum(x > 0 for x in d)))
    write(os.path.join(out, "confirm.csv"), rows)
    L = ["# DOE extension, stage 7 (confirmation against the tuned setting)", "",
         "| Candidate | Group | RHD difference [95 % CI] | Wilcoxon p | time ratio | better / worse |", "|---|---|---|---|---|---|"]
    L += [f"| {r['candidate']} | {r['group']} | {r['rhd_diff']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] | {r['wilcoxon_p']:.3g} | "
          f"{r['time_ratio']:.2f} | {r['better']} / {r['worse']} |" for r in rows]
    L += ["", "Adopt a candidate only if its all-instance interval lies below zero (or straddles it with a clear time saving) "
          "and it is worse on no more instances than chance would explain; then re-run the official batch with a new TAG."]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("wrote", os.path.join(out, "summary.md"))


def main():
    out = cfg.out_dir()
    runs = add_rhd(read(cfg.STAGE))
    write(os.path.join(out, "metrics.csv"), [dict(arm=r["arm"], instance=r["instance"], n=r["n"], seed=r["seed"], rhd=r["rhd"],
                                                    seconds=r["seconds"], evals=r["evals"], scouts=r["stats"].get("scouts"))
                                               for r in runs])
    (analyze_extend if cfg.STAGE == "extend" else analyze_confirm)(runs, out)


if __name__ == "__main__":
    main()
