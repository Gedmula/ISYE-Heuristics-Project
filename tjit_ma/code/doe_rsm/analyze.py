"""Analysis of config.PHASE (run from code/):  python doe_rsm/analyze.py

phase1 -> results/doe_rsm/phase1/analysis/: see screen.py
phase2, phase2b -> results/doe_rsm/<phase>/analysis/: see rsm.py (model, tables) and rsm_plots.py (figures)
phase3 -> results/doe_rsm/phase3/analysis/: see confirm.py

phase0 -> results/doe_rsm/phase0/analysis/
    runs.csv              one row per run: RHD (against the phase reference front), log(1 + RHD), time, generations
    summary.csv           mean / sd / worst RHD and time per arm x size (and x class)
    noise.csv             seed-to-seed noise per size: pooled within-cell SD of RHD and of log(1 + RHD); SD of the
                          paired (common random number) centre - tuned differences
    power.csv             replicates needed per size: Phase 1 (DSD main effect / factor x size interaction over the
                          full range) and Phase 3 (paired two-arm comparison), to detect P0_DELTA pp at P0_POWER
    tests.txt             paired Wilcoxon centre vs tuned (overall, per size), mixed model with arm x log2(n/50)
    smoke.csv             the all-low / all-high corners: completed, time, front size, RHD
    fig_rhd_by_size.png, fig_noise_by_size.png

RHD here is measured against a provisional reference (the union of this phase's fronts and the baselines).  The final
analysis re-scores every phase against one frozen reference; the within-instance noise is hardly affected by that.
"""
import csv
import glob
import json
import math
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from doe_rsm import config as cfg                               # noqa: E402
from doe.pipeline import front_metrics, reference               # noqa: E402
from doe_rsm.design import NAMES, encode, space                        # noqa: E402

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#1a1a1a", "#6b6b6b", "#e7e7e7"   # dataviz palette, light mode


def load(phase):
    runs = []
    for p in sorted(glob.glob(os.path.join(cfg.out_dir(phase), "runs", "*.json"))):
        with open(p) as f:
            runs.append(json.load(f))
    if not runs:
        raise SystemExit(f"no runs in {cfg.out_dir(phase)}: run python doe_rsm/run.py first")
    return runs


def score(runs, extra_ref=()):
    """One row per run, RHD against the reference front of its instance: the union of every front of the phase,
    of extra_ref (runs of other phases on the same instances) and of the baselines.  z_<factor> columns hold the
    coded values of the parameters actually used (integers rounded), when the run is a design point."""
    pool = list(runs) + list(extra_ref)
    rows = []
    for r in runs:
        s = r["spec"]
        ref, ideal, nadir = reference(False, s["instance"], s["instance_path"], pool)
        m = front_metrics(r["front"], ref, ideal, nadir)
        row = dict(arm=s["config_id"], instance=s["instance"], n=s["n"], thermal=s["thermal"],
                   replicate=s["replicate"], seed_index=s["rep"], RHD=m["RHD"], logRHD=math.log1p(m["RHD"]),
                   front_size=m["NNDS"], seconds=r["seconds"], evals=r["evals"],
                   generations=r["stats"].get("generations", 0))
        if s.get("coded") is not None:
            row.update({f"z_{f}": v for f, v in encode(s["params"], space(s["stage"])).items()})
        rows.append(row)
    return rows


def write(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def pooled_sd(groups):
    """Pooled within-group SD: sqrt(sum (n_g - 1) s_g^2 / sum (n_g - 1))."""
    num = den = 0.0
    for v in groups:
        if len(v) > 1:
            num += (len(v) - 1) * np.var(v, ddof=1)
            den += len(v) - 1
    return math.sqrt(num / den) if den else float("nan")


def _ceil(x):
    return math.ceil(x) if np.isfinite(x) else ""


def analyze_phase0(rows, out):
    from scipy.stats import norm, wilcoxon
    main = [r for r in rows if r["arm"] in ("centre", "tuned")]
    sizes = sorted({r["n"] for r in main})

    # ---- summaries
    summ = []
    for arm in ("centre", "tuned"):
        for n in sizes:
            for th in ["all"] + cfg.CLASSES:
                rs = [r for r in main if r["arm"] == arm and r["n"] == n and th in ("all", r["thermal"])]
                if rs:
                    v = [r["RHD"] for r in rs]
                    summ.append(dict(arm=arm, n=n, thermal=th, runs=len(rs), mean_RHD=np.mean(v),
                                     sd_RHD=np.std(v, ddof=1), worst_RHD=max(v),
                                     mean_seconds=np.mean([r["seconds"] for r in rs]),
                                     mean_generations=np.mean([r["generations"] for r in rs])))
    write(os.path.join(out, "summary.csv"), summ)

    # ---- noise per size, paired differences (common random numbers: same instance and seed index)
    key = {(r["arm"], r["instance"], r["seed_index"]): r for r in main}
    noise = []
    for n in sizes:
        cells = {}
        for r in main:
            if r["n"] == n:
                cells.setdefault((r["arm"], r["instance"]), []).append(r)
        d = [key[("centre", i, k)]["RHD"] - key[("tuned", i, k)]["RHD"]
             for (a, i, k) in key if a == "centre" and key[(a, i, k)]["n"] == n and ("tuned", i, k) in key]
        noise.append(dict(n=n, sd_RHD=pooled_sd([[x["RHD"] for x in v] for v in cells.values()]),
                          sd_logRHD=pooled_sd([[x["logRHD"] for x in v] for v in cells.values()]),
                          sd_paired_diff=float(np.std(d, ddof=1)) if len(d) > 1 else float("nan"),
                          mean_RHD=np.mean([r["RHD"] for r in main if r["n"] == n]), pairs=len(d)))
    write(os.path.join(out, "noise.csv"), noise)

    # ---- power: replicates needed to detect DELTA percentage points
    za, zb = norm.ppf(1 - cfg.ALPHA / 2), norm.ppf(cfg.P0_POWER)
    k = len(cfg.FACTORS)
    m = k + 1 if k % 2 else k                       # conference matrix order -> DSD with 2m + 1 rows
    m = m if all((m - 1) % q for q in range(2, int((m - 1) ** 0.5) + 1)) else m + 2
    sumz2 = 2 * (m - 1)                             # sum of z^2 of one DSD column (one replicate of the design)
    power = []
    for r in noise:
        s = r["sd_RHD"]
        # Phase 1: an effect over the full range (z = -1 -> +1) is 2 beta; SE(beta) = s / sqrt(sumz2 * R), R replicates
        R1 = (za + zb) ** 2 * s ** 2 / (sumz2 * (cfg.P0_DELTA / 2) ** 2)
        n3 = ((za + zb) * r["sd_paired_diff"] / cfg.P0_DELTA) ** 2
        R_plan = len(cfg.CLASSES) * cfg.REPLICATES * cfg.P1_SEEDS_BY_SIZE.get(r["n"], 0)
        mde = 2 * (za + zb) * s / math.sqrt(sumz2 * R_plan) if R_plan else float("nan")
        power.append(dict(n=r["n"], sd_RHD=s, mean_RHD=r["mean_RHD"], phase1_DSD_rows=2 * m + 1,
                          phase1_replicates_for_1pp=_ceil(R1), phase1_planned_replicates=R_plan,
                          phase1_MDE_full_range_pp=mde, phase3_paired_runs_for_1pp=_ceil(n3),
                          phase3_MDE_pp_per_size_100_pairs=(za + zb) * r["sd_paired_diff"] / math.sqrt(100)))
    write(os.path.join(out, "power.csv"), power)

    # ---- tests
    lines = [f"Phase 0: centre vs current tuned (C08); {len(main)} runs; paired by instance and seed index (CRN)", ""]
    allpairs = [(key[("centre", i, s)]["RHD"], key[("tuned", i, s)]["RHD"], key[("centre", i, s)]["n"])
                for (a, i, s) in key if a == "centre" and ("tuned", i, s) in key]
    for label, sel in [("all sizes", sizes)] + [(f"n = {n}", [n]) for n in sizes]:
        d = [c - t for c, t, n in allpairs if n in sel]
        nz = [x for x in d if abs(x) > 1e-9]
        p = wilcoxon(nz).pvalue if len(nz) >= 6 else float("nan")
        lines.append(f"  {label:10s} pairs {len(d):3d}  mean centre - tuned {np.mean(d):+7.2f} pp  "
                     f"median {np.median(d):+7.2f}  Wilcoxon p = {p:.4f}")
    try:
        import pandas as pd
        import statsmodels.formula.api as smf
        df = pd.DataFrame(main)
        df["l"] = np.log2(df["n"] / 50.0)
        df["centre"] = (df["arm"] == "centre").astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.mixedlm("logRHD ~ centre * l + C(thermal)", df, groups=df["instance"]).fit(reml=True)
        lines += ["", "Mixed model  log(1 + RHD) ~ arm * log2(n/50) + class + (1 | instance):", str(fit.summary())]
    except Exception as e:                           # analysis must not die on a model that does not converge
        lines += ["", f"mixed model failed: {e!r}"]
    with open(os.path.join(out, "tests.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:len(sizes) + 3]))

    # ---- smoke corners
    smoke = [r for r in rows if r["arm"] in ("all_low", "all_high")]
    write(os.path.join(out, "smoke.csv"), [dict(arm=r["arm"], instance=r["instance"], n=r["n"], RHD=r["RHD"],
                                                front_size=r["front_size"], seconds=r["seconds"],
                                                generations=r["generations"]) for r in smoke])
    figures_phase0(main, noise, out)
    return noise, power, smoke


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def figures_phase0(main, noise, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sizes = sorted({r["n"] for r in main})

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    rng = np.random.default_rng(0)
    for j, (arm, col, label) in enumerate([("centre", BLUE, "centre of the new ranges"),
                                           ("tuned", ORANGE, "current tuned setting (C08)")]):
        for i, n in enumerate(sizes):
            v = [r["RHD"] for r in main if r["arm"] == arm and r["n"] == n]
            x = i + (j - 0.5) * 0.3
            ax.scatter(x + rng.uniform(-0.06, 0.06, len(v)), v, s=10, color=col, alpha=0.55, linewidths=0,
                       label=label if i == 0 else None)
            ax.plot([x - 0.1, x + 0.1], [np.mean(v)] * 2, color=INK, linewidth=2)
    ax.set_xticks(range(len(sizes)), [str(n) for n in sizes])
    ax.set_xlabel("jobs n", color=INK2, fontsize=8)
    ax.set_ylabel("RHD (%)", color=INK2, fontsize=8)
    ax.set_title("RHD per run by instance size (black bar = mean; 3 classes x 5 seeds per size)",
                 fontsize=9, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_rhd_by_size.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=150)
    ax.plot(range(len(sizes)), [r["sd_RHD"] for r in noise], color=BLUE, linewidth=2, marker="o", markersize=5)
    for i, r in enumerate(noise):
        ax.annotate(f"{r['sd_RHD']:.1f}", (i, r["sd_RHD"]), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(sizes)), [str(n) for n in sizes])
    ax.set_xlabel("jobs n", color=INK2, fontsize=8)
    ax.set_ylabel("pooled seed-to-seed SD of RHD (pp)", color=INK2, fontsize=8)
    ax.set_title("Run-to-run noise by instance size (same instance and setting)", fontsize=9, color=INK, loc="left")
    ax.set_ylim(bottom=0)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_noise_by_size.png"))
    plt.close(fig)


def main():
    phase = cfg.PHASE
    out = os.path.join(cfg.out_dir(phase), "analysis")
    os.makedirs(out, exist_ok=True)
    runs = load(phase)
    extra = []                       # fronts of the other phases on the same instances strengthen the reference
    for other in ("phase0", "phase1", "phase2", "phase2b"):
        if phase == "phase3":        # the holdout instances: no tuning phase ran on them
            break
        if other != phase and os.path.isdir(os.path.join(cfg.out_dir(other), "runs")):
            mine = {r["spec"]["instance"] for r in runs}
            extra += [r for r in load(other) if r["spec"]["instance"] in mine]
    rows = score(runs, extra)
    write(os.path.join(out, "runs.csv"), rows)
    if phase == "phase0":
        analyze_phase0(rows, out)
    elif phase == "phase1":
        from doe_rsm import screen
        screen.run(rows, out)
    elif phase in cfg.RSM_PHASES:
        from doe_rsm import rsm
        rsm.run(rows, out, phase)
    elif phase == "phase3":
        from doe_rsm import confirm
        confirm.run(rows, out, runs)
    else:
        raise SystemExit(f"{phase}: analysis not built yet")
    print(f"tables and figures in {out}")


if __name__ == "__main__":
    main()
