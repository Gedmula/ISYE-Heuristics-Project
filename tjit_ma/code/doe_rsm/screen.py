"""Phase 1 analysis: definitive screening design x instance size (called by analyze.py).

Response y = log(1 + RHD); l = log2(n / 50), so a main effect is the effect at n = 50 and z x l is its change per
doubling of n.  Instances are fixed blocks (every instance sees every design row, so blocks are orthogonal to the
factors).  The variance of y differs by size, so every model is fitted by weighted least squares with weights
1 / sigma^2(size) estimated from the residuals of an unweighted first fit (two-step feasible GLS).

Step 1 (main effects, Jones & Nachtsheim 2011): y ~ blocks + sum z_f + sum z_f l.  The fold-over makes every main
effect and every z_f l column orthogonal to all quadratic and two-factor-interaction columns, so second-order effects
cannot bias these estimates (they only inflate the residual, which is conservative).  Per factor:
    t-test of the main effect beta_f (at n = 50), t-test of the size interaction gamma_f,
    joint F-test of (beta_f, gamma_f) = 0: "is the factor active at any size?";  Holm correction over the factors.
Step 2 (second order): main effects and size interactions of the active factors are kept; the quadratics of active
factors and the two-factor interactions between active factors (strong heredity) enter by forward selection on BIC.
Lack of fit: per size, the residual mean square of the final model against pure error from the replicated centre.
The same step-1 model is fitted to log(seconds), the run-time response.

Outputs (results/doe_rsm/phase1/analysis/): effects.csv, effects_time.csv, effects_by_size.csv, second_order.csv,
lack_of_fit.csv, recommendation.json, report.txt, fig_pareto.png, fig_effects_by_size.png
"""
import json
import math
import os
import warnings

import numpy as np

from doe_rsm import config as cfg
from doe_rsm.design import NAMES

BLUE, INK, INK2, GRID, MUTED = "#257de0", "#1a1a1a", "#6b6b6b", "#e7e7e7", "#c8c8c8"


def _frame(rows):
    import pandas as pd
    df = pd.DataFrame([r for r in rows if "z_N" in r])
    df["l"] = np.log2(df["n"] / 50.0)
    df["y"] = df["logRHD"]
    df["t"] = np.log(df["seconds"])
    for f in NAMES:
        df[f"zl_{f}"] = df[f"z_{f}"] * df["l"]
    return df


def _wls(df, formula, resp):
    """Two-step feasible GLS: OLS, then WLS with weights 1 / residual variance of each size."""
    import statsmodels.formula.api as smf
    f = formula.replace("RESP", resp)
    ols = smf.ols(f, df).fit()
    var = ols.resid.groupby(df["n"]).var()
    w = 1.0 / df["n"].map(var)
    return smf.wls(f, df, weights=w).fit(), var


def _holm(p):
    order = np.argsort(p)
    adj, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def step1(df, resp):
    terms = " + ".join([f"z_{f}" for f in NAMES] + [f"zl_{f}" for f in NAMES])
    fit, var = _wls(df, f"RESP ~ C(instance) + {terms}", resp)
    rows = []
    for f in NAMES:
        b, g = f"z_{f}", f"zl_{f}"
        joint = fit.f_test(f"{b} = 0, {g} = 0")
        rows.append(dict(factor=f, main_full_range=2 * fit.params[b], main_se=2 * fit.bse[b], main_p=fit.pvalues[b],
                         size_slope_full_range=2 * fit.params[g], size_slope_se=2 * fit.bse[g],
                         size_p=fit.pvalues[g], joint_F=float(np.squeeze(joint.fvalue)),
                         joint_p=float(np.squeeze(joint.pvalue))))
    adj = _holm(np.array([r["joint_p"] for r in rows]))
    adj_g = _holm(np.array([r["size_p"] for r in rows]))
    for r, a, ag in zip(rows, adj, adj_g):
        r["joint_p_holm"], r["size_p_holm"] = a, ag
        r["active"] = bool(a < cfg.P1_ALPHA)
        r["size_dependent"] = bool(ag < cfg.P1_ALPHA)
        # full-range effect at n = 50 as a ratio of (1 + RHD) [or of run time]: exp(effect)
        r["ratio_at_50"] = math.exp(r["main_full_range"])
    return fit, var, rows


def by_size(df, resp):
    import statsmodels.formula.api as smf
    out = []
    terms = " + ".join(f"z_{f}" for f in NAMES)
    for n in sorted(df["n"].unique()):
        sub = df[df["n"] == n]
        fit = smf.ols(f"{resp} ~ C(instance) + {terms}", sub).fit()
        ci = fit.conf_int()
        for f in NAMES:
            c = f"z_{f}"
            out.append(dict(factor=f, n=int(n), effect_full_range=2 * fit.params[c], se=2 * fit.bse[c],
                            lo=2 * ci.loc[c, 0], hi=2 * ci.loc[c, 1], p=fit.pvalues[c],
                            resid_sd=math.sqrt(fit.scale)))
    return out


def step2(df, active):
    """Forward selection (BIC) of second-order terms among the active factors, main effects of the active factors and
    their size interactions forced in.  Returns (final fit, selected terms, candidate list)."""
    base = ["C(instance)"] + [f"z_{f}" for f in active] + [f"zl_{f}" for f in active]
    cands = {}
    for i, f in enumerate(active):
        df[f"q_{f}"] = df[f"z_{f}"] ** 2
        cands[f"q_{f}"] = f"{f}^2"
        for g in active[i + 1:]:
            df[f"x_{f}__{g}"] = df[f"z_{f}"] * df[f"z_{g}"]
            cands[f"x_{f}__{g}"] = f"{f} x {g}"
    chosen = []
    fit, _ = _wls(df, "RESP ~ " + " + ".join(base), "y")
    while True:
        best = None
        for c in cands:
            if c in chosen:
                continue
            trial, _ = _wls(df, "RESP ~ " + " + ".join(base + chosen + [c]), "y")
            if best is None or trial.bic < best[1].bic:
                best = (c, trial)
        if best is None or best[1].bic >= fit.bic:
            break
        chosen.append(best[0])
        fit = best[1]
    return fit, chosen, cands


def lack_of_fit(df, fit):
    """Per size: residual mean square of the final model vs pure error of the replicated centre (same instance)."""
    from scipy.stats import f as fdist
    df = df.assign(res=fit.resid)
    out = []
    for n in sorted(df["n"].unique()):
        sub = df[df["n"] == n]
        cen = sub[sub["arm"] == "centre"]
        g = cen.groupby("instance")["y"]
        ss_pe = float(((cen["y"] - g.transform("mean")) ** 2).sum())
        df_pe = int((g.count() - 1).sum())
        ms_res = float((sub["res"] ** 2).sum()) / max(1, len(sub) - 1)   # df ignore the fitted terms: conservative
        ms_pe = ss_pe / df_pe if df_pe else float("nan")
        F = ms_res / ms_pe if ms_pe > 0 else float("nan")
        out.append(dict(n=int(n), resid_sd=math.sqrt(ms_res), pure_error_sd=math.sqrt(ms_pe) if ms_pe == ms_pe else
                        float("nan"), F=F, df_pe=df_pe,
                        p=float(1 - fdist.cdf(F, len(sub) - 1, df_pe)) if F == F else float("nan")))
    return out


def recommend(eff, eff_t, chosen, cands):
    active = [r["factor"] for r in eff if r["active"]]
    fixed = {}
    for r in eff:
        if not r["active"]:
            # inactive: centre of the range, unless the main effect points clearly one way (unadjusted p < 0.05) and
            # the faster direction agrees -> the end that is better for quality
            fixed[r["factor"]] = dict(coded=0.0, why="inactive (Holm): centre")
            if r["main_p"] < 0.05:
                fixed[r["factor"]] = dict(coded=-1.0 if r["main_full_range"] > 0 else 1.0,
                                          why=f"inactive after Holm but unadjusted p = {r['main_p']:.3f}: better end")
    return dict(active=active, size_dependent=[r["factor"] for r in eff if r["size_dependent"]],
                second_order=[cands[c] for c in chosen], fixed_for_phase2=fixed,
                time_active=[r["factor"] for r in eff_t if r["active"]])


def run(rows, out):
    df = _frame(rows)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit1, var1, eff = step1(df, "y")
        _, _, eff_t = step1(df, "t")
        bys = by_size(df, "y")
        active = [r["factor"] for r in eff if r["active"]]
        fit2, chosen, cands = step2(df, active) if active else (fit1, [], {})
        lof = lack_of_fit(df, fit2)

    from doe_rsm.analyze import write
    order = sorted(eff, key=lambda r: r["joint_p"])
    write(os.path.join(out, "effects.csv"), order)
    write(os.path.join(out, "effects_time.csv"), sorted(eff_t, key=lambda r: r["joint_p"]))
    write(os.path.join(out, "effects_by_size.csv"), bys)
    so = []
    for c in chosen:
        so.append(dict(term=cands[c], coef=fit2.params[c], se=fit2.bse[c], p=fit2.pvalues[c]))
    write(os.path.join(out, "second_order.csv"), so)
    write(os.path.join(out, "lack_of_fit.csv"), lof)
    rec = recommend(eff, eff_t, chosen, cands)
    with open(os.path.join(out, "recommendation.json"), "w") as f:
        json.dump(rec, f, indent=1)

    L = [f"Phase 1: definitive screening design ({len(NAMES)} factors, {df['arm'].nunique()} rows) x sizes "
         f"{sorted(int(v) for v in df['n'].unique())}; {len(df)} runs on {df['instance'].nunique()} instances",
         "Response log(1 + RHD); main effect = full-range effect (z -1 -> +1) at n = 50; size slope = its change per "
         "doubling of n.  WLS, residual SD by size: " +
         ", ".join(f"{n}: {math.sqrt(v):.3f}" for n, v in var1.items()), "",
         f"{'factor':16s} {'main@50':>8s} {'p':>8s} {'size slope':>10s} {'p':>8s} {'joint p':>9s} {'Holm':>8s}  "
         f"{'time main':>9s}"]
    tmap = {r["factor"]: r for r in eff_t}
    for r in order:
        L.append(f"{r['factor']:16s} {r['main_full_range']:+8.3f} {r['main_p']:8.4f} {r['size_slope_full_range']:+10.3f} "
                 f"{r['size_p']:8.4f} {r['joint_p']:9.2e} {r['joint_p_holm']:8.4f}  "
                 f"{tmap[r['factor']]['main_full_range']:+9.3f}{'  ACTIVE' if r['active'] else ''}"
                 f"{' size-dependent' if r['size_dependent'] else ''}")
    L += ["", f"active factors (Holm, alpha {cfg.P1_ALPHA}): {active}",
          f"second-order terms selected (BIC, strong heredity): {[cands[c] for c in chosen] or 'none'}"]
    for s in so:
        L.append(f"    {s['term']:28s} {s['coef']:+.3f} (se {s['se']:.3f}, p {s['p']:.4f})")
    L += [f"final model R^2 (weighted) = {fit2.rsquared:.3f}", "",
          "lack of fit per size (final model vs pure error at the centre):"]
    for r in lof:
        L.append(f"    n = {r['n']:3d}  resid SD {r['resid_sd']:.3f}  pure error SD {r['pure_error_sd']:.3f}  "
                 f"F = {r['F']:.2f}  p = {r['p']:.4f}")
    L += ["", "recommendation for phase 2:", json.dumps(rec, indent=1)]
    with open(os.path.join(out, "report.txt"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:len(NAMES) + 8]))
    figures(order, bys, out)
    return rec


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=7)
    ax.set_axisbelow(True)


def figures(order, bys, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Pareto of the joint F-test (-log10 Holm-adjusted p); bars of active factors in the series color
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    vals = [-math.log10(max(r["joint_p_holm"], 1e-300)) for r in order][::-1]
    names = [r["factor"] for r in order][::-1]
    cols = [BLUE if r["active"] else MUTED for r in order][::-1]
    ax.barh(range(len(vals)), vals, color=cols, height=0.6)
    ax.axvline(-math.log10(cfg.P1_ALPHA), color=INK2, linewidth=1, linestyle="--")
    ax.text(-math.log10(cfg.P1_ALPHA), len(vals) - 0.4, f" p = {cfg.P1_ALPHA} (Holm)", fontsize=7, color=INK2)
    ax.set_yticks(range(len(vals)), names, fontsize=7)
    ax.set_xlabel("-log10 Holm-adjusted p, joint test of main effect and size interaction", fontsize=7, color=INK2)
    ax.set_title("Factor screening: is the factor active at any instance size? (blue = active)", fontsize=9,
                 color=INK, loc="left")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_pareto.png"))
    plt.close(fig)

    # small multiples: full-range effect of each factor at each size, 95 % CI; shared y axis
    sizes = sorted({r["n"] for r in bys})
    ncol = 5
    nrow = math.ceil(len(order) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 2.0 * nrow), dpi=150, sharey=True)
    for ax in axes.flat[len(order):]:
        ax.axis("off")
    for ax, r in zip(axes.flat, order):
        pts = [b for b in bys if b["factor"] == r["factor"]]
        pts.sort(key=lambda b: b["n"])
        x = range(len(sizes))
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.plot(x, [b["effect_full_range"] for b in pts], color=BLUE if r["active"] else MUTED, linewidth=2,
                marker="o", markersize=4)
        for i, b in enumerate(pts):
            ax.plot([i, i], [b["lo"], b["hi"]], color=BLUE if r["active"] else MUTED, linewidth=1)
        ax.set_xticks(list(x), [str(n) for n in sizes])
        ax.set_title(r["factor"] + ("  (active)" if r["active"] else ""), fontsize=8, color=INK, loc="left")
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        _style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("effect on log(1+RHD)", fontsize=7, color=INK2)
    fig.suptitle("Full-range effect of each factor by instance size (jobs n), 95 % CI; below 0 = raising the factor "
                 "improves RHD", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_effects_by_size.png"))
    plt.close(fig)
