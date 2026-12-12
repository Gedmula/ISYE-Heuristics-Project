"""Phase 3 analysis: the candidate settings compared on the generated holdout instances (called by analyze.py).

Unit of analysis: the instance.  Each arm's RHD is averaged over the 5 seeds of an instance (the seeds are common
random numbers, so arms are paired on instance and seed), and the arms are compared on those instance means:
    Friedman test over the arms (instances = blocks), per size and over all instances
    pairwise Wilcoxon signed-rank tests, Holm-adjusted over the pairs of each group
    mean paired difference with a 95 % bootstrap interval (instances resampled), wins / ties / losses
A size's "best group" is the arm with the lowest mean RHD and every arm not significantly worse than it.

results/doe_rsm/phase3/analysis/
    summary.csv        runs, mean / median / sd / worst RHD, mean seconds per arm x size (x class)
    settings.csv       the parameters each arm actually ran with at each size (after scaling and its limits)
    friedman.csv       Friedman chi^2, p and mean rank of every arm per group
    pairwise.csv       every pair per group: mean difference [95 % CI], wins/ties/losses, Wilcoxon p, Holm p
    instance_means.csv mean RHD per arm x instance
    report.txt         the above in words, and the best group per size
    fig_rhd_by_size.png, fig_diff_vs_tuned.png
"""
import itertools
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from doe_rsm import config as cfg                               # noqa: E402

INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e7e7e7"
ARM_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]      # categorical slots 1-4, fixed order (cfg.P3_ARMS)
ARM_MARKERS = ["o", "s", "^", "D"]                              # secondary encoding: three slots are < 3:1 on white
LABELS = {"tuned": "current tuned", "p2_scaled": "phase 2 scaled", "p2b_fixed": "phase 2b fixed",
          "p2b_scaled": "phase 2b scaled"}
KEYS = ["N", "L_TS", "Lc", "stagnation_gens", "intensify_every", "intensify_iters", "p_ls", "pc", "eps_r", "pm",
        "theta", "p_min", "immigrant_frac"]
N_BOOT = 2000


def _boot_ci(d, rng):
    if len(d) < 2 or np.ptp(d) == 0:
        return float(np.mean(d)), float(np.mean(d))
    m = rng.choice(d, size=(N_BOOT, len(d)), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(np.where(ok, p, np.inf))
    m, run = ok.sum(), 0.0
    for r, i in enumerate(idx[:m]):
        run = max(run, min(1.0, (m - r) * p[i]))
        out[i] = run
    return out


def _tests(W, arms, group, rng):
    """W: instances x arms (instance-mean RHD).  -> friedman row, pairwise rows."""
    from scipy.stats import friedmanchisquare, rankdata, wilcoxon
    X = W[arms].to_numpy()
    ranks = np.apply_along_axis(rankdata, 1, X).mean(axis=0)
    if np.ptp(X) == 0:
        chi, p = 0.0, 1.0
    else:
        chi, p = friedmanchisquare(*X.T)
    fr = dict(group=group, instances=len(X), chi2=chi, p=p,
              **{f"mean_RHD_{a}": W[a].mean() for a in arms}, **{f"mean_rank_{a}": r for a, r in zip(arms, ranks)})
    pairs = []
    for a, b in itertools.combinations(arms, 2):
        d = (W[a] - W[b]).to_numpy()
        nz = d[np.abs(d) > 1e-9]
        pw = float(wilcoxon(nz).pvalue) if len(nz) >= 1 and np.ptp(np.r_[nz, 0]) > 0 else 1.0
        lo, hi = _boot_ci(d, rng)
        pairs.append(dict(group=group, a=a, b=b, mean_a=W[a].mean(), mean_b=W[b].mean(), mean_diff=d.mean(),
                          ci_lo=lo, ci_hi=hi, a_better=int((d < -1e-9).sum()), ties=int((np.abs(d) <= 1e-9).sum()),
                          b_better=int((d > 1e-9).sum()), p=pw))
    for r, h in zip(pairs, _holm([r["p"] for r in pairs])):
        r["p_holm"] = h
    return fr, pairs


def _best_group(fr, pairs, arms):
    best = min(arms, key=lambda a: fr[f"mean_RHD_{a}"])
    tied = [best]
    for a in arms:
        if a == best:
            continue
        r = next(x for x in pairs if {x["a"], x["b"]} == {a, best})
        if not (r["p_holm"] < cfg.P3_ALPHA):
            tied.append(a)
    return best, tied


def _settings(runs):
    rows = {}
    for r in runs:
        s = r["spec"]
        key = (s["config_id"], s["n"])
        if key not in rows:
            used = r["stats"].get("params_used", {})
            rows[key] = dict(arm=s["config_id"], n=s["n"], **{k: used.get(k) for k in KEYS})
    order = {a: i for i, a in enumerate(cfg.P3_ARMS)}
    return sorted(rows.values(), key=lambda x: (order.get(x["arm"], 99), x["n"]))


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9c9c9c")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _figures(W, sizes, arms, out, rng):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 150})
    x = np.arange(len(sizes))
    dodge = np.linspace(-0.18, 0.18, len(arms))

    # 1. mean RHD by size, 95 % bootstrap interval over instances
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ends = []
    for k, a in enumerate(arms):
        m, lo, hi = [], [], []
        for n in sizes:
            v = W.loc[W.n == n, a].to_numpy()
            m.append(v.mean())
            ci = _boot_ci(v, rng)
            lo.append(v.mean() - ci[0])
            hi.append(ci[1] - v.mean())
        ax.errorbar(x + dodge[k], m, yerr=[lo, hi], color=ARM_COLORS[k], marker=ARM_MARKERS[k], ms=6, lw=2,
                    capsize=0, elinewidth=1.5, label=LABELS.get(a, a), mec="white", mew=1)
        ends.append([m[-1], LABELS.get(a, a)])
    ax.set_ylim(bottom=0)
    gap = 0.06 * ax.get_ylim()[1]                 # end labels: keep them at least gap apart (no collisions)
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for y, text in ends:
        ax.text(x[-1] + 0.3, y, text, fontsize=7.5, color=INK, va="center")
    ax.set_xticks(x, [str(n) for n in sizes])
    ax.set_xlim(-0.4, len(sizes) + 0.35)
    ax.set_xlabel("jobs n", color=INK2, fontsize=8)
    ax.set_ylabel("mean RHD (%) over instances", color=INK2, fontsize=8)
    ax.set_title("Mean RHD per setting on the holdout instances, by size (95 % bootstrap interval over instances)",
                 fontsize=8.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.13))
    ax.set_ylim(bottom=0)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_rhd_by_size.png"))
    plt.close(fig)

    # 2. paired difference to the current tuned setting (negative = better than tuned)
    others = [a for a in arms if a != "tuned"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.axhline(0, color=INK2, lw=1)
    dd = np.linspace(-0.12, 0.12, len(others))
    for k, a in enumerate(others):
        c = arms.index(a)
        m, lo, hi = [], [], []
        for n in sizes:
            d = (W.loc[W.n == n, a] - W.loc[W.n == n, "tuned"]).to_numpy()
            ci = _boot_ci(d, rng)
            m.append(d.mean())
            lo.append(d.mean() - ci[0])
            hi.append(ci[1] - d.mean())
        ax.errorbar(x + dd[k], m, yerr=[lo, hi], color=ARM_COLORS[c], marker=ARM_MARKERS[c], ms=6, lw=0,
                    elinewidth=1.5, label=LABELS.get(a, a), mec="white", mew=1)
    ax.set_xticks(x, [str(n) for n in sizes])
    ax.set_xlabel("jobs n", color=INK2, fontsize=8)
    ax.set_ylabel("RHD minus current tuned (pp)", color=INK2, fontsize=8)
    ax.set_title("Paired difference to the current tuned setting per size (below 0 = better; 95 % bootstrap "
                 "interval)", fontsize=8.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.13))
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_diff_vs_tuned.png"))
    plt.close(fig)


def run(rows, out, runs):
    rng = np.random.default_rng(20261212)
    df = pd.DataFrame(rows)
    arms = [a for a in cfg.P3_ARMS if a in set(df.arm)]
    sizes = sorted(df.n.unique())

    # ---- summaries
    summ = []
    for a in arms:
        for n in sizes + ["all"]:
            for th in ["all"] + cfg.CLASSES:
                s = df[(df.arm == a) & ((df.n == n) if n != "all" else True) & ((df.thermal == th) if th != "all"
                                                                                   else True)]
                if len(s):
                    summ.append(dict(arm=a, n=n, thermal=th, runs=len(s), mean_RHD=s.RHD.mean(),
                                     median_RHD=s.RHD.median(), sd_RHD=s.RHD.std(ddof=1), worst_RHD=s.RHD.max(),
                                     share_zero=(s.RHD <= 1e-9).mean(), mean_seconds=s.seconds.mean()))
    pd.DataFrame(summ).to_csv(os.path.join(out, "summary.csv"), index=False, float_format="%.6g")
    sett = _settings(runs)
    pd.DataFrame(sett).to_csv(os.path.join(out, "settings.csv"), index=False)

    # ---- instance means, complete blocks only (every arm, every seed)
    cnt = df.groupby(["instance", "arm"]).RHD.count().unstack()
    full = cnt.index[(cnt[arms] == len(cfg.P3_SEEDS)).all(axis=1)] if not cfg.DRY_RUN else cnt.dropna().index
    W = df[df.instance.isin(full)].pivot_table(index="instance", columns="arm", values="RHD", aggfunc="mean")
    W = W.join(df.groupby("instance")[["n", "thermal"]].first())
    W.to_csv(os.path.join(out, "instance_means.csv"), float_format="%.6g")

    fried, pairs, best = [], [], {}
    for g in sizes + ["all"]:
        Wg = W if g == "all" else W[W.n == g]
        if len(Wg) < 2:
            continue
        fr, pw = _tests(Wg, arms, g, rng)
        fried.append(fr)
        pairs += pw
        best[g] = _best_group(fr, pw, arms)
    pd.DataFrame(fried).to_csv(os.path.join(out, "friedman.csv"), index=False, float_format="%.6g")
    pd.DataFrame(pairs).to_csv(os.path.join(out, "pairwise.csv"), index=False, float_format="%.6g")
    _figures(W, sizes, arms, out, rng)
    _report(out, df, W, arms, sizes, fried, pairs, best, sett)


def _report(out, df, W, arms, sizes, fried, pairs, best, sett):
    L = [f"phase3: confirmation on the generated holdout instances (no official instance used); {len(df)} runs, {df.instance.nunique()} instances, "
         f"{len(cfg.P3_SEEDS)} seeds per instance and arm (common random numbers), budget {cfg.BUDGET:,}",
         f"instances analysed (every arm and seed complete): {len(W)}",
         "RHD (%) against the reference front of each instance: the union of every phase-3 front and the baselines.",
         "", "settings actually used (after size scaling and its limits):"]
    for r in sett:
        L.append(f"    {r['arm']:11s} n = {r['n']:3d}  " + "  ".join(
            f"{k}={r[k]:g}" for k in KEYS[:9] if r.get(k) is not None))
    L += ["", "mean RHD (%) per size [mean seconds]; instance means, so every instance weighs the same:"]
    head = "    " + "n".ljust(6) + "".join(f"{LABELS.get(a, a):>22s}" for a in arms)
    L.append(head)
    for g in sizes + ["all"]:
        Wg = W if g == "all" else W[W.n == g]
        dg = df if g == "all" else df[df.n == g]
        cells = [f"{Wg[a].mean():8.2f} [{dg[dg.arm == a].seconds.mean():5.1f} s]" for a in arms]
        L.append("    " + str(g).ljust(6) + "".join(f"{c:>22s}" for c in cells))
    L += ["", f"Friedman test over the arms (instances as blocks) and the best group (best arm and every arm not "
              f"significantly worse, Holm-adjusted Wilcoxon, alpha {cfg.P3_ALPHA}):"]
    for fr in fried:
        g = fr["group"]
        ranks = "  ".join(f"{a} {fr[f'mean_rank_{a}']:.2f}" for a in arms)
        b, tied = best[g]
        L.append(f"    n = {str(g):4s} chi2 = {fr['chi2']:7.2f}  p = {fr['p']:.2e}   mean ranks: {ranks}")
        L.append(f"             best: {b}   best group: {', '.join(tied)}")
    L += ["", "pairwise (a - b, pp; negative = a better), instance means, 95 % bootstrap CI, wins a / ties / wins b, "
              "Wilcoxon p (Holm within the group):"]
    for g in sizes + ["all"]:
        for r in [x for x in pairs if x["group"] == g]:
            star = " *" if r["p_holm"] < cfg.P3_ALPHA else ""
            L.append(f"    n = {str(g):4s} {r['a']:>11s} - {r['b']:<11s} {r['mean_diff']:+7.2f} "
                     f"[{r['ci_lo']:+6.2f}, {r['ci_hi']:+6.2f}]  {r['a_better']:3d}/{r['ties']:3d}/{r['b_better']:3d}"
                     f"  p = {r['p']:.2e}  Holm {r['p_holm']:.2e}{star}")
    text = "\n".join(L) + "\n"
    with open(os.path.join(out, "report.txt"), "w") as f:
        f.write(text)
    print(text)
