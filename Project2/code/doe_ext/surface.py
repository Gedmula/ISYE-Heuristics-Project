"""Second-order analysis of DOE stage 6 (the extension): interactions, response surfaces and the joint desirability of
solution quality (RHD) and run time.  Settings below and in doe_ext/config.py; no command-line options.

    python doe_ext/surface.py        (from the code/ folder, after doe_ext/analyze.py)

Reads results/doe_ext_extend/metrics.csv.  Writes results/doe_ext_extend/surface/: models.csv (the fitted terms of both
responses), interactions.csv (every two-factor interaction and pure quadratic, tested one at a time), desirability.csv
(the optima for each weighting), candidates.json, surface.md and figures/ (main effects, interaction plots, response
surfaces, desirability surface and the predicted quality-time trade-off).

Method.
  Data: per (design point, instance) the mean RHD and the mean log run time over the seeds; instances are blocks.  A model
  is fitted to every instance separately on the 25 design points, and a term's estimate is the mean of its 16 per-instance
  coefficients, with a t-test over the instances (the instances are the units, as in analyze.py).
  Term selection (both responses): the ten main effects always; then forward selection over the 45 two-factor
  interactions and 10 pure quadratics, a term entering while its p < ENTER.  In a definitive screening design the
  interactions are orthogonal to the main effects but correlated with each other (|r| <= 0.4), so a selected interaction
  stands for its alias group; the quadratics are estimable because every factor has a centre level.
  Quality model for the optimisation: the RHD terms with p < KEEP_RHD (a shrunk model: the seed noise of RHD is large, so
  terms that are not supported are set to zero instead of chasing noise).  Time model: every selected term.
  Desirability (Derringer & Suich, 1980): d_q = ((U_q - RHD) / (U_q - L_q)) and d_t = ((U_t - ratio) / (U_t - L_t)),
  clipped to [0, 1], with L and U the best and worst predicted values over the region; D = (d_q^w_q d_t^w_t)^(1/(w_q+w_t)).
  The optimum is searched over the three-level grid (3^10 points) and refined continuously inside the coded cube;
  integer factors are rounded.  The predicted change at an optimum against the tuned setting is computed per instance
  from the per-instance coefficients, which gives its 95 % interval over the instances.
"""
import csv
import itertools
import json
import math
import os
import statistics as st
import sys
from collections import defaultdict

import numpy as np
from scipy import stats
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from doe_ext import config as cfg                               # noqa: E402
from doe_ext import design                                       # noqa: E402

ENTER = 0.05            # forward selection: a second-order term enters while its p-value is below this
KEEP_RHD = 0.20         # quality model used for the optimisation: RHD terms with p below this (others set to zero)
WEIGHTS = {             # name: (weight of quality, weight of time) in the overall desirability
    "balanced": (1.0, 1.0),
    "quality-first": (2.0, 1.0),
    "speed-first": (1.0, 2.0),
}
CHOSEN = "balanced"     # the weighting whose optimum goes to the official run
STEP = {                # an optimum is rounded to these steps (integers: SN, employed_best_of)
    "onlooker_ratio": 0.05, "p_repack": 0.05, "rp_hi": 0.05, "limit_factor": 0.5, "p_rand": 0.01, "eps_r": 0.05,
    "c_extra": 0.05, "mem_rho": 0.05}
SHORT = {"SN": "SN", "onlooker_ratio": "onlooker ratio", "p_repack": "p_repack", "rp_hi": "rp_hi",
         "limit_factor": "limit factor", "employed_best_of": "employed best-of", "p_rand": "p_rand", "eps_r": "eps_r",
         "c_extra": "p_tgt", "mem_rho": "mem_rho"}
BLUE, RED, GREEN, GREY, GOLD = "#2F6DB5", "#C2452D", "#1B8A5A", "#8A8984", "#C9962B"


# ============================================================================================== data
def load():
    names = list(cfg.FACTORS)
    coded = {a: c for a, c, _, _ in design.arms("extend")}
    cell = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(cfg.out_dir("extend"), "metrics.csv"))):
        cell[(r["arm"], r["instance"])].append((float(r["rhd"]), math.log(float(r["seconds"]))))
    insts = sorted({g for _, g in cell})
    arms = sorted(coded)
    X = np.array([[coded[a][f] for f in names] for a in arms], float)
    Y = np.array([[st.mean(x for x, _ in cell[(a, g)]) for g in insts] for a in arms])
    T = np.array([[st.mean(t for _, t in cell[(a, g)]) for g in insts] for a in arms])
    return names, arms, insts, X, Y, T


# ============================================================================================== models
class Model:
    """Terms: ('m', i) main effect, ('i', i, j) interaction, ('q', i) pure quadratic; coefficients per instance."""

    def __init__(self, terms, B):
        self.terms, self.B = terms, B                 # B: (1 + len(terms)) x instances

    @staticmethod
    def cols(X, terms):
        X = np.atleast_2d(X)
        out = [np.ones(len(X))]
        for t in terms:
            out.append(X[:, t[1]] if t[0] == "m" else (X[:, t[1]] * X[:, t[2]] if t[0] == "i" else X[:, t[1]] ** 2))
        return np.column_stack(out)

    @classmethod
    def fit(cls, X, M, terms):
        B = np.linalg.lstsq(cls.cols(X, terms), M, rcond=None)[0]
        return cls(terms, B)

    def coef(self):
        return self.B.mean(1)

    def predict(self, x, keep=None):
        b = self.coef() if keep is None else self.coef() * keep
        return self.cols(x, self.terms) @ b

    def per_instance(self, x, keep=None):
        B = self.B if keep is None else self.B * keep[:, None]
        return self.cols(x, self.terms) @ B          # points x instances


def tp(v):
    v = np.asarray(v, float)
    m = v.mean()
    se = v.std(ddof=1) / math.sqrt(len(v))
    t = stats.t.ppf(0.975, len(v) - 1)
    p = 2 * stats.t.sf(abs(m) / se, len(v) - 1) if se > 0 else 1.0
    return m, m - t * se, m + t * se, p


def label(t, names):
    if t[0] == "m":
        return names[t[1]]
    if t[0] == "i":
        return f"{names[t[1]]} × {names[t[2]]}"
    return f"{names[t[1]]}²"


def second_order(k):
    return [("i", i, j) for i, j in itertools.combinations(range(k), 2)] + [("q", i) for i in range(k)]


def select(X, M, k):
    base = [("m", i) for i in range(k)]
    chosen = []
    while True:
        best = None
        for t in second_order(k):
            if t in chosen:
                continue
            mdl = Model.fit(X, M, base + chosen + [t])
            p = tp(mdl.B[-1])[3]
            if best is None or p < best[1]:
                best = (t, p)
        if best is None or best[1] >= ENTER or len(base) + len(chosen) + 2 >= len(X) - 2:
            break
        chosen.append(best[0])
    return Model.fit(X, M, base + chosen)


def one_at_a_time(X, M, k, names, resp):
    """Every second-order term added alone to the main-effects model."""
    base = [("m", i) for i in range(k)]
    rows = []
    for t in second_order(k):
        m, lo, hi, p = tp(Model.fit(X, M, base + [t]).B[-1])
        rows.append(dict(response=resp, term=label(t, names), kind="interaction" if t[0] == "i" else "quadratic",
                         estimate=m, ci_lo=lo, ci_hi=hi, p=p))
    return sorted(rows, key=lambda r: r["p"])


def fit_stats(mdl, X, M):
    ybar = M.mean(1)
    Xm = Model.cols(X, mdl.terms)
    yhat = Xm @ mdl.coef()
    ss = ((ybar - ybar.mean()) ** 2).sum()
    h = np.diag(Xm @ np.linalg.pinv(Xm))
    e = (ybar - yhat) / np.maximum(1 - h, 1e-9)
    return 1 - ((ybar - yhat) ** 2).sum() / ss, 1 - (e ** 2).sum() / ss


# ============================================================================================== desirability
class Desirability:
    def __init__(self, mq, mt, keep, k, centre_t):
        self.mq, self.mt, self.keep, self.k, self.ct = mq, mt, keep, k, centre_t
        grid = np.array(list(itertools.product((-1.0, 0.0, 1.0), repeat=k)))
        q, r = self.rhd(grid), self.ratio(grid)
        self.Lq, self.Uq, self.Lt, self.Ut = q.min(), q.max(), r.min(), r.max()
        self.grid = grid

    def rhd(self, x):
        return self.mq.predict(x, self.keep)

    def ratio(self, x):
        return np.exp(self.mt.predict(x) - self.ct)

    def d(self, x):
        dq = np.clip((self.Uq - self.rhd(x)) / (self.Uq - self.Lq), 0, 1)
        dt = np.clip((self.Ut - self.ratio(x)) / (self.Ut - self.Lt), 0, 1)
        return dq, dt

    def D(self, x, w):
        dq, dt = self.d(x)
        return (np.maximum(dq, 1e-12) ** w[0] * np.maximum(dt, 1e-12) ** w[1]) ** (1 / sum(w))

    def optimum(self, w, snap):
        Dg = self.D(self.grid, w)
        starts = self.grid[np.argsort(-Dg)[:25]]
        best = None
        for x0 in starts:
            r = minimize(lambda x: -self.D(x[None, :], w)[0], x0, bounds=[(-1, 1)] * self.k, method="L-BFGS-B")
            x = snap(r.x)
            v = self.D(x[None, :], w)[0]
            if best is None or v > best[1] + 1e-9:
                best = (x, v)
        return best


# ============================================================================================== main
def main():
    names, arms, insts, X, Y, T = load()
    k = len(names)
    out = os.path.join(cfg.out_dir("extend"), "surface")
    figd = os.path.join(out, "figures")
    os.makedirs(figd, exist_ok=True)
    # ---- models
    mq_full = select(X, Y, k)
    mt = select(X, T, k)
    q_terms = [(t, tp(mq_full.B[i + 1])) for i, t in enumerate(mq_full.terms)]
    keep = np.array([1.0] + [1.0 if r[3] < KEEP_RHD else 0.0 for _, r in q_terms])
    # the eps_r curvature had p 0.077 in analyze.py: offer it to the quality model only if it clears KEEP_RHD
    eps_i = names.index("eps_r")
    mq_q = Model.fit(X, Y, mq_full.terms + [("q", eps_i)])
    pq = tp(mq_q.B[-1])[3]
    if ("q", eps_i) not in mq_full.terms and pq < KEEP_RHD:
        mq_full = mq_q
        q_terms = [(t, tp(mq_full.B[i + 1])) for i, t in enumerate(mq_full.terms)]
        keep = np.array([1.0] + [1.0 if r[3] < KEEP_RHD else 0.0 for _, r in q_terms])
    t_terms = [(t, tp(mt.B[i + 1])) for i, t in enumerate(mt.terms)]
    r2q, p2q = fit_stats(mq_full, X, Y)
    r2t, p2t = fit_stats(mt, X, T)
    rows = []
    for resp, terms, mdl in (("RHD", q_terms, mq_full), ("log time", t_terms, mt)):
        m, lo, hi, p = tp(mdl.B[0])
        rows.append(dict(response=resp, term="intercept", estimate=m, ci_lo=lo, ci_hi=hi, p=p, in_optimisation=True))
        for i, (t, (m, lo, hi, p)) in enumerate(terms):
            rows.append(dict(response=resp, term=label(t, names), estimate=m, ci_lo=lo, ci_hi=hi, p=p,
                             in_optimisation=bool(keep[i + 1]) if resp == "RHD" else True))
    write(os.path.join(out, "models.csv"), rows)
    inter = one_at_a_time(X, Y, k, names, "RHD") + one_at_a_time(X, T, k, names, "log time")
    write(os.path.join(out, "interactions.csv"), inter)
    # ---- desirability
    centre_t = mt.predict(np.zeros((1, k)))[0]
    Dz = Desirability(mq_full, mt, keep, k, centre_t)
    def snap(x):
        """Round a coded point to practical values: integers for SN and best-of, STEP for the others."""
        x = np.clip(np.asarray(x, float), -1, 1).copy()
        for i, f in enumerate(names):
            lo, mid, hi = cfg.FACTORS[f]
            v = design.decode({f: x[i]})[f]
            if f in STEP:
                v = round(round(v / STEP[f]) * STEP[f], 6)
            v = min(max(v, lo), hi)
            x[i] = (v - mid) / (hi - mid) if v >= mid else (v - mid) / (mid - lo)
        return np.round(x, 6)

    opt = {}
    for nm, w in WEIGHTS.items():
        x, v = Dz.optimum(w, snap)
        opt[nm] = (x, v)
    pts = dict(opt)
    pts["tuned (centre)"] = (np.zeros(k), Dz.D(np.zeros((1, k)), WEIGHTS[CHOSEN])[0])
    d11 = arms.index("D11")
    pts["best design point D11"] = (X[d11], Dz.D(X[d11][None, :], WEIGHTS[CHOSEN])[0])
    drows = []
    for nm, (x, v) in pts.items():
        dq, dt = Dz.d(x[None, :])
        diff_q = Dz.mq.per_instance(x[None, :], keep)[0] - Dz.mq.per_instance(np.zeros((1, k)), keep)[0]
        diff_t = Dz.mt.per_instance(x[None, :])[0] - Dz.mt.per_instance(np.zeros((1, k)))[0]
        mq_, lq, hq, pq_ = tp(diff_q)
        mt_, lt, ht, _ = tp(diff_t)
        dec = design.decode(dict(zip(names, x)))
        drows.append(dict(setting=nm, D=v, d_quality=dq[0], d_time=dt[0], pred_rhd=Dz.rhd(x[None, :])[0],
                          rhd_change=mq_, rhd_lo=lq, rhd_hi=hq, rhd_p=pq_, time_ratio=math.exp(mt_),
                          time_lo=math.exp(lt), time_hi=math.exp(ht), **dec))
    write(os.path.join(out, "desirability.csv"), drows)
    chosen = design.decode(dict(zip(names, opt[CHOSEN][0])))
    tuned = {f: v[1] for f, v in cfg.FACTORS.items()}
    changes = {f: v for f, v in chosen.items() if v != tuned[f]}
    json.dump(dict(chosen=CHOSEN, weights=WEIGHTS[CHOSEN], params=chosen, changes_from_tuned=changes,
                   all={nm: design.decode(dict(zip(names, x))) for nm, (x, _) in opt.items()}),
              open(os.path.join(out, "candidates.json"), "w"), indent=1)
    # ---- observed check: the design points closest to the optimum
    figures(names, arms, X, Y, T, mq_full, mt, keep, Dz, opt, pts, figd, inter)
    report(out, names, insts, X, Y, q_terms, t_terms, keep, r2q, p2q, r2t, p2t, inter, drows, chosen, changes)


# ============================================================================================== figures
def figures(names, arms, X, Y, T, mq, mt, keep, Dz, opt, pts, figd, inter):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"]})
    k = len(names)
    ci = arms.index("centre")
    Yc = Y - Y.mean(0, keepdims=True) + Y.mean()            # instance-centred, back on the RHD scale
    Tr = np.exp(T - T[ci][None, :])                         # time ratio to the tuned setting, per instance
    xo = opt["balanced"][0]
    # 1. main-effects plots: level means of both responses (instance-centred), 95 % intervals over instances
    fig, axs = plt.subplots(2, k, figsize=(13, 4.4), sharey="row")
    for i, f in enumerate(names):
        for r, (M, ax, col) in enumerate(((Yc, axs[0, i], BLUE), (Tr, axs[1, i], RED))):
            ms, ls, hs = [], [], []
            for lv in (-1, 0, 1):
                rows = X[:, i] == lv
                per = M[rows].mean(0)
                m, lo, hi, _ = tp(per)
                ms.append(m), ls.append(lo), hs.append(hi)
            ax.errorbar([0, 1, 2], ms, yerr=[np.array(ms) - ls, np.array(hs) - ms], color=col, marker="o", ms=4,
                        capsize=2, lw=1.4)
            ax.set_xticks([0, 1, 2], [f"{v:g}" for v in cfg.FACTORS[f]])
            if r == 0:
                ax.set_title(SHORT[f], fontsize=9)
            ax.axvline(1, color=GREY, lw=0.5, ls=":")
    axs[0, 0].set_ylabel("mean RHD (%)")
    axs[1, 0].set_ylabel("time ratio to tuned")
    fig.suptitle("Main effects: level means over the 16 tuning instances (95 % intervals); the centre level is the "
                 "tuned setting", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(figd, "main_effects.png"), dpi=200)
    plt.close(fig)

    # 2. interaction plots: the strongest interactions of each response (one at a time on top of the main effects)
    def ipanel(ax, M, i, j, resp, p, col_lo, col_hi, scale):
        mdl = Model.fit(X, M, [("m", a) for a in range(k)] + [("i", i, j)])
        xs = np.linspace(-1, 1, 21)
        for lv, col, ls in ((-1, col_lo, "--"), (1, col_hi, "-")):
            g = np.zeros((len(xs), k))
            g[:, i] = xs
            g[:, j] = lv
            y = scale(mdl.predict(g))
            ax.plot(xs, y, color=col, ls=ls, lw=1.6, label=f"{SHORT[names[j]]} = {cfg.FACTORS[names[j]][0 if lv < 0 else 2]:g}")
            # observed: design points at this level of j, mean over instances, by level of i
            for li in (-1, 0, 1):
                rows = (X[:, i] == li) & (X[:, j] == lv)
                if rows.any():
                    ax.scatter([li], [scale(M[rows].mean())], color=col, s=14, alpha=0.6, zorder=3)
        ax.set_xticks([-1, 0, 1], [f"{v:g}" for v in cfg.FACTORS[names[i]]])
        ax.set_xlabel(SHORT[names[i]])
        ax.set_title(f"{SHORT[names[i]]} × {SHORT[names[j]]}   (p = {p:.2g})", fontsize=8.5)
        ax.legend(fontsize=7, frameon=False)

    for resp, M, scale, ylab, fname, c in (
            ("RHD", Y, lambda v: v, "mean RHD (%)", "interactions_rhd.png", (BLUE, RED)),
            ("log time", T, lambda v: np.exp(np.asarray(v) - T[ci].mean()), "time ratio to tuned",
             "interactions_time.png", (GREEN, GOLD))):
        top = [r for r in inter if r["response"] == resp and r["kind"] == "interaction"][:6]
        fig, axs = plt.subplots(2, 3, figsize=(10, 6))
        for ax, r in zip(axs.flat, top):
            a, b = r["term"].split(" × ")
            ipanel(ax, M, names.index(a), names.index(b), resp, r["p"], c[0], c[1], scale)
            ax.set_ylabel(ylab)
        fig.suptitle(f"{resp}: the six strongest two-factor interactions (lines: main effects + that interaction, other "
                     "factors at the tuned level; dots: observed design-point means)", fontsize=9.5)
        fig.tight_layout()
        fig.savefig(os.path.join(figd, fname), dpi=200)
        plt.close(fig)

    # 3. response surfaces over factor pairs, other factors at the balanced optimum; D contours overlaid
    pairs = [("p_repack", "rp_hi"), ("onlooker_ratio", "eps_r"), ("p_repack", "employed_best_of"),
             ("onlooker_ratio", "rp_hi"), ("p_repack", "mem_rho"), ("employed_best_of", "eps_r")]
    cmap_q = LinearSegmentedColormap.from_list("q", ["#1B6FB8", "#9CC3E8", "#F5F1E8", "#E9A27A", "#B23A48"])
    cmap_t = LinearSegmentedColormap.from_list("t", ["#1B8A5A", "#A8D8B9", "#F5F1E8", "#E8C27A", "#B5651D"])
    g = np.linspace(-1, 1, 61)
    G1, G2 = np.meshgrid(g, g)
    for kind, fname in (("RHD", "surfaces_rhd.png"), ("time", "surfaces_time.png"), ("D", "surfaces_desirability.png")):
        fig, axs = plt.subplots(2, 3, figsize=(11, 7))
        for ax, (a, b) in zip(axs.flat, pairs):
            ia, ib = names.index(a), names.index(b)
            P = np.tile(xo, (G1.size, 1))
            P[:, ia], P[:, ib] = G1.ravel(), G2.ravel()
            if kind == "RHD":
                Z, cm, lab = Dz.rhd(P), cmap_q, "predicted RHD (%)"
            elif kind == "time":
                Z, cm, lab = Dz.ratio(P), cmap_t, "time ratio to tuned"
            else:
                Z, cm, lab = Dz.D(P, (1.0, 1.0)), "viridis", "overall desirability G"
            Z = Z.reshape(G1.shape)
            cs = ax.contourf(G1, G2, Z, levels=14, cmap=cm)
            ax.contour(G1, G2, Z, levels=7, colors="k", linewidths=0.3, alpha=0.5)
            fig.colorbar(cs, ax=ax, shrink=0.85).set_label(lab, fontsize=7.5)
            ax.scatter([0], [0], marker="s", color="white", edgecolor="k", s=30, zorder=4, label="tuned")
            ax.scatter([xo[ia]], [xo[ib]], marker="*", color="#FFD23F", edgecolor="k", s=110, zorder=5,
                       label="balanced optimum")
            ax.set_xticks([-1, 0, 1], [f"{v:g}" for v in cfg.FACTORS[a]])
            ax.set_yticks([-1, 0, 1], [f"{v:g}" for v in cfg.FACTORS[b]])
            ax.set_xlabel(SHORT[a])
            ax.set_ylabel(SHORT[b])
        axs.flat[0].legend(fontsize=7, loc="lower left", framealpha=0.8)
        ttl = {"RHD": "Response surface of RHD (shrunk quality model)", "time": "Response surface of run time",
               "D": "Overall desirability G (quality and time weighted equally)"}[kind]
        fig.suptitle(ttl + "; the other factors at the balanced optimum", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(figd, fname), dpi=200)
        plt.close(fig)

    # 4. predicted quality-time trade-off over the 3-level grid, with the optima and the observed design points
    grid = Dz.grid
    q, r = Dz.rhd(grid), Dz.ratio(grid)
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.scatter(r, q, s=2, color="#C9CED6", alpha=0.35, rasterized=True, label="predicted, 3-level grid (59,049 settings)")
    o = np.argsort(r)
    front, best = [], 1e9
    for idx in o:
        if q[idx] < best - 1e-9:
            best = q[idx]
            front.append(idx)
    ax.plot(r[front], q[front], color="k", lw=1.0, label="predicted trade-off front")
    obs_r = np.exp((T - T[ci][None, :]).mean(1))
    obs_q = Y.mean(1)
    ax.scatter(obs_r, obs_q, s=22, color=BLUE, edgecolor="white", zorder=4, label="observed design points")
    mk = {"balanced": ("*", "#FFD23F", 220), "quality-first": ("P", RED, 90), "speed-first": ("X", GREEN, 90),
          "tuned (centre)": ("s", "white", 60), "best design point D11": ("D", BLUE, 50)}
    for nm, (x, _) in pts.items():
        m, c, s = mk[nm]
        ax.scatter(Dz.ratio(x[None, :]), Dz.rhd(x[None, :]), marker=m, color=c, edgecolor="k", s=s, zorder=5,
                   label=f"{nm} (predicted)")
    ax.set_xlabel("time ratio to the tuned setting")
    ax.set_ylabel("mean RHD over the tuning instances (%)")
    ax.set_title("Predicted quality-time trade-off of the extended region", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(figd, "tradeoff.png"), dpi=200)
    plt.close(fig)

    # 5. desirability profile: d_q, d_t and D along each factor through the balanced optimum
    fig, axs = plt.subplots(3, k, figsize=(13, 5.4), sharey="row")
    xs = np.linspace(-1, 1, 41)
    for i, f in enumerate(names):
        P = np.tile(xo, (len(xs), 1))
        P[:, i] = xs
        dq, dt = Dz.d(P)
        for r_, (vals, col, lab) in enumerate(((dq, BLUE, "G quality"), (dt, GREEN, "G time"),
                                               (Dz.D(P, (1.0, 1.0)), "k", "G"))):
            ax = axs[r_, i]
            ax.plot(xs, vals, color=col, lw=1.5)
            ax.axvline(xo[i], color="#FFB000", lw=1.0)
            ax.axvline(0, color=GREY, lw=0.5, ls=":")
            ax.set_ylim(0, 1.02)
            ax.set_xticks([-1, 0, 1], [f"{v:g}" for v in cfg.FACTORS[f]])
            if i == 0:
                ax.set_ylabel(lab)
            if r_ == 0:
                ax.set_title(SHORT[f], fontsize=9)
    fig.suptitle("Desirability profiles through the balanced optimum (orange line); dotted: the tuned level",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(figd, "desirability_profiles.png"), dpi=200)
    plt.close(fig)


# ============================================================================================== report
def write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


def report(out, names, insts, X, Y, q_terms, t_terms, keep, r2q, p2q, r2t, p2t, inter, drows, chosen, changes):
    L = ["# DOE extension: interactions, response surfaces and desirability", "",
         f"{len(insts)} tuning instances × {len(X)} design points (definitive screening design, centre = the tuned "
         "setting).  Models are fitted per instance; estimates are means over the instances with t-tests over them.  "
         "Run time is modelled as log seconds.  Figures in `figures/`.", "",
         "## Fit", "",
         "| Response | Terms | R² (design-point means) | predictive R² (leave one point out) |", "|---|---|---|---|",
         f"| RHD | {len(q_terms)} | {r2q:.2f} | {p2q:.2f} |", f"| log time | {len(t_terms)} | {r2t:.2f} | {p2t:.2f} |", "",
         "A negative predictive R² means the RHD model predicts a held-out design point worse than its mean: within the "
         "extended region RHD hardly moves beyond the seed noise.  Only the terms with p < "
         f"{KEEP_RHD} are kept for the optimisation (the others are set to zero).", "",
         "## Terms", "", "| Response | Term | estimate [95 % CI] | p | used |", "|---|---|---|---|---|"]
    for resp, terms in (("RHD", q_terms), ("log time", t_terms)):
        for i, (t, (m, lo, hi, p)) in enumerate(terms):
            used = ("yes" if keep[i + 1] else "no") if resp == "RHD" else "yes"
            L.append(f"| {resp} | {label(t, names)} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | {p:.3g} | {used} |")
    L += ["", "Coefficients are per coded unit (low = −1, tuned = 0, high = +1); a main effect from low to high is twice "
               "the coefficient.  On log time, 0.1 ≈ 10 % slower per unit.", "",
          "## Strongest second-order terms, tested one at a time", "",
          "| Response | Term | estimate [95 % CI] | p |", "|---|---|---|---|"]
    for resp in ("RHD", "log time"):
        for r in [x for x in inter if x["response"] == resp][:6]:
            L.append(f"| {resp} | {r['term']} | {r['estimate']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | {r['p']:.3g} |")
    L += ["", "## Desirability optima", "",
          "| Setting | G | G quality | G time | predicted RHD | RHD change vs tuned [95 % CI] | time ratio [95 % CI] | "
          + " | ".join(names) + " |", "|---" * (7 + len(names)) + "|"]
    for r in drows:
        L.append(f"| {r['setting']} | {r['D']:.3f} | {r['d_quality']:.2f} | {r['d_time']:.2f} | {r['pred_rhd']:.2f} | "
                 f"{r['rhd_change']:+.2f} [{r['rhd_lo']:+.2f}, {r['rhd_hi']:+.2f}] | {r['time_ratio']:.2f} "
                 f"[{r['time_lo']:.2f}, {r['time_hi']:.2f}] | " + " | ".join(f"{r[f]:g}" for f in names) + " |")
    L += ["", f"## Chosen for the official run: the {CHOSEN} optimum", "",
          "Changes from the tuned setting: " + (", ".join(f"{f} {cfg.FACTORS[f][1]:g} → {v:g}" for f, v in changes.items())
                                                or "none") + ".", "",
          "The chosen setting is a prediction from a screening design: run it on the official instances with a new TAG "
          "and compare it, paired by instance and seed, with the batch at the frozen settings."]
    with open(os.path.join(out, "surface.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("wrote", os.path.join(out, "surface.md"))


if __name__ == "__main__":
    main()
