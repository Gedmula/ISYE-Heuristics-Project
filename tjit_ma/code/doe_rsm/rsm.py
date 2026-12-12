"""Phase 2 analysis: second-order response surface with instance-size terms (called by analyze.py).

Model (response y = log(1 + RHD), instances as fixed blocks, two-step WLS with weights 1 / residual variance by size,
z = coded factors of the phase-2 box, l = log2(n / 50)):

    y = instance + sum_f (b_f + g_f l) z_f + sum_f B_ff z_f^2 + sum_{f<g} B_fg z_f z_g        (base model)
        [+ sum (second-order term) x l]      added if the block F-test is significant (curvature changes with size)
        [+ sum_f d_f z_f l^2]                added if the block F-test is significant (effects bend with log size)

For a size n the model is quadratic in z:  y(z; l) = c(l) + g(l)'z + z'B(l)z.  The best setting z*(l) minimises it in
the box [-1, 1]^8 (multistart L-BFGS-B, B may be indefinite).  The instance multiplier is the straight line fitted
to z*(l) over n = 20..200: coded slope s_f -> exponent b_f = s_f log2(hi/lo) / 2 for log-coded factors
(x(n) = x_ref (n/50)^b) and b_f = s_f (hi - lo) / 2 per doubling of n for linear ones (x(n) = x_ref + b log2(n/50)).
Without size terms in B, the slope at n = 50 of the unconstrained stationary point is -1/2 B^-1 gamma.
Confidence intervals of the optima and of b: parametric bootstrap of the surface coefficients (P2_BOOT draws).

Writes to results/doe_rsm/phase2/analysis/:
    report.txt              everything below in words
    anova.csv               block F-tests of the final model (linear, linear x size, quadratic, interactions, ...)
    factor_tests.csv        per factor: all its terms = 0 (Holm), and all its size terms = 0 (Holm)
    coefficients.csv        every surface coefficient with SE, p and Holm-adjusted p
    lack_of_fit.csv         pure error from replicated (row, instance) cells vs lack of fit, overall and by size
    canonical.csv           eigenvalues of B(l) per size: minimum, saddle or ridge
    optimum_by_size.csv     z*(l) and natural values on a fine grid of n, with bootstrap 90 % bands
    exponents.csv           x_ref, b, bootstrap CI and p of b, per factor; boundary flags
    predictions.csv         predicted RHD by size for: phase-2 centre, fixed optimum, size-scaled law, per-size optimum
    recommendation.json     the fixed and the size-scaled parameter sets for phase 3 (algorithm.run(**params))
    model.json              the fitted surface (terms, coefficients, baselines): used by the figures
    figures: see rsm_plots.py
"""
import itertools
import json
import math
import os
import warnings

import numpy as np

from doe_rsm import config as cfg
from doe_rsm.design import decode, space

PHASE = "phase2"
F, SP, K, SIZES, N_GRID, N_BOOT_GRID = [], {}, 0, [], [], []


def setup(phase):
    """Factor list, box, sizes and n grids of a response-surface phase (phase2, phase2b)."""
    global PHASE, F, SP, K, SIZES, N_GRID, N_BOOT_GRID
    PHASE = phase
    SP = space(phase)
    F = list(SP)
    K = len(F)
    SIZES = list(cfg.RSM_PHASES[phase]["sizes"])
    lo, hi = min(SIZES), max(SIZES)
    N_GRID = sorted({int(round(v)) for v in np.geomspace(lo, hi, 25)} | set(SIZES))
    N_BOOT_GRID = sorted({int(round(v)) for v in np.geomspace(lo, hi, 7)} | set(SIZES))


setup("phase2")


# ---- terms: (label, {factor index: power}, power of l) ------------------------------------------------------------
def _terms(blocks):
    T = []
    T += [(f"{F[i]}", {i: 1}, 0, "linear") for i in range(K)]
    T += [(f"{F[i]} x l", {i: 1}, 1, "linear x size") for i in range(K)]
    T += [(f"{F[i]}^2", {i: 2}, 0, "quadratic") for i in range(K)]
    T += [(f"{F[i]} x {F[j]}", {i: 1, j: 1}, 0, "interaction") for i, j in itertools.combinations(range(K), 2)]
    if "so_l" in blocks:
        T += [(f"{F[i]}^2 x l", {i: 2}, 1, "second order x size") for i in range(K)]
        T += [(f"{F[i]} x {F[j]} x l", {i: 1, j: 1}, 1, "second order x size")
              for i, j in itertools.combinations(range(K), 2)]
    if "lin_l2" in blocks:
        T += [(f"{F[i]} x l^2", {i: 1}, 2, "linear x size^2") for i in range(K)]
    return T


def _columns(df, T):
    Z = df[[f"z_{f}" for f in F]].to_numpy()
    lv = df["l"].to_numpy()
    for t, (_, pw, lp, _) in enumerate(T):
        v = np.ones(len(df))
        for i, p in pw.items():
            v = v * Z[:, i] ** p
        df[f"T{t}"] = v * lv ** lp


def _fit(df, T, resp):
    import statsmodels.formula.api as smf
    _columns(df, T)
    f = f"{resp} ~ C(instance) + " + " + ".join(f"T{t}" for t in range(len(T)))
    ols = smf.ols(f, df).fit()
    var = ols.resid.groupby(df["n"]).var()
    w = 1.0 / df["n"].map(var)
    return smf.wls(f, df, weights=w).fit(), var


def _block_test(fit, idx):
    if not idx:
        return float("nan"), float("nan"), 0
    r = fit.f_test(", ".join(f"T{t} = 0" for t in idx))
    return float(np.squeeze(r.fvalue)), float(np.squeeze(r.pvalue)), len(idx)


def _holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


# ---- the quadratic at a size --------------------------------------------------------------------------------------
def gB(T, beta, l):
    g, B = np.zeros(K), np.zeros((K, K))
    for (_, pw, lp, _), b in zip(T, beta):
        c = b * l ** lp
        items = list(pw.items())
        if len(items) == 1 and items[0][1] == 1:
            g[items[0][0]] += c
        elif len(items) == 1:
            B[items[0][0], items[0][0]] += c
        else:
            (i, _), (j, _) = items
            B[i, j] += c / 2
            B[j, i] += c / 2
    return g, B


def minimise(g, B, starts=()):
    from scipy.optimize import minimize
    rng = np.random.default_rng(1)
    pts = [np.zeros(K)] + [np.asarray(s, float) for s in starts] + list(rng.uniform(-1, 1, (6, K)))
    best = None
    for z0 in pts:
        r = minimize(lambda z: g @ z + z @ B @ z, z0, jac=lambda z: g + 2 * B @ z, method="L-BFGS-B",
                     bounds=[(-1, 1)] * K)
        if best is None or r.fun < best.fun:
            best = r
    return best.x, float(best.fun)


def natural(i, z):
    """Coded -> natural value of factor i, continuous (no rounding)."""
    lo, hi, scale, _ = SP[F[i]]
    u = (np.clip(z, -1, 1) + 1) / 2
    return math.exp(math.log(lo) + u * math.log(hi / lo)) if scale == "log" else lo + u * (hi - lo)


def to_exponent(i, slope):
    lo, hi, scale, _ = SP[F[i]]
    return slope * math.log2(hi / lo) / 2 if scale == "log" else slope * (hi - lo) / 2


def trajectory(T, beta, ns, starts=None):
    out, prev = [], starts
    for n in ns:
        l = math.log2(n / 50)
        g, B = gB(T, beta, l)
        z, v = minimise(g, B, [prev] if prev is not None else ())
        out.append((n, z, v))
        prev = z
    return out


def law(traj):
    """Straight line z*(l) = z_ref + s l per factor, fitted over the trajectory (equal weight per grid point in l)."""
    l = np.array([math.log2(n / 50) for n, _, _ in traj])
    Z = np.array([z for _, z, _ in traj])
    s, z0, r2 = np.zeros(K), np.zeros(K), np.zeros(K)
    for i in range(K):
        s[i], z0[i] = np.polyfit(l, Z[:, i], 1)
        res = Z[:, i] - (z0[i] + s[i] * l)
        tot = ((Z[:, i] - Z[:, i].mean()) ** 2).sum()
        r2[i] = 1 - (res ** 2).sum() / tot if tot > 1e-12 else 1.0
    return z0, s, r2


# ---- lack of fit -------------------------------------------------------------------------------------------------
def lack_of_fit(df, fit):
    from scipy.stats import f as fdist
    d = df.assign(res=fit.resid, w=fit.model.weights)
    cell = d.groupby(["arm", "instance"])["y"]
    d["pe"] = d["y"] - cell.transform("mean")
    d["cnt"] = cell.transform("count")
    out = []
    p_frac = (len(fit.params)) / len(d)
    for n in [None] + sorted(d["n"].unique()):
        s = d if n is None else d[d["n"] == n]
        ss_res, ss_pe = float((s["w"] * s["res"] ** 2).sum()), float((s["w"] * s["pe"] ** 2).sum())
        df_pe = int((s.groupby(["arm", "instance"]).size() - 1).sum())
        df_res = fit.df_resid if n is None else len(s) * (1 - p_frac)      # by size: parameters shared pro rata
        df_lof = df_res - df_pe
        if df_pe <= 0 or df_lof <= 0:
            continue
        Fv = ((ss_res - ss_pe) / df_lof) / (ss_pe / df_pe)
        out.append(dict(n="all" if n is None else int(n), resid_sd=float(np.sqrt((s["res"] ** 2).mean())),
                        pure_error_sd=float(np.sqrt((s["pe"] ** 2).sum() / df_pe)), df_lof=round(df_lof, 1),
                        df_pe=df_pe, F=Fv, p=float(1 - fdist.cdf(Fv, df_lof, df_pe))))
    return out


# ---- main ---------------------------------------------------------------------------------------------------------
def _frame(rows):
    import pandas as pd
    df = pd.DataFrame([r for r in rows if "z_N" in r and r["arm"] != "tuned"])
    df["l"] = np.log2(df["n"] / 50.0)
    df["y"] = df["logRHD"]
    df["t"] = np.log(df["seconds"])
    return df.reset_index(drop=True)


def run(rows, out, phase="phase2"):
    from doe_rsm.analyze import write
    setup(phase)
    df = _frame(rows)
    alpha = cfg.P2_ALPHA
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # block selection: start from the full second-order model with linear x size terms
        blocks, tests = [], []
        for blk, label in (("so_l", "second order x size"), ("lin_l2", "linear x size^2")):
            T = _terms(blocks + [blk])
            fit, _ = _fit(df.copy(), T, "y")
            Fv, p, k = _block_test(fit, [t for t, x in enumerate(T) if x[3] == label])
            tests.append(dict(block=label, F=Fv, df=k, p=p, added=bool(p < alpha)))
            if p < alpha:
                blocks.append(blk)
        T = _terms(blocks)
        fit, var = _fit(df, T, "y")
        fit_t, _ = _fit(df.copy(), T, "t")
    beta = np.array([fit.params[f"T{t}"] for t in range(len(T))])
    cov = fit.cov_params().loc[[f"T{t}" for t in range(len(T))], [f"T{t}" for t in range(len(T))]].to_numpy()
    beta_t = np.array([fit_t.params[f"T{t}"] for t in range(len(T))])

    # baselines: instance part of the fit, averaged per size (predicted y of an average instance at the centre)
    X = df[[f"T{t}" for t in range(len(T))]].to_numpy()
    inst_part = fit.fittedvalues.to_numpy() - X @ beta
    base = {int(n): float(inst_part[df["n"].to_numpy() == n].mean()) for n in sorted(df["n"].unique())}
    inst_part_t = fit_t.fittedvalues.to_numpy() - X @ beta_t
    base_t = {int(n): float(inst_part_t[df["n"].to_numpy() == n].mean()) for n in sorted(df["n"].unique())}

    # ANOVA blocks and per-factor tests on the final model
    anova = []
    for label in ["linear", "linear x size", "quadratic", "interaction", "second order x size", "linear x size^2"]:
        idx = [t for t, x in enumerate(T) if x[3] == label]
        if idx:
            Fv, p, k = _block_test(fit, idx)
            anova.append(dict(block=label, terms=k, F=Fv, p=p))
    ft = []
    for i, f in enumerate(F):
        idx = [t for t, x in enumerate(T) if i in x[1]]
        idx_l = [t for t in idx if T[t][2] > 0]
        Fv, p, k = _block_test(fit, idx)
        Fl, pl, kl = _block_test(fit, idx_l)
        ft.append(dict(factor=f, terms=k, F=Fv, p=p, size_terms=kl, F_size=Fl, p_size=pl))
    for r, a, b in zip(ft, _holm([r["p"] for r in ft]), _holm([r["p_size"] for r in ft])):
        r["p_holm"], r["p_size_holm"] = a, b
        r["significant"], r["size_dependent"] = bool(a < alpha), bool(b < alpha)
    coefs = [dict(term=lab, block=blk, coef=float(beta[t]), se=float(fit.bse[f"T{t}"]), t=float(fit.tvalues[f"T{t}"]),
                  p=float(fit.pvalues[f"T{t}"])) for t, (lab, _, _, blk) in enumerate(T)]
    for c, a in zip(coefs, _holm([c["p"] for c in coefs])):
        c["p_holm"] = a
    lof = lack_of_fit(df, fit)

    # canonical analysis per size
    canon = []
    for n in SIZES:
        g, B = gB(T, beta, math.log2(n / 50))
        ev, vec = np.linalg.eigh(B)
        nature = "minimum" if ev.min() > 0 else ("maximum" if ev.max() < 0 else "saddle")
        if nature != "saddle" and np.abs(ev).min() < 0.02:
            nature += " (flat ridge)"
        stat = None
        if abs(np.linalg.det(B)) > 1e-12:
            stat = -0.5 * np.linalg.solve(B, g)
        row = dict(n=n, nature=nature, **{f"eig{k + 1}": float(e) for k, e in enumerate(ev)})
        if stat is not None:
            row["stationary_inside_box"] = bool(np.all(np.abs(stat) <= 1))
            row.update({f"stat_{f}": float(stat[i]) for i, f in enumerate(F)})
        row["main_axis_of_flattest_eig"] = F[int(np.argmax(np.abs(vec[:, int(np.argmin(np.abs(ev)))])))]
        canon.append(row)
    g0, B0 = gB(T, beta, 0.0)
    gam = gB(T, beta, 1.0)[0] - g0                            # change of g per unit l (linear x size coefficients)
    analytic_b = None
    if np.all(np.linalg.eigvalsh(B0) > 0) and "so_l" not in blocks and "lin_l2" not in blocks:
        analytic_b = -0.5 * np.linalg.solve(B0, gam)

    # optimum trajectory, size law, bootstrap
    traj = trajectory(T, beta, N_GRID)
    z0, s, r2 = law(traj)
    rng = np.random.default_rng(20261211)
    draws = rng.multivariate_normal(beta, cov, size=cfg.P2_BOOT)
    zb_traj = np.zeros((cfg.P2_BOOT, len(N_BOOT_GRID), K))
    sb, z0b = np.zeros((cfg.P2_BOOT, K)), np.zeros((cfg.P2_BOOT, K))
    start = {n: z for n, z, _ in trajectory(T, beta, N_BOOT_GRID)}
    from scipy.optimize import minimize
    for d, bd in enumerate(draws):
        tr = []
        for j, n in enumerate(N_BOOT_GRID):
            g, B = gB(T, bd, math.log2(n / 50))
            cands = [start[n], np.zeros(K)]
            best = None
            for c0 in cands:
                r = minimize(lambda z: g @ z + z @ B @ z, c0, jac=lambda z: g + 2 * B @ z, method="L-BFGS-B",
                             bounds=[(-1, 1)] * K)
                if best is None or r.fun < best.fun:
                    best = r
            zb_traj[d, j] = best.x
            tr.append((n, best.x, best.fun))
        z0b[d], sb[d], _ = law(tr)

    def band(arr, q):
        return np.quantile(arr, q, axis=0)

    opt_rows = []
    for n, z, v in traj:
        r = dict(n=n, pred_logRHD=v + _interp(base, n), pred_RHD=math.expm1(max(0.0, v + _interp(base, n))))
        for i, f in enumerate(F):
            r[f"z_{f}"] = float(z[i])
            r[f] = natural(i, z[i])
            r[f"{f}_at_bound"] = bool(abs(z[i]) > 0.98)
        opt_rows.append(r)
    for j, n in enumerate(N_BOOT_GRID):                    # bootstrap bands at the bootstrap grid sizes
        for r in opt_rows:
            if r["n"] == n:
                for i, f in enumerate(F):
                    r[f"{f}_lo90"] = natural(i, band(zb_traj[:, j, i], 0.05))
                    r[f"{f}_hi90"] = natural(i, band(zb_traj[:, j, i], 0.95))
    exps = []
    for i, f in enumerate(F):
        lo, hi, scale, _ = SP[f]
        bb = np.round([to_exponent(i, v) for v in sb[:, i]], 6)       # optimum on a box edge: slope 0
        p_b = min(1.0, 2 * min((bb <= 0).mean(), (bb >= 0).mean()))
        exps.append(dict(factor=f, scale=scale, kind="exponent: x(n) = x_ref (n/50)^b" if scale == "log"
                         else "additive: x(n) = x_ref + b log2(n/50)",
                         x_ref=natural(i, z0[i]), z_ref=float(z0[i]), b=to_exponent(i, s[i]),
                         b_lo95=float(np.quantile(bb, 0.025)), b_hi95=float(np.quantile(bb, 0.975)), p_b=p_b,
                         significant=bool(p_b < alpha and abs(s[i]) > 1e-6), law_r2=float(r2[i]),
                         analytic_b=(to_exponent(i, analytic_b[i]) if analytic_b is not None else ""),
                         at_bound_sizes=" ".join(str(r["n"]) for r in opt_rows if r[f"{f}_at_bound"]),
                         x_at_min=natural(i, z0[i] + s[i] * math.log2(min(SIZES) / 50)),
                         x_at_200=natural(i, z0[i] + s[i] * math.log2(200 / 50))))

    # recommended settings: fixed (one setting for all sizes) and size-scaled
    gbar = np.mean([gB(T, beta, math.log2(n / 50))[0] for n in SIZES], axis=0)
    Bbar = np.mean([gB(T, beta, math.log2(n / 50))[1] for n in SIZES], axis=0)
    z_fixed, _ = minimise(gbar, Bbar, [z0])
    sig = [e["significant"] for e in exps]
    z_ref_s = np.where(sig, z0, z_fixed)                  # size-independent factors take the fixed optimum
    s_s = np.where(sig, s, 0.0)

    def params_of(z, scaling=None):
        p = decode({}, PHASE)                                 # fixed factors + defaults, then the coded optimum
        for i, f in enumerate(F):
            v = natural(i, z[i])
            p[f] = int(round(v)) if SP[f][3] else round(v, 4)
        if scaling:
            p.update(scaling=scaling, n_ref=50)
        return p
    scaling = {F[i]: round(to_exponent(i, s_s[i]), 4) for i in range(K) if sig[i]}
    if cfg.P2_LC_EXPONENT:
        scaling["Lc"] = round(scaling.get("Lc", 0.0) + cfg.P2_LC_EXPONENT, 4)
    rec = dict(fixed=params_of(z_fixed), scaled=params_of(z_ref_s, scaling or None),
               centre=decode({}, PHASE), blocks_in_model=blocks,
               note="scaled: values at n_ref = 50 plus scaling exponents (algorithm.scale_params); factors whose "
                    "exponent is not significant are size-independent at the fixed optimum")

    preds = []
    for n in SIZES:
        l = math.log2(n / 50)
        g, B = gB(T, beta, l)
        gt, Bt = gB(T, beta_t, l)
        z_opt = next(z for m, z, _ in traj if m == n) if n in N_GRID else minimise(g, B)[0]
        cfgs = dict(centre=np.zeros(K), fixed=z_fixed, scaled=np.clip(z_ref_s + s_s * l, -1, 1), per_size_opt=z_opt)
        for name, z in cfgs.items():
            v = g @ z + z @ B @ z + base[n]
            vt = gt @ z + z @ Bt @ z + base_t[n]
            preds.append(dict(n=n, setting=name, pred_logRHD=float(v), pred_RHD=math.expm1(max(0.0, v)),
                              pred_seconds=math.exp(vt)))

    preds += _earlier_recommendation(T, beta, beta_t, base, base_t)
    model = dict(phase=PHASE, factors=F, space={f: list(SP[f]) for f in F}, terms=[[lab, {str(k): v for k, v in pw.items()}, lp]
                                                                     for lab, pw, lp, _ in T],
                 beta=beta.tolist(), baseline=base, baseline_seconds=base_t, beta_t=beta_t.tolist(),
                 n_grid=N_GRID, trajectory=[[n, z.tolist()] for n, z, _ in traj],
                 law=dict(z_ref=z0.tolist(), slope=s.tolist()), z_fixed=z_fixed.tolist(),
                 z_scaled_ref=z_ref_s.tolist(), slope_scaled=s_s.tolist(),
                 cells=_cells(df), factor_tests=ft,
                 tvalues=[float(fit.tvalues[f"T{t}"]) for t in range(len(T))])
    for name, rows_ in (("anova", anova), ("factor_tests", ft), ("coefficients", coefs), ("lack_of_fit", lof),
                        ("canonical", canon), ("optimum_by_size", opt_rows), ("exponents", exps),
                        ("predictions", preds), ("block_tests", tests)):
        write(os.path.join(out, f"{name}.csv"), rows_)
    with open(os.path.join(out, "recommendation.json"), "w") as f:
        json.dump(rec, f, indent=1)
    with open(os.path.join(out, "model.json"), "w") as f:
        json.dump(model, f)

    _report(out, df, var, tests, anova, ft, coefs, lof, canon, exps, preds, rec, fit, blocks)
    from doe_rsm import rsm_plots
    rsm_plots.all_figures(model, out)
    return rec


def _earlier_recommendation(T, beta, beta_t, base, base_t):
    """Phase 2b: the phase-2 size-scaled recommendation, applied at each n (algorithm.scale_params) and coded in this
    box (clipped to it), predicted on this surface.  Factors this phase fixes are compared at this phase's value."""
    if PHASE != "phase2b":
        return []
    path = os.path.join(cfg.out_dir("phase2"), "analysis", "recommendation.json")
    if not os.path.exists(path):
        return []
    from tjitma.algorithm import scale_params
    from doe_rsm.design import encode_one
    with open(path) as f:
        rec = json.load(f)["scaled"]
    out = []
    for n in SIZES:
        P = scale_params(dict(rec), n)
        z = np.clip([encode_one(f, P[f], SP) for f in F], -1, 1)
        g, B = gB(T, beta, math.log2(n / 50))
        gt, Bt = gB(T, beta_t, math.log2(n / 50))
        v = g @ z + z @ B @ z + base[n]
        out.append(dict(n=n, setting="phase2_scaled", pred_logRHD=float(v), pred_RHD=math.expm1(max(0.0, v)),
                        pred_seconds=math.exp(gt @ z + z @ Bt @ z + base_t[n])))
    return out


def _interp(base, n):
    ns = sorted(base)
    return float(np.interp(math.log2(n / 50), [math.log2(m / 50) for m in ns], [base[m] for m in ns]))


def _cells(df):
    """Mean observed y per (design row, size), with the row's coded point: for the face-centred design plot."""
    out = []
    for (arm, n), s in df.groupby(["arm", "n"]):
        out.append(dict(arm=arm, n=int(n), y=float(s["y"].mean()), RHD=float(s["RHD"].mean()), runs=int(len(s)),
                        z=[round(float(s[f"z_{f}"].mean()), 3) for f in F]))
    return out


def _report(out, df, var, tests, anova, ft, coefs, lof, canon, exps, preds, rec, fit, blocks):
    L = [f"{PHASE}: face-centred central composite design, {len(F)} factors, {df['arm'].nunique()} rows x sizes "
         f"{sorted(int(v) for v in df['n'].unique())}; {len(df)} runs on {df['instance'].nunique()} instances",
         "Response log(1 + RHD); instances as blocks; WLS, residual SD by size: " +
         ", ".join(f"{int(n)}: {math.sqrt(v):.3f}" for n, v in var.items()),
         f"model R^2 (weighted) = {fit.rsquared:.3f}; size blocks added: {blocks or 'none'}", "",
         "size blocks (added if p < alpha):"]
    L += [f"    {t['block']:22s} F = {t['F']:.2f} on {t['df']} terms, p = {t['p']:.2e}"
          f"{'  added' if t['added'] else ''}" for t in tests]
    L += ["", "ANOVA of the final surface (joint Wald F-tests):"]
    L += [f"    {a['block']:22s} {a['terms']:3d} terms  F = {a['F']:8.2f}  p = {a['p']:.2e}" for a in anova]
    L += ["", f"per factor (Holm over {K} factors): all its terms = 0 | all its size terms = 0"]
    for r in sorted(ft, key=lambda r: r["p"]):
        L.append(f"    {r['factor']:16s} p = {r['p']:.2e} (Holm {r['p_holm']:.2e}){'  SIGNIFICANT' if r['significant'] else ''}"
                 f"   size: p = {r['p_size']:.2e} (Holm {r['p_size_holm']:.2e}){'  SIZE-DEPENDENT' if r['size_dependent'] else ''}")
    L += ["", "largest second-order terms (Holm-adjusted p < 0.05):"]
    for c in sorted([c for c in coefs if c["block"] != "linear" and c["p_holm"] < 0.05], key=lambda c: -abs(c["t"]))[:12]:
        L.append(f"    {c['term']:34s} {c['coef']:+.3f} (se {c['se']:.3f}, Holm p {c['p_holm']:.1e})")
    L += ["", "lack of fit (pure error from replicated row x instance cells):"]
    L += [f"    n = {str(r['n']):>3s}  resid SD {r['resid_sd']:.3f}  pure error SD {r['pure_error_sd']:.3f}  "
          f"F = {r['F']:.2f} ({r['df_lof']}, {r['df_pe']})  p = {r['p']:.3f}" for r in lof]
    L += ["", "canonical analysis of B(l) per size:"]
    L += [f"    n = {c['n']:3d}  {c['nature']:22s} eigenvalues {min(v for k, v in c.items() if k.startswith('eig')):+.3f}"
          f" .. {max(v for k, v in c.items() if k.startswith('eig')):+.3f}"
          f"{'' if 'stationary_inside_box' not in c else ('  stationary point inside box' if c['stationary_inside_box'] else '  stationary point outside box')}"
          for c in canon]
    L += ["", f"instance multiplier (optimum z*(n) over n = {min(SIZES)}..{max(SIZES)}, straight line in log2(n/50); 95 % bootstrap CI):"]
    for e in exps:
        L.append(f"    {e['factor']:16s} x_ref {e['x_ref']:8.3f}  b = {e['b']:+.3f} [{e['b_lo95']:+.3f}, {e['b_hi95']:+.3f}]"
                 f"  p = {e['p_b']:.3f}{'  *' if e['significant'] else '   '}  ({e['scale']}; {e['x_at_min']:.3g} at {min(SIZES)} jobs -> "
                 f"{e['x_at_200']:.3g} at 200)  line R^2 {e['law_r2']:.2f}"
                 f"{'  at box edge at n = ' + e['at_bound_sizes'] if e['at_bound_sizes'] else ''}")
    L += ["", "predicted RHD (%) on an average instance, and run time (s):"]
    for n in SIZES:
        L.append(f"    n = {n:3d}  " + "  ".join(f"{p['setting']}: {p['pred_RHD']:.2f}% / {p['pred_seconds']:.0f}s"
                                         for p in preds if p["n"] == n))
    L += ["", "recommendation for phase 3:", json.dumps(rec, indent=1)]
    with open(os.path.join(out, "report.txt"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:L.index("recommendation for phase 3:")]))
