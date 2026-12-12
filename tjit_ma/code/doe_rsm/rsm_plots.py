"""Figures of the phase-2 response surface (called by rsm.run with the fitted model of model.json).

    fig_design_cube.png         the face-centred design on the three strongest factors, one cube per size: corners,
                                face centres and centre, coloured by the mean observed RHD of the runs projecting there
    fig_surfaces_2d.png         predicted RHD over the four leading factor pairs (columns) at each size (rows), the
                                other factors held at that size's optimum; star = the size's optimum
    fig_contour_matrix_n<n>.png all 28 factor pairs at one size (lower triangle), others at that size's optimum
    fig_optimum_by_size.png     the optimal value of each factor against n, 90 % bootstrap band, fitted size law
    fig_factor_tests.png        per-factor significance: all terms, and size terms only (Holm)
    fig_observed_vs_predicted.png  model check: cell means (design row x size) against the surface
    response_surfaces.html      interactive: 3D surface and 2D contour for any factor pair at any n (20..200), the
                                other factors at the optimum or set by sliders; and the face-centred design cube for
                                any three factors.  Self-contained (plotly.js inlined), opens offline.
Predicted RHD = exp(y + baseline(n)) - 1: the surface back-transformed for an average tuning instance of n jobs.
"""
import itertools
import json
import math
import os

import numpy as np

BLUE, ORANGE, INK, INK2, GRID, MUTED = "#257de0", "#f47230", "#1a1a1a", "#6b6b6b", "#e7e7e7", "#c8c8c8"
RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
        "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]                     # blue 100 -> 700 (sequential)
SIZE_COLORS = ["#257de0", "#f47230", "#0aa38b", "#8f5bd6"]              # categorical order, one per size


# ---- model evaluation ---------------------------------------------------------------------------------------------
class Surface:
    def __init__(self, m):
        self.m = m
        self.F = m["factors"]
        self.K = len(self.F)
        self.terms = [({int(k): v for k, v in pw.items()}, lp) for _, pw, lp in m["terms"]]
        self.beta = np.array(m["beta"])
        self.base_n = sorted(int(k) for k in m["baseline"])
        self.base_v = [m["baseline"][str(k)] if str(k) in m["baseline"] else m["baseline"][k] for k in self.base_n]
        self.traj_n = [t[0] for t in m["trajectory"]]
        self.traj_z = np.array([t[1] for t in m["trajectory"]])

    def y(self, Z, n):
        """Predicted log(1 + RHD) relative to the centre; Z (..., K) coded."""
        l = math.log2(n / 50)
        out = np.zeros(Z.shape[:-1])
        for (pw, lp), b in zip(self.terms, self.beta):
            v = b * l ** lp
            for i, p in pw.items():
                v = v * Z[..., i] ** p
            out = out + v
        return out

    def baseline(self, n):
        return float(np.interp(math.log2(n / 50), [math.log2(k / 50) for k in self.base_n], self.base_v))

    def rhd(self, Z, n):
        return np.expm1(np.maximum(0.0, self.y(Z, n) + self.baseline(n)))

    def opt(self, n):
        l = math.log2(n / 50)
        ls = [math.log2(k / 50) for k in self.traj_n]
        return np.array([np.interp(l, ls, self.traj_z[:, i]) for i in range(self.K)])

    def natural(self, i, z):
        lo, hi, scale, _ = self.m["space"][self.F[i]]
        u = (np.clip(z, -1, 1) + 1) / 2
        return np.exp(math.log(lo) + u * math.log(hi / lo)) if scale == "log" else lo + u * (hi - lo)

    def is_log(self, i):
        return self.m["space"][self.F[i]][2] == "log"


def _style(ax, grid=False):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=7)
    if grid:
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def _cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("blue_seq", RAMP)


def _sizes(S):
    return S.base_n


def _ranked_factors(m):
    return [r["factor"] for r in sorted(m["factor_tests"], key=lambda r: -r["F"])]


def _ranked_pairs(m, S):
    """Factor pairs by |t| of their interaction (terms without size), then pairs of the leading factors."""
    t = m.get("tvalues", [])
    pairs = []
    for (lab, pw, lp), tv in zip(m["terms"], t):
        if lp == 0 and len(pw) == 2:
            i, j = sorted(int(k) for k in pw)
            pairs.append((abs(tv), (i, j)))
    pairs.sort(reverse=True)
    order = [p for _, p in pairs]
    lead = [S.F.index(f) for f in _ranked_factors(m)]
    for i, j in itertools.combinations(lead, 2):
        p = tuple(sorted((i, j)))
        if p not in order:
            order.append(p)
    return order


# ---- static figures -----------------------------------------------------------------------------------------------
def fig_design_cube(m, S, out):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    top = [S.F.index(f) for f in _ranked_factors(m)[:3]]
    sizes = _sizes(S)
    fig = plt.figure(figsize=(13.5, 3.8), dpi=150)
    for k, n in enumerate(sizes):
        ax = fig.add_subplot(1, len(sizes), k + 1, projection="3d", computed_zorder=False)
        pts = {}
        for c in m["cells"]:
            if c["n"] != n:
                continue
            key = tuple(int(round(c["z"][i])) for i in top)
            a = pts.setdefault(key, [0.0, 0])
            a[0] += c["RHD"] * c["runs"]
            a[1] += c["runs"]
        keys = list(pts)
        vals = np.array([pts[q][0] / pts[q][1] for q in keys])
        norm = Normalize(vals.min(), vals.max())
        for a, b in itertools.combinations(itertools.product((-1, 1), repeat=3), 2):   # cube edges
            if sum(x != y for x, y in zip(a, b)) == 1:
                ax.plot(*zip(a, b), color=MUTED, linewidth=0.8)
        P = np.array(keys, float)
        kind = np.array([sum(v != 0 for v in q) for q in keys])          # 3 corner, 1 face centre, 0 centre
        sz = np.where(kind == 3, 70, np.where(kind == 1, 55, 80))
        sc = ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=vals, cmap=_cmap(), norm=norm, s=sz, edgecolors=INK2,
                        linewidths=0.5, depthshade=False)
        zo = S.opt(n)[top]
        ax.scatter([zo[0]], [zo[1]], [zo[2]], marker="*", s=180, color=ORANGE, edgecolors=INK, linewidths=0.6,
                   depthshade=False)
        for d, setter in enumerate((ax.set_xticks, ax.set_yticks, ax.set_zticks)):
            i = top[d]
            setter([-1, 0, 1])
        ax.set_xticklabels([f"{S.natural(top[0], z):.3g}" for z in (-1, 0, 1)], fontsize=6, color=INK2)
        ax.set_yticklabels([f"{S.natural(top[1], z):.3g}" for z in (-1, 0, 1)], fontsize=6, color=INK2)
        ax.set_zticklabels([f"{S.natural(top[2], z):.3g}" for z in (-1, 0, 1)], fontsize=6, color=INK2)
        ax.set_xlabel(S.F[top[0]], fontsize=7, color=INK2, labelpad=-4)
        ax.set_ylabel(S.F[top[1]], fontsize=7, color=INK2, labelpad=-4)
        ax.set_zlabel(S.F[top[2]], fontsize=7, color=INK2, labelpad=-2)
        ax.tick_params(pad=-2)
        ax.set_title(f"n = {n} jobs", fontsize=8, color=INK, loc="left")
        ax.view_init(elev=20, azim=-55)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor("white")
            axis.pane.set_edgecolor(GRID)
        cb = fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.16)
        cb.ax.tick_params(labelsize=6, colors=INK2)
        cb.outline.set_visible(False)
        cb.set_label("mean RHD (%)", fontsize=6, color=INK2)
    fig.suptitle(f"Face-centred design on the three strongest factors: corners, face centres and centre, coloured by "
                 f"mean observed RHD of the runs projecting there (own scale per size); star = predicted optimum",
                 fontsize=8.5, color=INK, x=0.01, ha="left")
    fig.subplots_adjust(left=0.01, right=0.96, top=0.93, bottom=0.02, wspace=0.18)
    fig.savefig(os.path.join(out, "fig_design_cube.png"))
    plt.close(fig)


def _contour(ax, S, i, j, n, levels=12, show_cb=False, fig=None, small=False):
    zg = np.linspace(-1, 1, 61)
    A, B = np.meshgrid(zg, zg)
    Z = np.tile(S.opt(n), (61, 61, 1))
    Z[..., i], Z[..., j] = A, B
    R = S.rhd(Z, n)
    X, Y = S.natural(i, A), S.natural(j, B)
    cs = ax.contourf(X, Y, R, levels=levels, cmap=_cmap())
    cl = ax.contour(X, Y, R, levels=cs.levels[::2], colors="white", linewidths=0.5)
    if not small:
        ax.clabel(cl, fontsize=5.5, fmt="%.2g", colors=INK)
    zo = S.opt(n)
    ax.scatter([S.natural(i, zo[i])], [S.natural(j, zo[j])], marker="*", s=70 if not small else 30, color=ORANGE,
               edgecolors=INK, linewidths=0.5, zorder=5)
    if S.is_log(i):
        ax.set_xscale("log")
    if S.is_log(j):
        ax.set_yscale("log")
    for axis, k in ((ax.xaxis, i), (ax.yaxis, j)):
        lo, hi = S.natural(k, -1), S.natural(k, 1)
        ticks = [lo, S.natural(k, 0), hi]
        axis.set_major_locator(__import__("matplotlib").ticker.FixedLocator(ticks))
        axis.set_minor_locator(__import__("matplotlib").ticker.NullLocator())
        axis.set_major_formatter(__import__("matplotlib").ticker.FixedFormatter([f"{t:.3g}" for t in ticks]))
    ax.tick_params(labelsize=5.5 if small else 6.5, colors=INK2, length=2)
    for s in ax.spines.values():
        s.set_visible(False)
    if show_cb and fig is not None:
        cb = fig.colorbar(cs, ax=ax, shrink=0.9, pad=0.02)
        cb.ax.tick_params(labelsize=5.5, colors=INK2)
        cb.outline.set_visible(False)
    return cs


def fig_surfaces_2d(m, S, out, npairs=4):
    import matplotlib.pyplot as plt
    pairs = _ranked_pairs(m, S)[:npairs]
    sizes = _sizes(S)
    fig, axes = plt.subplots(len(sizes), len(pairs), figsize=(2.9 * len(pairs) + 0.6, 2.35 * len(sizes)), dpi=150,
                             squeeze=False)
    for r, n in enumerate(sizes):
        for c, (i, j) in enumerate(pairs):
            ax = axes[r, c]
            _contour(ax, S, i, j, n, show_cb=True, fig=fig)
            if r == len(sizes) - 1:
                ax.set_xlabel(S.F[i], fontsize=7, color=INK2)
            ax.set_ylabel(S.F[j], fontsize=7, color=INK2)
            if c == 0:
                ax.text(-0.42, 0.5, f"n = {n}", transform=ax.transAxes, rotation=90, va="center", fontsize=8,
                        color=INK)
    fig.suptitle("Predicted RHD (%) over the leading factor pairs, other factors at each size's optimum "
                 "(star = optimum; own colour scale per panel)", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0.02, 0, 1, 0.97))
    fig.savefig(os.path.join(out, "fig_surfaces_2d.png"))
    plt.close(fig)


def fig_contour_matrix(m, S, out):
    import matplotlib.pyplot as plt
    K = S.K
    for n in _sizes(S):
        fig, axes = plt.subplots(K - 1, K - 1, figsize=(13, 12), dpi=130)
        for r in range(1, K):
            for c in range(K - 1):
                ax = axes[r - 1, c]
                if c >= r:
                    ax.axis("off")
                    continue
                _contour(ax, S, c, r, n, levels=10, small=True)
                if r == K - 1:
                    ax.set_xlabel(S.F[c], fontsize=7, color=INK2)
                else:
                    ax.set_xticklabels([])
                if c == 0:
                    ax.set_ylabel(S.F[r], fontsize=7, color=INK2)
                else:
                    ax.set_yticklabels([])
        fig.suptitle(f"n = {n} jobs: predicted RHD (%) for every factor pair, other factors at the optimum "
                     f"(darker = worse; star = optimum; own scale per panel)", fontsize=10, color=INK, x=0.01,
                     ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(os.path.join(out, f"fig_contour_matrix_n{n}.png"))
        plt.close(fig)


def fig_optimum_by_size(m, S, out, opt_rows, exps):
    import matplotlib.pyplot as plt
    ns = np.array([r["n"] for r in opt_rows])
    fig, axes = plt.subplots(2, 4, figsize=(11, 4.8), dpi=150)
    for ax in axes.flat[S.K:]:
        ax.axis("off")
    law = {e["factor"]: e for e in exps}
    sizes = _sizes(S)
    for ax, (i, f) in zip(axes.flat, enumerate(S.F)):
        lo, hi = S.natural(i, -1), S.natural(i, 1)
        ax.axhspan(lo, hi, color="#f4f4f4", zorder=0)
        y = np.array([r[f] for r in opt_rows])
        band = [(r["n"], r[f"{f}_lo90"], r[f"{f}_hi90"]) for r in opt_rows if f"{f}_lo90" in r and r[f"{f}_lo90"] != ""]
        if band:
            bn, bl, bh = zip(*band)
            ax.fill_between(bn, bl, bh, color=BLUE, alpha=0.15, linewidth=0)
        ax.plot(ns, y, color=BLUE, linewidth=2)
        e = law[f]
        xs = np.geomspace(min(S.traj_n), max(S.traj_n), 50)
        if e["scale"] == "log":
            ly = e["x_ref"] * (xs / 50) ** e["b"]
        else:
            ly = e["x_ref"] + e["b"] * np.log2(xs / 50)
        ax.plot(xs, ly, color=INK, linewidth=1, linestyle="--")
        ax.set_xscale("log")
        if S.is_log(i):
            ax.set_yscale("log")
        ax.set_xticks(sizes, [str(v) for v in sizes])
        ax.xaxis.set_minor_locator(__import__("matplotlib").ticker.NullLocator())
        ax.set_ylim(lo * (0.85 if S.is_log(i) else 1) - (0 if S.is_log(i) else 0.05 * (hi - lo)),
                    hi * (1.15 if S.is_log(i) else 1) + (0 if S.is_log(i) else 0.05 * (hi - lo)))
        if S.is_log(i):
            ax.yaxis.set_major_locator(__import__("matplotlib").ticker.FixedLocator([lo, S.natural(i, 0), hi]))
            ax.yaxis.set_minor_locator(__import__("matplotlib").ticker.NullLocator())
            ax.yaxis.set_major_formatter(__import__("matplotlib").ticker.FormatStrFormatter("%.3g"))
        star = " *" if e["significant"] else ""
        unit = "exponent" if e["scale"] == "log" else "per doubling"
        ax.set_title(f"{f}: b = {e['b']:+.2f}{star} ({unit})", fontsize=7.5, color=INK, loc="left")
        _style(ax, grid=True)
    for ax in axes.flat[S.K - 4:S.K]:
        ax.set_xlabel("jobs n", fontsize=7, color=INK2)
    fig.suptitle("Optimal value of each factor by instance size (solid, 90 % bootstrap band) and the fitted size law "
                 "(dashed); grey band = design range; * = exponent significant at 5 %", fontsize=8.5, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(out, "fig_optimum_by_size.png"))
    plt.close(fig)


def fig_factor_tests(m, out):
    import matplotlib.pyplot as plt
    ft = sorted(m["factor_tests"], key=lambda r: r["p_holm"])[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
    y = np.arange(len(ft))
    a = [-math.log10(max(r["p_holm"], 1e-300)) for r in ft]
    b = [-math.log10(max(r["p_size_holm"], 1e-300)) if r["p_size_holm"] == r["p_size_holm"] else 0 for r in ft]
    ax.barh(y + 0.18, a, height=0.34, color=BLUE, label="all terms of the factor")
    ax.barh(y - 0.18, b, height=0.34, color=ORANGE, label="its size terms only")
    ax.axvline(-math.log10(0.05), color=INK2, linewidth=1, linestyle="--")
    ax.set_yticks(y, [r["factor"] for r in ft], fontsize=7)
    ax.set_xlabel("-log10 Holm-adjusted p (dashed: p = 0.05)", fontsize=7, color=INK2)
    ax.set_title(f"{m.get('phase', 'phase2')}: is the factor significant on the surface, and does its effect change with size?",
                 fontsize=8.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_factor_tests.png"))
    plt.close(fig)


def fig_observed_vs_predicted(m, S, out):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=150)
    lim = [0, 0]
    for k, n in enumerate(_sizes(S)):
        cs = [c for c in m["cells"] if c["n"] == n]
        obs = np.array([c["y"] for c in cs])
        pred = S.y(np.array([c["z"] for c in cs]), n) + S.baseline(n)
        ax.scatter(pred, obs, s=10, color=SIZE_COLORS[k], alpha=0.7, linewidths=0, label=f"n = {n}")
        lim = [min(lim[0], obs.min(), pred.min()), max(lim[1], obs.max(), pred.max())]
    ax.plot(lim, lim, color=INK2, linewidth=0.8)
    ax.set_xlabel("predicted mean log(1 + RHD)", fontsize=7, color=INK2)
    ax.set_ylabel("observed mean log(1 + RHD)", fontsize=7, color=INK2)
    ax.set_title("Model check: each dot = one design row at one size", fontsize=8.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7)
    _style(ax, grid=True)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_observed_vs_predicted.png"))
    plt.close(fig)


# ---- interactive page ---------------------------------------------------------------------------------------------
HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>TJIT-MA __PHASE__: response surfaces</title>
<style>
 body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;color:#1a1a1a;margin:20px 28px;max-width:1400px}
 h1{font-size:19px;margin:0 0 4px} h2{font-size:15px;margin:26px 0 4px} p.note{color:#6b6b6b;font-size:12.5px;margin:2px 0 10px}
 .ctl{display:flex;flex-wrap:wrap;gap:14px 22px;align-items:center;font-size:13px;margin:8px 0}
 .ctl label{color:#6b6b6b} select{font-size:13px;padding:2px 4px}
 .row{display:flex;gap:10px;flex-wrap:wrap} .plot{flex:1 1 560px;min-width:420px;height:520px}
 #held{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:4px 26px;font-size:12.5px;margin:6px 0}
 #held div{display:grid;grid-template-columns:120px 1fr 56px;align-items:center;gap:8px}
 #held label{color:#6b6b6b;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
 .val{font-variant-numeric:tabular-nums;text-align:right}
 button{font-size:12.5px;padding:3px 9px} table{border-collapse:collapse;font-size:12px;margin-top:6px}
 td,th{padding:2px 9px;border-bottom:1px solid #e7e7e7;text-align:right} th:first-child,td:first-child{text-align:left}
</style>
<script>__PLOTLY__</script></head><body>
<h1>TJIT-MA __PHASE__: fitted response surfaces with instance size</h1>
<p class="note">Predicted RHD (%) = the fitted second-order surface in log(1 + RHD), back-transformed for an average
tuning instance of n jobs (lower is better). Factors not on the axes are held at the predicted optimum for n, or set
with the sliders. Axes in natural units over the design box; log-coded factors on log axes. Orange marker: optimum.</p>
<div class="ctl">
 <span><label>x factor </label><select id="fx"></select></span>
 <span><label>y factor </label><select id="fy"></select></span>
 <span><label>jobs n </label><input id="n" type="range" min="0" max="1" step="0.005" style="width:240px">
   <b id="nval" class="val"></b></span>
 <span><label><input id="hold" type="checkbox" checked> hold the other factors at the optimum for n</label></span>
 <button id="reset">reset sliders to optimum</button>
</div>
<div id="held"></div>
<div class="row"><div id="s3d" class="plot"></div><div id="s2d" class="plot"></div></div>
<div id="optab"></div>

<h2>Face-centred central composite design</h2>
<p class="note">The design projected onto any three factors: 8 corners (fractional-factorial rows), 6 face centres
(axial rows) and the centre. Colour = mean observed RHD (%) of the runs that project to the point at the chosen size;
marker size = number of runs. Drag to rotate.</p>
<div class="ctl">
 <span><label>factor 1 </label><select id="c1"></select></span>
 <span><label>factor 2 </label><select id="c2"></select></span>
 <span><label>factor 3 </label><select id="c3"></select></span>
 <span><label>jobs n </label><select id="cn"></select></span>
</div>
<div id="cube" class="plot" style="height:600px;max-width:900px"></div>
<script>
const M = __MODEL__;
const F = M.factors, K = F.length, RAMP = __RAMP__;
const CS = RAMP.map((c, i) => [i / (RAMP.length - 1), c]);
const terms = M.terms.map(t => [Object.entries(t[1]).map(([k, p]) => [+k, p]), t[2]]);
const L2 = x => Math.log2(x / 50);
const isLog = i => M.space[F[i]][2] === "log";
function nat(i, z) { const [lo, hi] = M.space[F[i]]; const u = (Math.max(-1, Math.min(1, z)) + 1) / 2;
  return isLog(i) ? Math.exp(Math.log(lo) + u * Math.log(hi / lo)) : lo + u * (hi - lo); }
function cod(i, x) { const [lo, hi] = M.space[F[i]];
  return isLog(i) ? 2 * Math.log(x / lo) / Math.log(hi / lo) - 1 : 2 * (x - lo) / (hi - lo) - 1; }
function interp(x, xs, ys) { if (x <= xs[0]) return ys[0]; for (let k = 1; k < xs.length; k++) if (x <= xs[k])
  return ys[k - 1] + (ys[k] - ys[k - 1]) * (x - xs[k - 1]) / (xs[k] - xs[k - 1]); return ys[ys.length - 1]; }
const bN = Object.keys(M.baseline).map(Number).sort((a, b) => a - b);
const baseline = n => interp(L2(n), bN.map(L2), bN.map(k => M.baseline[k]));
const tN = M.trajectory.map(t => t[0]);
const opt = n => F.map((_, i) => interp(L2(n), tN.map(L2), M.trajectory.map(t => t[1][i])));
function yhat(z, n) { const l = L2(n); let s = 0;
  for (let t = 0; t < terms.length; t++) { let v = M.beta[t] * Math.pow(l, terms[t][1]);
    for (const [i, p] of terms[t][0]) v *= Math.pow(z[i], p); s += v; } return s; }
const rhd = (z, n) => Math.expm1(Math.max(0, yhat(z, n) + baseline(n)));
const fmt = v => Math.abs(v) >= 10 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toFixed(3);

const $ = id => document.getElementById(id);
for (const s of ["fx", "fy", "c1", "c2", "c3"]) F.forEach((f, i) => $(s).add(new Option(f, i)));
const rank = M.factor_tests.slice().sort((a, b) => b.F - a.F).map(r => F.indexOf(r.factor));
$("fx").value = rank[0]; $("fy").value = rank[1];
$("c1").value = rank[0]; $("c2").value = rank[1]; $("c3").value = rank[2];
bN.forEach(n => $("cn").add(new Option(n + " jobs", n))); $("cn").value = bN[bN.length - 1];
const NMIN = Math.min(...M.n_grid), NMAX = Math.max(...M.n_grid);
const nOf = () => Math.round(NMIN * Math.pow(NMAX / NMIN, +$("n").value));
$("n").value = Math.log(Math.max(50, NMIN) / NMIN) / Math.log(NMAX / NMIN);
let held = opt(Math.max(50, NMIN));
function buildHeld() { const fx = +$("fx").value, fy = +$("fy").value, n = nOf(); const box = $("held"); box.innerHTML = "";
  if ($("hold").checked) held = opt(n);
  F.forEach((f, i) => { if (i === fx || i === fy) return;
    const d = document.createElement("div");
    d.innerHTML = `<label>${f}</label><input type="range" min="-1" max="1" step="0.01" value="${held[i]}" ` +
      `${$("hold").checked ? "disabled" : ""} data-i="${i}"><span class="val">${fmt(nat(i, held[i]))}</span>`;
    box.appendChild(d); });
  box.querySelectorAll("input").forEach(el => el.oninput = () => { held[+el.dataset.i] = +el.value;
    el.parentNode.querySelector(".val").textContent = fmt(nat(+el.dataset.i, +el.value)); draw(); }); }
function draw() {
  const fx = +$("fx").value, fy = +$("fy").value, n = nOf(); $("nval").textContent = n;
  if (fx === fy) { Plotly.purge("s3d"); Plotly.purge("s2d"); return; }
  if ($("hold").checked) held = opt(n);
  const G = 41, zs = [...Array(G).keys()].map(k => -1 + 2 * k / (G - 1));
  const xs = zs.map(z => nat(fx, z)), ys = zs.map(z => nat(fy, z));
  const Z = zs.map(zy => zs.map(zx => { const z = held.slice(); z[fx] = zx; z[fy] = zy; return rhd(z, n); }));
  const o = opt(n), zo = $("hold").checked ? o : held;
  const best = (() => { let b = [0, 0, Infinity]; Z.forEach((r, a) => r.forEach((v, c) => { if (v < b[2]) b = [c, a, v]; })); return b; })();
  const ox = $("hold").checked ? nat(fx, o[fx]) : xs[best[0]], oy = $("hold").checked ? nat(fy, o[fy]) : ys[best[1]];
  const zz = held.slice(); zz[fx] = cod(fx, ox); zz[fy] = cod(fy, oy); const ov = rhd(zz, n);
  const ax = (i, t) => ({ title: { text: F[i] }, type: isLog(i) ? "log" : "linear", gridcolor: "#e7e7e7", zeroline: false });
  Plotly.react("s3d", [{ type: "surface", x: xs, y: ys, z: Z, colorscale: CS, showscale: false,
      contours: { z: { show: true, usecolormap: false, color: "white", width: 1, project: { z: false } } },
      hovertemplate: `${F[fx]} %{x:.3g}<br>${F[fy]} %{y:.3g}<br>RHD %{z:.2f}%<extra></extra>` },
    { type: "scatter3d", mode: "markers", x: [ox], y: [oy], z: [ov], marker: { size: 6, color: "#f47230", line: { color: "#1a1a1a", width: 1 } },
      hovertemplate: `optimum<br>${F[fx]} %{x:.3g}<br>${F[fy]} %{y:.3g}<br>RHD %{z:.2f}%<extra></extra>` }],
    { title: { text: `3D: predicted RHD (%), n = ${n}`, font: { size: 13 }, x: 0.02 }, margin: { l: 0, r: 0, t: 36, b: 0 },
      scene: { xaxis: ax(fx), yaxis: ax(fy), zaxis: { title: { text: "RHD (%)" }, gridcolor: "#e7e7e7" },
               camera: { eye: { x: 1.6, y: -1.6, z: 0.9 } } }, showlegend: false }, { responsive: true });
  Plotly.react("s2d", [{ type: "contour", x: xs, y: ys, z: Z, colorscale: CS, ncontours: 18,
      contours: { showlabels: true, labelfont: { size: 9, color: "#1a1a1a" } }, line: { color: "white", width: 0.6 },
      colorbar: { title: { text: "RHD (%)", side: "right" }, thickness: 12, outlinewidth: 0 },
      hovertemplate: `${F[fx]} %{x:.3g}<br>${F[fy]} %{y:.3g}<br>RHD %{z:.2f}%<extra></extra>` },
    { type: "scatter", mode: "markers", x: [ox], y: [oy], marker: { size: 13, symbol: "star", color: "#f47230", line: { color: "#1a1a1a", width: 1 } },
      hovertemplate: `optimum<br>${F[fx]} %{x:.3g}<br>${F[fy]} %{y:.3g}<extra></extra>` }],
    { title: { text: `2D contour: predicted RHD (%), n = ${n}`, font: { size: 13 }, x: 0.02 }, margin: { l: 60, r: 10, t: 36, b: 50 },
      xaxis: ax(fx), yaxis: ax(fy), showlegend: false, plot_bgcolor: "white" }, { responsive: true });
  $("optab").innerHTML = "<table><tr><th>optimum at n = " + n + "</th>" + F.map(f => `<th>${f}</th>`).join("") +
    `<th>pred. RHD</th></tr><tr><td></td>` + o.map((z, i) => `<td>${fmt(nat(i, z))}</td>`).join("") +
    `<td>${rhd(o, n).toFixed(2)}%</td></tr></table>`;
}
function drawCube() {
  const a = [+$("c1").value, +$("c2").value, +$("c3").value], n = +$("cn").value;
  const pts = {};
  for (const c of M.cells) { if (c.n !== n) continue;
    const key = a.map(i => Math.round(c.z[i])).join(",");
    const p = pts[key] || (pts[key] = { s: 0, r: 0 }); p.s += c.RHD * c.runs; p.r += c.runs; }
  const keys = Object.keys(pts), P = keys.map(k => k.split(",").map(Number));
  const kind = P.map(p => p.filter(v => v !== 0).length);
  const lab = kind.map(k => k === 3 ? "corner" : k === 0 ? "centre" : k === 1 ? "face centre" : "edge");
  const val = keys.map(k => pts[k].s / pts[k].r), runs = keys.map(k => pts[k].r);
  const ex = [], ey = [], ez = [];
  for (const p of [[-1,-1,-1],[1,-1,-1],[-1,1,-1],[1,1,-1],[-1,-1,1],[1,-1,1],[-1,1,1],[1,1,1]])
    for (let d = 0; d < 3; d++) if (p[d] === -1) { const q = p.slice(); q[d] = 1;
      ex.push(nat(a[0], p[0]), nat(a[0], q[0]), null); ey.push(nat(a[1], p[1]), nat(a[1], q[1]), null); ez.push(nat(a[2], p[2]), nat(a[2], q[2]), null); }
  const o = opt(n), rmax = Math.max(...runs);
  const ax = i => ({ title: { text: F[i] }, type: isLog(i) ? "log" : "linear", gridcolor: "#e7e7e7",
    tickvals: [-1, 0, 1].map(z => nat(i, z)), ticktext: [-1, 0, 1].map(z => fmt(nat(i, z))) });
  Plotly.react("cube", [
    { type: "scatter3d", mode: "lines", x: ex, y: ey, z: ez, line: { color: "#c8c8c8", width: 3 }, hoverinfo: "skip" },
    { type: "scatter3d", mode: "markers", x: P.map(p => nat(a[0], p[0])), y: P.map(p => nat(a[1], p[1])), z: P.map(p => nat(a[2], p[2])),
      marker: { size: runs.map(r => 7 + 9 * Math.sqrt(r / rmax)), color: val, colorscale: CS, line: { color: "#6b6b6b", width: 1 },
        colorbar: { title: { text: "mean RHD (%)", side: "right" }, thickness: 12, outlinewidth: 0 } },
      text: lab, customdata: runs.map((r, k) => [r, val[k]]),
      hovertemplate: "%{text}<br>mean RHD %{customdata[1]:.2f}%<br>%{customdata[0]} runs<extra></extra>" },
    { type: "scatter3d", mode: "markers", x: [nat(a[0], o[a[0]])], y: [nat(a[1], o[a[1]])], z: [nat(a[2], o[a[2]])],
      marker: { size: 7, symbol: "diamond", color: "#f47230", line: { color: "#1a1a1a", width: 1 } },
      hovertemplate: "predicted optimum<extra></extra>" }],
    { margin: { l: 0, r: 0, t: 30, b: 0 }, showlegend: false,
      title: { text: `Face-centred design, n = ${n}: mean observed RHD (%) per projected design point`, font: { size: 13 }, x: 0.02 },
      scene: { xaxis: ax(a[0]), yaxis: ax(a[1]), zaxis: ax(a[2]), aspectmode: "cube" } }, { responsive: true });
}
for (const id of ["fx", "fy"]) $(id).onchange = () => { buildHeld(); draw(); };
$("n").oninput = () => { if ($("hold").checked) buildHeld(); draw(); };
$("hold").onchange = () => { buildHeld(); draw(); };
$("reset").onclick = () => { held = opt(nOf()); buildHeld(); draw(); };
for (const id of ["c1", "c2", "c3", "cn"]) $(id).onchange = drawCube;
buildHeld(); draw(); drawCube();
</script></body></html>
"""


def write_html(m, out):
    from plotly.offline import get_plotlyjs
    page = (HTML.replace("__PLOTLY__", get_plotlyjs()).replace("__MODEL__", json.dumps(m))
            .replace("__PHASE__", m.get("phase", "phase2"))
            .replace("__RAMP__", json.dumps(RAMP)))
    with open(os.path.join(out, "response_surfaces.html"), "w", encoding="utf-8") as f:
        f.write(page)


def all_figures(m, out):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    S = Surface(m)

    def rd(name):
        with open(os.path.join(out, name)) as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for k, v in r.items():
                try:
                    r[k] = float(v) if v not in ("True", "False") else v == "True"
                except ValueError:
                    pass
        return rows
    opt_rows, exps = rd("optimum_by_size.csv"), rd("exponents.csv")
    for r in opt_rows:
        r["n"] = int(r["n"])
    fig_design_cube(m, S, out)
    fig_surfaces_2d(m, S, out)
    fig_contour_matrix(m, S, out)
    fig_optimum_by_size(m, S, out, opt_rows, exps)
    fig_factor_tests(m, out)
    fig_observed_vs_predicted(m, S, out)
    write_html(m, out)
