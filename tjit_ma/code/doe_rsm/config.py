"""Settings of the response-surface DOE of TJIT-MA with instance-size scaling.  Edit here, then run from code/:

    python doe_rsm/make_instances.py    once: the 45 tuning instances (Damodaran generator) -> instances/tuning_rsm/
    python doe_rsm/run.py               runs PHASE (resumable: one JSON file per run in results/doe_rsm/<phase>/)
    python doe_rsm/analyze.py           tables and figures of PHASE (results/doe_rsm/<phase>/analysis/)

Phases
    phase0   pilot: noise per size, power analysis (seeds needed), smoke test of the extreme corners
    phase1   definitive screening design (13 factors) crossed with instance size
    phase2   face-centred central composite design on the active factors, crossed with size -> exponents b
    phase2b  the same on a box moved past the phase-2 edges (7 factors, 50-200 jobs)
    phase3   confirmation on a generated holdout set (never the official instances): current tuned vs phase-2 scaled
             vs phase-2b fixed and scaled (analysis: confirm.py)

Factors are coded to [-1, 1].  "log" factors are coded on a log scale (the centre is the geometric mean of the
range), so a size-scaling law x(n) = x_ref (n/50)^b is linear in the coded units; "lin" factors are coded linearly.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
PROJECT = os.path.dirname(CODE)
INSTANCES = os.path.join(PROJECT, "instances", "tuning_rsm")
RESULTS = os.path.join(PROJECT, "results", "doe_rsm")

PHASE = "phase3"

# ---- factors: name -> (low, high, scale, integer) ------------------------------------------------------------------
FACTORS = {
    "N":               (8, 60, "log", True),      # population size (tuned 20 sat at the low end of 20-60)
    "L_TS":            (10, 80, "log", True),     # local-search iterations (tuned 30 sat at the high end of 5-30)
    "Lc":              (6, 40, "log", True),      # candidates per local-search iteration
    "intensify_iters": (5, 40, "log", True),      # iterations of each extreme-point intensification
    "stagnation_gens": (5, 25, "log", True),      # generations without archive change before immigrants
    "intensify_every": (5, 25, "log", True),      # generations between extreme-point intensifications
    "theta":           (0.25, 1.0, "log", False), # tabu tenure factor (tenure = ceil(theta sqrt(n) u))
    "p_ls":            (0.1, 1.0, "lin", False),  # local-search probability
    "pm":              (0.1, 0.6, "lin", False),  # mutation probability
    "pc":              (0.6, 1.0, "lin", False),  # crossover probability
    "eps_r":           (0.05, 0.30, "lin", False),  # random-move share of a candidate list
    "p_min":           (0.05, 0.35, "lin", False),  # floor of the C/T split of a candidate list
    "immigrant_frac":  (0.05, 0.30, "lin", False),  # share of the population replaced at stagnation
}
FIXED = dict(ls_mode="tabu", intensify_mode="tabu", d_min=0.05)   # not varied
# the earlier tuned setting (old DOE, C08) on the previous defaults it was run with; superseded by phase 3
from tjitma.algorithm import LEGACY_DEFAULTS                                                  # noqa: E402
CURRENT_TUNED = dict(LEGACY_DEFAULTS, N=20, L_TS=30, p_ls=0.5, Lc=16, ls_mode="tabu", intensify_mode="tabu")

# ---- tuning instances: Damodaran's generator (make_instances.py), never the official instances ---------------------
SIZES = [10, 20, 50, 100, 200]
CLASSES = ["loose", "moderate", "tight"]
REPLICATES = 3                     # job-data replicates per size; each is used in all three thermal classes
GEN_SEED = 20261211                # master seed of the tuning instances

BUDGET = 200_000                   # the official budget: the optimum at 50k is not the optimum at 200k

# ---- phase 0 -------------------------------------------------------------------------------------------------------
P0_REPLICATES = [1]                # one job-data replicate per size x class: 15 instances
P0_SEEDS = [1, 2, 3, 4, 5]         # centre and current tuned setting, 5 seeds each (noise per size)
P0_SMOKE_SIZES = [10, 200]         # all-low and all-high corners, 1 seed, smallest and largest size
P0_DELTA = 1.0                     # smallest RHD difference (percentage points) the later phases must detect
P0_POWER = 0.80
ALPHA = 0.05

# ---- phase 1: definitive screening design (13 factors, conference matrix of order 14 -> 29 rows) x instance size -----
# Phase 0 showed every 10-job run (both extreme corners included) reaching the same front: 10 jobs carry no tuning
# information, so phase 1 uses 20-200 jobs, all 3 replicates x 3 classes (36 instances).  Seeds per (instance, row) by
# size: run-to-run noise is 2-4 pp at 20-50 jobs and 8.5-10.6 pp at 100-200 jobs (phase0/analysis/noise.csv).
P1_SIZES = [20, 50, 100, 200]
P1_SEEDS_BY_SIZE = {20: 1, 50: 1, 100: 2, 200: 2}
P1_CENTRE_EXTRA = 2                # the centre row gets this many extra seeds per instance (pure error at the centre)
CONFERENCE_ORDER = 14              # >= number of factors, order - 1 prime (13): 2 * 14 + 1 = 29 design rows
P1_ALPHA = 0.05                    # significance level after Holm correction over the 13 factors

# ---- phase 2: face-centred central composite design on the 8 active factors x instance size ------------------------
# Phase 1 put the best settings on the edges of the phase-1 box (N = 8 and Lc = 40 in every best row; p_ls, pc, eps_r,
# stagnation_gens at their edges at 100-200 jobs), so the phase-2 box is moved there and partly widened.
P2_RANGES = {
    "N":               (4, 16, "log", True),
    "L_TS":            (8, 40, "log", True),
    "Lc":              (24, 96, "log", True),
    "stagnation_gens": (3, 15, "log", True),
    "intensify_every": (3, 15, "log", True),
    "p_ls":            (0.05, 0.5, "lin", False),
    "pc":              (0.5, 0.9, "lin", False),
    "eps_r":           (0.15, 0.45, "lin", False),
}
# factors inactive in phase 1 (Holm): coded value on the phase-1 range (phase1/analysis/recommendation.json)
P2_FIXED_CODED = {"intensify_iters": 1.0, "theta": 0.0, "pm": 0.0, "p_min": 0.0, "immigrant_frac": 0.0}
P2_SIZES = P1_SIZES
P2_SEEDS_BY_SIZE = dict(P1_SEEDS_BY_SIZE)
P2_CENTRE_EXTRA = 4                # extra seeds per instance at the centre: pure error and lack of fit
# 2^(8-2) resolution V fraction (Montgomery, Table 8.14: G = ABCD, H = ABEF): the six base factors form a full 2^6,
# the two generated ones are products of four base columns -> I = ABCDG = ABEFH = CDEFGH, shortest word 5
P2_GENERATORS = {"intensify_every": ("N", "L_TS", "Lc", "stagnation_gens"),
                 "eps_r": ("N", "L_TS", "p_ls", "pc")}
# Lc gets its own size multiplier, Lc(n) = Lc_design (n/50)^b, only if the top of its range exceeds the candidate
# neighbourhood of some instance size (doe_rsm/lc_check.py -> results/doe_rsm/phase2/lc_check.csv).  The check found
# the neighbourhood at 20 jobs to be 190-340 distinct moves (10th-90th percentile) against Lc <= 96: no multiplier.
P2_LC_EXPONENT = 0.0
P2_ALPHA = 0.05                    # used by phase 2 and 2b
P2_BOOT = 400                      # parametric bootstrap draws for the confidence intervals of optima and exponents

# ---- phase 2b: the phase-2 optimum sat on the box edge for N, pc, Lc, eps_r, L_TS and intensify_every at 100-200
# jobs (L_TS at its top at every size), so the box is moved past those edges.  stagnation_gens was not significant
# (p = 0.09): fixed at the phase-2 centre.  20 jobs dropped: RHD is already ~0.2-1 % there.  Lc <= 192 stays inside
# the candidate neighbourhood at 50-200 jobs (10th percentile 281 at 50 jobs; lc_check.csv), so no Lc multiplier.
P2B_RANGES = {
    "N":               (3, 12, "log", True),
    "L_TS":            (25, 120, "log", True),
    "Lc":              (48, 192, "log", True),
    "intensify_every": (8, 30, "log", True),
    "p_ls":            (0.05, 0.5, "lin", False),
    "pc":              (0.3, 0.7, "lin", False),
    "eps_r":           (0.3, 0.6, "lin", False),
}
P2B_FIXED = {"stagnation_gens": 7}
P2B_SIZES = [50, 100, 200]
P2B_SEEDS_BY_SIZE = {50: 1, 100: 2, 200: 2}
P2B_CENTRE_EXTRA = 4
# 2^(7-1) resolution VII half fraction: G = ABCDEF (I = ABCDEFG)
P2B_GENERATORS = {"eps_r": ("N", "L_TS", "Lc", "intensify_every", "p_ls", "pc")}

# ---- phase 3: confirmation on a holdout set of generated instances (instances/holdout_rsm/, HR<n>J_R<r>_<Class>):
# the same generator as the tuning set with a different master seed, never used for tuning.  The official instances
# are not used by any phase of this DOE (user's rule), phase 3 included.
#   python doe_rsm/make_instances.py holdout     once: writes the holdout set (does not read the official files)
#   tuned       the current tuned setting (CURRENT_TUNED, results/selection.json)
#   p2_scaled   phase-2 size-scaled recommendation      p2b_fixed   phase-2b fixed optimum (one setting for all sizes)
#   p2b_scaled  phase-2b size-scaled recommendation
# A scaled setting starts from the unrounded x_ref of its law (exponents.csv) and is kept inside P3_SCALE_BOUNDS:
# the union of the phase-2 and phase-2b boxes, the region whose surface was fitted (20-200 jobs).  The algorithm
# clips every scaled parameter to the tested floor and ceiling as well (algorithm.SCALE_MULT, SCALE_ADD).
HOLDOUT = os.path.join(PROJECT, "instances", "holdout_rsm")
HOLDOUT_SEED = 70718293             # master seed of the holdout set (the tuning set uses GEN_SEED)
HOLDOUT_REPLICATES = 10             # job-data replicates per size x 3 classes = 30 instances per size, 150 in all
P3_ARMS = ["tuned", "p2_scaled", "p2b_fixed", "p2b_scaled"]
P3_SEEDS = [1, 2, 3, 4, 5]          # common random numbers: the same 5 seeds per instance for every arm
P3_SCALE_BOUNDS = {f: (min(r[0] for r in rs), max(r[1] for r in rs))
                   for f in set(P2_RANGES) | set(P2B_RANGES)
                   for rs in [[R[f] for R in (P2_RANGES, P2B_RANGES) if f in R]]}
P3_ALPHA = 0.05

# the response-surface phases share design.py / rsm.py; this table tells them apart
RSM_PHASES = {
    "phase2": dict(ranges=P2_RANGES, generators=P2_GENERATORS, sizes=P2_SIZES, seeds=P2_SEEDS_BY_SIZE,
                   centre_extra=P2_CENTRE_EXTRA, fixed={}),
    "phase2b": dict(ranges=P2B_RANGES, generators=P2B_GENERATORS, sizes=P2B_SIZES, seeds=P2B_SEEDS_BY_SIZE,
                    centre_extra=P2B_CENTRE_EXTRA, fixed=P2B_FIXED),
}

WORKERS = 16                      # parallel runs (20 logical processors on this machine)
DRY_RUN = False                 # True: 3,000 evaluations, results in results/doe_rsm_dry/ (pipeline check)


def out_dir(phase=None):
    return os.path.join(RESULTS + ("_dry" if DRY_RUN else ""), phase or PHASE)
