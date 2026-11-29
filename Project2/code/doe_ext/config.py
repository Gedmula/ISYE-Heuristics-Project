"""Settings of the DOE extension (stage 6: region extension; stage 7: confirmation).  Edit here, then run from
the code/ folder:

    python doe_ext/make_instances.py      once: writes the four extra tuning instances (instances/tuning_ext/)
    python doe_ext/run.py                 runs STAGE (resumable; one file results/doe_ext_<stage>/runs.jsonl)
    python doe_ext/analyze.py             tables, figures and the recommendation (results/doe_ext_<stage>/)
    python doe_ext/surface.py             stage 6: interactions, response surfaces and the quality-time desirability
                                          (results/doe_ext_extend/surface/); its balanced optimum is DOE_EXT in code/config.py

Why: in the five-stage DOE several tuned values ended on the boundary of the region the experiment explored (colony
size 15, onlooker ratio 0.5, repack probability 0.2, repack window 0.6, employed best-of 3, random scouts 0.1, random
moves 0.25, targeted C-moves 0.15, evaporation 0.3, and the abandonment limit, later made size-dependent).  A fitted
optimum on a boundary says nothing about what lies beyond it.  Stage 6 is a definitive screening design CENTRED ON THE
TUNED SETTING whose levels extend every boundary factor past its old range; its centre run is the tuned setting itself,
replicated, so every other point is a paired comparison with the incumbent and curvature at the incumbent is estimable.
The tuning set gets four instances with the official structure (2 machines, Q = 20), three of them with 200 jobs,
because the original set had only two 200-job instances.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)                                   # the submission folder
TUNING = os.path.join(ROOT, "instances", "tuning")              # the 12 instances of the original DOE
TUNING_EXT = os.path.join(ROOT, "instances", "tuning_ext")      # the 4 extra instances (make_instances.py)
RESULTS = os.path.join(ROOT, "results")

STAGE = "extend"            # "extend" (stage 6, the design below) or "confirm" (stage 7, CANDIDATES against the tuned setting)

# ---- stage 6: definitive screening design centred on the tuned setting --------------------------------------------
# factor (ABACParams name): (low, centre = tuned, high).  Integer factors are rounded.
FACTORS = {
    "SN":               (10, 15, 20),        # food sources (tuned 15 sat at the low end of 15-33)
    "onlooker_ratio":   (0.25, 0.5, 0.75),   # onlookers per cycle / SN (tuned 0.5 sat at the low end of 0.5-1.5)
    "p_repack":         (0.1, 0.2, 0.3),     # C-end repack probability (tuned 0.2: low end of 0.2-0.6)
    "rp_hi":            (0.45, 0.6, 0.75),   # largest repack share (tuned 0.6: high end of 0.3-0.6)
    "limit_factor":     (1.0, 2.0, 3.0),     # abandonment limit = max(40, ceil(limit_factor * n))
    "employed_best_of": (2, 3, 4),           # candidates an employed bee may evaluate (tuned 3: high end of 1-3)
    "p_rand":           (0.05, 0.1, 0.15),   # random STBC scouts (tuned 0.1: low end of 0.1-0.4)
    "eps_r":            (0.15, 0.25, 0.35),  # random-move share of a list (tuned 0.25: high end of 0.05-0.25)
    "c_extra":          (0.05, 0.15, 0.25),  # targeted C-moves share (tuned 0.15: low end of 0.15-0.45)
    "mem_rho":          (0.2, 0.3, 0.4),     # memory evaporation (tuned 0.3: high end of 0.1-0.3)
}
INTEGER = {"SN", "employed_best_of"}
CONFERENCE_ORDER = 12       # conference matrix order (>= number of factors, even): 2 * 12 + 1 = 25 design points
SEEDS = [4201, 4202, 4203]                  # every design point
CENTRE_EXTRA_SEEDS = [4204, 4205, 4206, 4207, 4208, 4209]   # the centre (tuned setting) also: 9 seeds, for pure error
BUDGET = 200_000            # the official budget (the original DOE screened at 50-100 % of 100,000)

# ---- stage 7: confirmation ------------------------------------------------------------------------------------------
# Filled after analyze.py of stage 6: {name: {parameter: value}}; each runs against the tuned setting on new seeds.
CANDIDATES = {}
CONFIRM_SEEDS = list(range(4301, 4311))     # 10 new seeds

# ---- execution --------------------------------------------------------------------------------------------------------
WORKERS = 24                # parallel runs (a fresh process each; one 200-job run peaks at about 300-400 MB)
DRY_RUN = False             # True: 2,000 evaluations, the first two instances and one seed (a quick check of the pipeline)
ALPHA = 0.05                # significance level of the analysis


def out_dir(stage=None):
    return os.path.join(RESULTS, f"doe_ext_{stage or STAGE}" + ("_dry" if DRY_RUN else ""))
