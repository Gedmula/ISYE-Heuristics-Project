"""Run settings for TJIT-ABAC.  Edit here, then run:  python code/run.py

The algorithm's parameters are in abac/config.py (ABACParams); their defaults are the tuned values used in the official
runs.  PARAMS below changes them for an experiment (leave it empty to run TJIT-ABAC as frozen).

MODE "demo" runs six small instances for a quick look (a few minutes with 4 workers).  MODE "official" is the
batch reported in the project report: all 147 official instances, 10 seeds, 200,000 evaluations per run (1,470 runs of
20 to 50 seconds each; several hours on a few workers).  MODE "tuning" runs the 12 tuning instances (10 to 200 jobs).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from abac.excel import official_instances                       # noqa: E402
from abac.paths import RUNS_ROOT, TUNING                         # noqa: E402

MODE = "demo"                  # "demo", "official" or "tuning"

# Which instances: the official set (instances/official/json), as many per class as PER_CLASS says (None = all of the
# class, 0 = none) and only the job counts in SIZES (None = all); or a list of instance files / folders.
if MODE == "official":
    PER_CLASS = {"loose": None, "moderate": None, "tight": None}
    SIZES = None                   # e.g. [200] for the 200-job instances only
    INSTANCES = official_instances(PER_CLASS, SIZES)
    SEEDS = list(range(1, 11))     # independent runs per instance
elif MODE == "tuning":
    INSTANCES = [TUNING]
    SEEDS = [1, 2, 3]
else:
    PER_CLASS = {"loose": 2, "moderate": 2, "tight": 2}
    SIZES = [10]
    INSTANCES = official_instances(PER_CLASS, SIZES)
    SEEDS = [1, 2, 3]
TAG = MODE                     # results go to runs/<TAG>/; change it for another batch, so one never mixes with another

BUDGET = 200_000               # exact evaluations per run
# Changes to the tuned settings, e.g. dict(p_repack=0.3); {} = TJIT-ABAC as frozen.
# DOE_EXT is the balanced optimum of the DOE extension (results/doe_ext/).  Its official batch was not better than the
# frozen settings (RHD +0.14 points, 17 % slower), so it is kept only for reference: PARAMS = DOE_EXT re-runs it.
DOE_EXT = dict(SN=20, onlooker_ratio=0.4, p_repack=0.3, rp_hi=0.75, limit_factor=1.0, employed_best_of=3, p_rand=0.05,
               eps_r=0.15, c_extra=0.05, mem_rho=0.4)
PARAMS = {}                    # the frozen (tuned) settings
WORKERS = 4                    # runs at once (a fresh process each; one 200-job run peaks at about 300 MB); None = all CPUs
OVERWRITE = False              # results already in the folder: False = keep them and run only the others
OUT = RUNS_ROOT
