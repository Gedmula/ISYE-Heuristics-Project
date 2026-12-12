"""Run configuration for TJIT-MA (GA family).  Edit here, then run python tjitma/run.py.
All algorithm parameters and their defaults are in tjitma/algorithm.py (DEFAULTS); anything set in
PARAMS overrides them."""
from common.excel_instances import select
from common.paths import CALIBRATION, HOLDOUT, IISE, RUNS

# Official instances: how many to run from each class.  None = all of the class, 0 = none.  The k
# instances of a class are spread over the job counts (instance 1 of every size first, then 2, ...).
IISE_PER_CLASS = {"loose": None, "moderate": None, "tight": None}
INSTANCES = select(IISE_PER_CLASS)   # instance files and/or folders; or [HOLDOUT], [CALIBRATION], ...
BUDGET = 200_000               # exact evaluations per run (§9.2)
SEEDS = list(range(1, 11))     # one run per seed: 10 independent runs per instance
PARAMS = dict()                # empty = the DEFAULTS of tjitma/algorithm.py: the size-scaled DOE setting (doe_rsm/).
# A parameter set here overrides its default and is not size-scaled, e.g. dict(N=20) or dict(ls_mode="descent").
# switches (§6.2): ls_mode="tabu"|"descent"|"none", intensify_mode="tabu"|"descent"|"off"
USE_TUNED = True               # use the DOE's selected configuration (results/selection.json) when available
FIGURES = True                 # per instance, for its best seed only: fronts, convergence, search history, benchmark,
#                              and the solution figures (Gantt, thermal, batches) of the min-C_max, knee, min-T_max plans
BENCHMARK = True              # compare with the benchmark results in Data/ (official instances only)
DISCRETE_TIME = False          # True: discrete time, every cooling window W_j rounded down to whole time units, so
#                              all start and finish times are whole numbers (use another TAG, e.g. "iise_discrete")
WORKERS = 26                 # parallel instance x seed runs; None -> all logical processors
OUT = RUNS                     # results go to <OUT>/tjitma/<TAG>/
TAG = "iise"                     # output sub-folder name; None -> a new folder named by the current date-time
OVERWRITE = True              # results already in the folder (same instance and seed): False = keep them and run only the
#                              other instances, True = run them again and replace them.  Needs a fixed TAG: with TAG = None
#                              every run starts a new folder, so nothing exists yet.
