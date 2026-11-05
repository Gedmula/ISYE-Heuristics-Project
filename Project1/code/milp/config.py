"""Run configuration for the exact MILP (epsilon-constraint Pareto front).  Edit here, then run
python milp/run.py.  The model is milp/model.py, the front procedure milp/front.py."""
import os

from common.excel_instances import select
from common.paths import RUNS

# Official instances: how many to run from each class.  None = all of the class, 0 = none.  The k
# instances of a class are spread over the job counts in SIZES (instance 1 of every size first, ...).
IISE_PER_CLASS = {"loose": None, "moderate": 0, "tight": 0}
SIZES = [10]                   # job counts to draw from; None = all.  The model has n*n*m binaries,
#                                so 10 jobs solve, 20 jobs are hard and 50+ are out of reach.
INSTANCES = select(IISE_PER_CLASS, sizes=SIZES)   # or a list of instance files / folders
TIME_LIMIT = 3600              # seconds per instance for the whole front
POINT_LIMIT = None             # seconds per single MILP solve; None = whatever is left of TIME_LIMIT
STEP = 1e-3                    # T_max must drop by at least this much from one Pareto point to the next
REL_GAP = 1e-6                 # MIP optimality gaps: a solve counts as optimal within these
ABS_GAP = 1e-6
THREADS = 1                    # HiGHS threads per solve
WORKERS = 8                    # instances solved in parallel (keep WORKERS x THREADS <= logical processors);
#                                None -> all logical processors
WARM_START = True              # start each solve from the best known plan: the TJIT-MA archive of the
#                                instance (from TJITMA_RUNS) and the MILP points found so far
TJITMA_RUNS = os.path.join(RUNS, "tjitma", "iise")   # TJIT-MA results used for warm starts and comparison
COMPARE = True                 # compare with the TJIT-MA front and the benchmark results in Data/
FIGURES = True
OUT = RUNS                     # results go to <OUT>/milp/<TAG>/<Class>/<n>Jobs/<instance>/
TAG = "iise"                   # output sub-folder name; None -> a new folder named by the current date-time
OVERWRITE = False              # instances already solved in the folder: False = keep them and solve only
#                                the others, True = solve them again and replace them
