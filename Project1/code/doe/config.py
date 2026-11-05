"""DOE configuration (Algorithm_Design.md §9.2-9.3).  Edit here, then run python doe/run.py."""
from common.excel_instances import select
from common.paths import CALIBRATION, RESULTS

# what doe/run.py does
COMMAND = "all"                # baselines | pilot | screen | analyze | confirm | select | final | all
                               # (all = baselines -> pilot -> screen -> confirm -> select)
ALG = "tjitma"                 # algorithm tuned (screen, confirm)
STAGE = "screen"               # stage re-analysed by COMMAND = "analyze"
QUICK = False                  # smoke test: tiny budgets, 2 instances, 3 configurations -> results_quick/

# factor levels of the 3^3 screening designs (tuned with the tabu component switched on)
GRIDS = {
    "tjitma": {"N": [20, 40, 60], "L_TS": [5, 15, 30], "p_ls": [0.25, 0.5, 1.0]},
}
# switch settings compared in confirmation (§6.2); "off" variants contain no tabu component
SWITCHES = {
    "tjitma": {"tabu": dict(ls_mode="tabu", intensify_mode="tabu"),
               "descent": dict(ls_mode="descent", intensify_mode="descent"),
               "none": dict(ls_mode="none", intensify_mode="off")},
}
DEFAULT_SWITCH = {"tjitma": "tabu"}

BUDGET = {"pilot": 50_000, "screen": 50_000, "confirm": 200_000, "final": 200_000}
REPS = {"pilot": 3, "screen": 2, "confirm": 5, "final": 10}
TOP_K = 3                      # screening finalists per algorithm carried to confirmation
PILOT_LC = [8, 16, 32]         # Stage 0: candidate-list size
DEFAULT_LC = 16                # used if the pilot has not been run

TOL_PP, SPEED = 0.25, 0.10     # selection: within 0.25 pp of the best and >= 10 % faster -> preferred

WORKERS = 8                   # parallel runs; None -> all logical processors

CALIBRATION_DIR = CALIBRATION  # tuning instances (G1-G6)
# test instances for the final stage (the official set): instances per class, None = all, 0 = none
IISE_PER_CLASS = {"loose": None, "moderate": None, "tight": None}
FINAL_DIR = select(IISE_PER_CLASS)   # a folder, or a list of instance files
RESULTS_DIR = RESULTS
QUICK_DIR = RESULTS + "_quick"
