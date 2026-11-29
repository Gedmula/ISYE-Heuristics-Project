"""Run TJIT-ABAC on the instances and seeds in config.py (all settings are there).

    python code/run.py

Outputs: runs/<TAG>/<Class>/<n>Jobs/<instance>/<instance>_s<seed>/{result.json, front.csv}, runs/<TAG>/summary.csv,
and runs/<TAG>/runs.jsonl (every run's front with its plans, time and statistics in one log).
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config as cfg                                             # noqa: E402
from abac.runner import run_and_report                           # noqa: E402


def main():
    out = os.path.join(cfg.OUT, cfg.TAG or time.strftime("%Y%m%d-%H%M%S"))
    print(f"TJIT-ABAC (tuned settings), changes: {cfg.PARAMS or 'none'}")
    run_and_report("tjit_abac", cfg.INSTANCES, cfg.BUDGET, cfg.SEEDS, cfg.PARAMS, out, workers=cfg.WORKERS,
                   overwrite=cfg.OVERWRITE)
    print(f"results in {out}")


if __name__ == "__main__":
    main()
