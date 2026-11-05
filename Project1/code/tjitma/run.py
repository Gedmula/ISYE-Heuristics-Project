"""Run TJIT-MA (GA family) and produce its figures.  All settings are in tjitma/config.py.

    python tjitma/run.py
Outputs: <OUT>/tjitma/<TAG>/<instance>_s<seed>/ (see common/runner.py)."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.plots import plot_ga_history                    # noqa: E402
from common.runner import run_and_report, tuned_params      # noqa: E402
import tjitma.config as cfg                                   # noqa: E402
from tjitma.algorithm import run                              # noqa: E402


def main():
    params, source = dict(cfg.PARAMS), "config.py"
    if cfg.USE_TUNED:
        tuned = tuned_params("tjitma")
        if tuned:
            params, source = dict(tuned[0]), tuned[1]
    print(f"TJIT-MA (GA family)  params ({source}): {params}")
    if not cfg.TAG and not cfg.OVERWRITE:
        print("note: TAG is None, so this run writes to a new folder and nothing can be skipped; "
              "set TAG to a fixed name to keep results between runs")
    out = os.path.join(cfg.OUT, "tjitma", cfg.TAG or time.strftime("%Y%m%d-%H%M%S"))
    run_and_report("tjitma", run, plot_ga_history, cfg.INSTANCES, cfg.BUDGET, cfg.SEEDS, params, out,
                   figures=cfg.FIGURES, workers=cfg.WORKERS, benchmark=cfg.BENCHMARK, overwrite=cfg.OVERWRITE,
                   discrete=cfg.DISCRETE_TIME)
    print(f"results in {out}")


if __name__ == "__main__":
    main()
