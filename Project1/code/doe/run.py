"""Run the DOE (Algorithm_Design.md §9).  All settings are in doe/config.py:

    COMMAND = "baselines"   dispatching rules + STBC on all instances
              "pilot"       Stage 0: candidate-list size L_c
              "screen"      3^3 DOE per algorithm in ALG (+ ANOVA, figures)
              "analyze"     re-make tables/figures of STAGE
              "confirm"     top-3 configs x switch settings at 200k
              "select"      selection rule -> results/selection.json
              "final"       frozen winner on the test set (FINAL_DIR)
              "all"         baselines -> pilot -> screen -> confirm -> select
    QUICK = True  for a smoke test (tiny budgets, 2 instances, 3 configurations; output in results_quick/).

    python doe/run.py

Runs are resumable: finished runs (one JSON each) are skipped."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.parallel import resolve    # noqa: E402
from doe import pipeline as P          # noqa: E402
import doe.config as cfg               # noqa: E402


def main():
    quick, workers = cfg.QUICK, resolve(cfg.WORKERS)
    cmds = {"baselines": lambda: P.cmd_baselines(quick),
            "pilot": lambda: P.cmd_pilot(quick, workers),
            "screen": lambda: P.cmd_screen(quick, workers, cfg.ALG),
            "analyze": lambda: P.cmd_analyze(quick, cfg.STAGE),
            "confirm": lambda: P.cmd_confirm(quick, workers, cfg.ALG),
            "select": lambda: P.cmd_select(quick),
            "final": lambda: P.cmd_final(quick, workers, cfg.FINAL_DIR)}
    if cfg.COMMAND == "all":
        for c in ("baselines", "pilot", "screen", "confirm", "select"):
            print(f"\n================ {c}")
            cmds[c]()
    elif cfg.COMMAND in cmds:
        cmds[cfg.COMMAND]()
    else:
        raise SystemExit(f"doe/config.py: unknown COMMAND {cfg.COMMAND!r} (choose from {', '.join(cmds)}, all)")


if __name__ == "__main__":
    main()
