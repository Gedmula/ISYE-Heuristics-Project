# Project 1 code — thermally constrained two-stage HFS

Implementation of `../Algorithm_Design.md` (v5). The algorithm in use is **TJIT-MA** (Thermal Just-In-Time Memetic Algorithm), in `tjitma/`. Python 3 with numpy, scipy, matplotlib and openpyxl (Excel instances). Every command below runs from the `Project1/` folder, or from anywhere, since paths are resolved from the files themselves.

## Layout

```
code/
  common/                 shared engine
    paths.py              project locations
    instances.py          generator, diagnostics, fingerprinted JSON I/O   (python -m common.instances)
    excel_instances.py    official Excel instances -> JSON in instances/iise/ (python -m common.excel_instances)
    tjit.py               reference TJIT / ASAP decoder
    evaluator.py          sweep with caches, incremental evaluation, critical path      (5)-(12), (18), (28)
    pareto.py             dominance, archive, hypervolume, crowding, sorting           (29)-(39)
    moves.py              neighbourhood N1-N8, front-directed candidate lists         §5
    tabu.py               tabu memory                                                  (30)-(31)
    stbc.py               construction heuristic + HW-style randomisation              §4
    context.py            evaluation budget, archive, trace, search history
    ls.py                 Pareto tabu search / descent / extreme intensification       (40), (27b-c)
    dispatch.py           SPT, EDD, MWKR, ATC, CR, WINQ baselines (ASAP and TJIT)
    schedule.py           detailed schedule (per job and batch), representative solutions
    plots.py              all shared figures
    runner.py             run-and-report driver used by the algorithm run scripts
    benchmark.py          comparison with the benchmark results in Data/ (tables, figures)
    parallel.py           process pool
  tjitma/                 TJIT-MA (GA family)
    algorithm.py          the algorithm (DEFAULTS = every parameter)
    config.py             run settings: instances, budget, seeds, parameters, switches
    run.py                run + figures
  milp/                   exact Pareto fronts (HiGHS)
    model.py              the MILP (batch-synchronous, ERD order inside cells)
    front.py              epsilon-constraint procedure: the whole front of one instance
    driver.py             per-instance files, figures, comparison with TJIT-MA and the benchmark
    config.py             instances per class, job counts, time limits, warm starts
    run.py                runs the instances in config.py
  doe/
    config.py             factor grids, switch settings, budgets, replications, selection rule
    pipeline.py           stages: baselines, pilot, screen, analyze, confirm, select, final
    figures.py            DOE figures
    run.py                runs the stage set in doe/config.py (COMMAND)
  tests.py                correctness tests
```

## Official instances

`Data/Thermal_Instances/<Loose|Moderate|Tight>/<n>Jobs_Instance<i>_<Scenario>.xlsx` (n = 10, 20, 50, 100, 200; 10 per class) are converted by `python -m common.excel_instances` into `instances/iise/` (same JSON format, same names, plus `manifest.csv` with the diagnostics). Files with empty cells are skipped and listed in `instances/iise/skipped.csv`; currently `20Jobs_Instance8_{Loose,Moderate,Tight}` (empty due date of the last job), so 147 instances are available. `tjitma/config.py` and `doe/config.py` (`FINAL_DIR`) run these instances. Each has `IISE_PER_CLASS = {"loose": k, "moderate": k, "tight": k}`: how many instances to run from each class, `None` = all of the class, `0` = none. The k instances of a class are spread over the job counts (instance 1 of every size first, smallest size first, then instance 2 of every size, ...), so a small k still covers small and large problems.

## Running an algorithm (with figures)

```bash
python code/tjitma/run.py     # TJIT-MA, settings from tjitma/config.py
```

There are no command-line options: edit the algorithm's `config.py` (`INSTANCES`, `BUDGET`, `SEEDS`, `PARAMS`, `USE_TUNED`, `FIGURES`, `WORKERS`, `TAG`) and run.

* **Parameters:** if the DOE has been run and `USE_TUNED = True`, `run.py` uses the configuration the DOE selection rule chose for that algorithm (`results/selection.json`, `best_per_alg`); otherwise it uses `PARAMS`.
* **Parallel runs:** instance x seed runs are spread over `WORKERS` processes (`None` = all logical processors).
* **Existing results (`OVERWRITE`, `TAG`):** results go to `runs/<alg>/<TAG>/`; with `TAG = None` every invocation starts a new date-time folder. With a fixed `TAG`, runs that already have a result there (`seeds/seed<k>.json`, same instance and seed) are handled by `OVERWRITE`: `False` keeps them and runs only the other instances (so you can add instances in batches), `True` runs them again and replaces them. The seed file is written last, so a run that crashed halfway is simply run again. With `OVERWRITE = False`, an existing result made with a different budget, parameters or instance data stops the run before anything is touched (use another `TAG` or `OVERWRITE = True`). `summary.csv` and the `benchmark/` tables always cover every run in the folder made with the current settings, so batches accumulate; with nothing left to run, the script just rebuilds them.
* **Folder layout:** one folder per instance, organised by instance class and size: `runs/<alg>/<TAG>/<Class>/<n>Jobs/<instance>/`, e.g. `runs/tjitma/iise/Tight/50Jobs/50Jobs_Instance3_Tight/`. All seeds of the instance are kept together in its `seeds/` subfolder. Class (Loose, Moderate, Tight) and size come from the instance name, or from the instance file's meta data for generated instances (G1, H_n10_tight, ...). `summary.csv`, `best_seeds.csv` and `benchmark/` stay at the top of `<TAG>/`. Run folders of the earlier layouts (`<instance>_s<seed>/`) are moved into this layout automatically when a run or `replot.py` starts in that folder.
* **Best seed:** the tables and figures of an instance are drawn for its best seed only, once all its seeds are done: the seed with the largest hypervolume, measured in one box for all its seeds (equivalently, the smallest hypervolume deficit against the best front any seed found); ties go to the lower seed. `replot.py` redraws them from the stored results.
* **Output:** each instance folder contains:

| File | Content |
|---|---|
| `seeds/seed<k>.json` | each seed's result: final front, statistics, search history, trace, plans, settings |
| `seeds.csv` | one row per seed: front size, best $C_{\max}$ / $T_{\max}$, hypervolume, RHD against the best front of all seeds, time; `best` marks the seed drawn below |
| `front.csv` | the best seed's Pareto front |
| `figures/front.png` | final Pareto front vs the initial STBC front and the dispatching rules; the extremes and the knee are labelled |
| `figures/convergence.png` | archive hypervolume vs evaluations |
| `figures/front_evolution.png` | the archive front at successive checkpoints |
| `figures/search_history.png` | population snapshots in objective space, rank-1 and archive size per generation, immigrations |
| `solutions/{min_Cmax,knee,min_Tmax}_gantt.png` | Stage 1 machines + chamber; jobs coloured by batch, dashed thermal waits, tardy batches outlined |
| `solutions/*_thermal.png` | wait vs window $W_j^{\max}$ per job, and chamber-entry temperature vs $T_{\min}$ |
| `solutions/*_batches.png` | capacity used, $P_k$ and lateness per batch |
| `solutions/*_assignment.csv` | job → machine, batch, $S_1$, $C_1$, wait, entry temperature, batch start, completion, tardiness |
| `figures/benchmark.png` | official instances: our front against the benchmark's points and best front, and the improvement of the weighted objective per weight |
| `summary.csv` | one row per instance and seed (in `runs/<alg>/<TAG>/`) |
| `best_seeds.csv` | one row per instance: its best seed, that seed's front size, best $C_{\max}$ / $T_{\max}$ and RHD, and the mean RHD of all seeds (in `runs/<alg>/<TAG>/`) |

## Running the DOE (§10)

```bash
python code/doe/run.py        # runs COMMAND from doe/config.py
```

Set in `doe/config.py`:

| Setting | Values |
|---|---|
| `COMMAND` | `all` (baselines -> pilot -> screen -> confirm -> select), `final` (frozen winner on `FINAL_DIR`), `analyze` (re-make tables and figures of `STAGE`), or one stage: `baselines`, `pilot`, `screen`, `confirm`, `select` |
| `ALG` | `tjitma` (screen and confirm) |
| `QUICK` | `True` for a smoke test in seconds (`results_quick/`) |
| `WORKERS` | parallel runs (`None` = all logical processors) |

**Tables** (`results/tables/`) — CSV files:

| Stage | Tables |
|---|---|
| pilot | pilot runs and summary |
| screen | per-run metrics; per-configuration summary; blocked ANOVA |
| confirm | per-run metrics; ranking |
| final | per-run metrics with post-hoc $Z_\alpha$, best $C_{\max}$/$T_{\max}$ and %HV improvement; per-instance summary |

`results/selection.json` holds the frozen method.

**Figures** (`results/figures/`):

| Stage | Figures |
|---|---|
| pilot | `pilot_Lc.png` |
| screen | `screen_<alg>_main_effects.png`, `_interactions.png`, `_top_configs.png`, `_by_instance.png` |
| confirm | `confirm_boxplot.png`, `confirm_switch_ablation.png` (tabu on/off), `confirm_tradeoff.png` (quality vs time), `confirm_convergence.png` (anytime RHD), `confirm_fronts.png` (best fronts of both algorithms per instance) |
| final | `final_fronts.png`, `final_rhd_by_instance.png`, and `final_solutions/<instance>/` (front, Gantt, thermal, batches and assignment CSV of the best run) |

Runs are resumable: each finished run is one JSON file in `results/<stage>/<alg>/` and is skipped next time. Measured speed is about 0.03–0.08 ms per evaluation, so the full `all` pipeline takes about 2–3 CPU-hours.

## Comparison with the benchmark results

With `BENCHMARK = True` (default, in `tjitma/config.py`) every run on the official instances is compared with the established results of the reference weighted-sum PSO (5 weights x 5 replications, the same 200,000 evaluations in total as one of our runs) in two workbooks: `Data/Results_Hybrid_Thermal_Summary_FINAL_CLEAN.xlsx` (best solution, feasibility and run time of every weight run; used for the weighted read-out, the feasible share and run time) and `Data/Results_Hybrid_Thermal_Pareto_FINAL_CLEAN.xlsx` (all points of the final repository of every feasible weight run; used for the fronts, RHD and coverage). The dispatching-rule workbook and the MIP comparison in `Data/` are not part of the benchmark. Output in `runs/<alg>/<TAG>/benchmark/` and a summary on the console:

| File | Content |
|---|---|
| `by_run.csv` | per run: relative hypervolume deficit (RHD) of ours and of the benchmark, coverage both ways, whether our front dominates every benchmark point, $Z_\alpha$ of both and our improvement per weight, feasibility check of all our plans, run time of ours and of the benchmark, share of the benchmark's weight runs that ended feasible |
| `by_class.csv` | the same averaged per job count x thermal level, per job count, per thermal level and overall |
| `rhd_by_class.png` | mean RHD, ours vs benchmark, per class |
| `gain_by_alpha.png` | distribution of the improvement of $Z_\alpha = \alpha C_{\max} + (1-\alpha) T_{\max}$ over the benchmark per weight |
| `fronts_overview.png` | our front against the benchmark's points, one instance per class |

* **Weighted read-out:** benchmark value = mean over its replications of the best point of its own weight run; ours = best point of our single front for that weight. Improvement = 100 (benchmark - ours) / benchmark, positive when we are better. No reference front is involved.
* **RHD:** against the best known front of the instance (non-dominated union of our runs and all benchmark points), one common normalisation box. The benchmark front of a replication is the non-dominated union of the repositories of its 5 weight runs. Comparable between ours and the benchmark within one invocation only, because our own points are part of the best known front.
* **Run time:** ours per run; the benchmark's = mean over replications of the summed time of its 5 weight runs. Measured on different machines, so indicative only.
* **Not compared (listed on the console):** instances without benchmark data (the workbooks hold no 200-job results, nor any non-official instance) and the 12 instances where the benchmark found no feasible solution (the ten 100-job Tight instances, `50Jobs_Instance1_Tight`, `50Jobs_Instance6_Tight`); for the latter we report that our plans are feasible.
* Needs `openpyxl`; `BENCHMARK = False` switches it off.

### Front-quality metrics: `compare.py`

`python compare.py` compares the methods' fronts on the official instances with the usual multi-objective metrics (`common/metrics.py`, Algorithm_Design.md Eqs. 46–50): NNDS, MID (mean ideal distance), Spacing, MS (maximum spread), hypervolume, RHD and Rec (share of the reference front's points recovered). The methods are TJIT-MA (every seed in `runs/tjitma/iise/`), the PSO (one run = one replication: the union of its 5 weight runs) and, when `ABAC_RUNS` points to a TJIT-ABAC `runs.jsonl`, TJIT-ABAC. Settings are at the top of the script.

* Per instance, every front is measured against one context: the reference front (non-dominated union of all methods' points), its ideal point, and a nadir over all fronts. MID, Spacing and MS are given in objective units, as in the usual comparison tables (comparable within an instance), and normalised by the instance's box (`_norm`, comparable across sizes). Adding a method moves the reference front, and with it RHD, Rec and MID.
* SNS (the SD of the points' distances to the ideal point) is left out: it has no fixed better direction (a scattered, poorly converged front scores high, a wide front curving round the ideal point scores low) and says little on fronts of 2–3 points; MS covers the front's extent.
* Spacing is 0 by construction for a front of 1–2 points, which would reward tiny fronts. Such fronts are left out of the Spacing means and tests, and printed as `0.0000*`.
* A method's value on an instance is the mean over its runs. The tests compare methods on the instances all of them have data for (105 with the PSO: it has no 200-job results and no feasible front on 12 instances).

Output in `runs/comparison/iise/`: `instances/<Class>/<n>Jobs/<instance>.csv` (one table per instance: one row per metric, one column per method and the reference front, the goal and the best method), `by_run.csv`, `by_instance.csv` (mean and SD over the runs), `by_class.csv`, `tests.csv` (per size and overall: instances won/tied/lost and a Wilcoxon signed-rank test per metric, Holm-adjusted), `summary.md` and `fig_metrics_by_size.png`.

## Exact Pareto fronts (MILP)

```bash
python code/milp/run.py       # settings from milp/config.py
```

Solves the MILP of `milp/model.py` with HiGHS (`pip install highspy`) and traces the whole Pareto front by the epsilon-constraint method: minimise $C_{\max}$ subject to $T_{\max} \le \varepsilon$, then minimise $T_{\max}$ with that $C_{\max}$ fixed as a bound (so the point is not weakly dominated), set $\varepsilon = T_{\max} - $ `STEP`, and repeat until no solution is left. Each point is re-evaluated with the TJIT decoder. A front is **proven exact** when every solve ended optimal and the loop ended by infeasibility; when `TIME_LIMIT` (seconds per instance, for the whole front) stops it, the points found so far are kept and marked unproven.

* **Instances:** `IISE_PER_CLASS` as for the algorithms (k per class, `None` = all, 0 = none), drawn from the job counts in `SIZES` (default `[10]`; the model has $n^2 m$ binaries, so 20 jobs are hard and 50 or more out of reach).
* **Warm starts** (`WARM_START`): every solve starts from the best known plan within its bounds, from the TJIT-MA archive of the instance (`TJITMA_RUNS`) and the MILP points already found.
* **Parallel:** `WORKERS` instances at once, `THREADS` HiGHS threads each.
* **`TAG`, `OVERWRITE`:** as for the algorithms; solved instances are kept unless `OVERWRITE = True`.

Outputs in `runs/milp/<TAG>/<Class>/<n>Jobs/<instance>/`: `result.json` (front, every point with its plan, every solve with status, time and bound), `front.csv`, `figures/front.png` (MILP front against the TJIT-MA front and the benchmark) and `solutions/` (Gantt, thermal and batch figures of the min-$C_{\max}$, knee and min-$T_{\max}$ points). `summary.csv` lists per instance: points, proven, time, how many MILP points TJIT-MA's front reaches, the hypervolume deficit (RHD) of the MILP, TJIT-MA and benchmark fronts against the best known front, and how far the best weighted value $Z_\alpha$ of TJIT-MA and of the benchmark is above the MILP's for each $\alpha$.

Tested against a brute-force enumeration of every batch plan on 5-job instances: identical fronts, including a fractional point.

## Budget accounting

* **Charged:** every exact evaluation of a new candidate counts toward the budget, including tabu-rejected candidates, since their objectives are needed for the aspiration test.
* **Not charged:** rebuilding the caches of an accepted plan, and the timing simulation inside the construction heuristic.
