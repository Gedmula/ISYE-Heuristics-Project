# TJIT-ABAC: Thermal Just-In-Time Artificial Bee–Ant Colony

Project 2 of ISYE 577 (graduate metaheuristics). **TJIT-ABAC** approximates the Pareto front of makespan C<sub>max</sub>
and maximum tardiness T<sub>max</sub> for the two-stage hybrid flow shop with unrelated parallel machines at Stage 1, a
capacitated batch chamber at Stage 2 and temperature-dependent waiting limits between the stages (the PCB burn-in problem
of Project 1).

It is a multi-objective **artificial bee colony** whose search is guided by an **ant colony's learned memory**:

- **Bees (the search engine):** food sources are batch plans timed exactly by the Thermal Just-In-Time (TJIT) decoder.
  The colony is split into three hives that follow the current front (C<sub>max</sub> end, knee, T<sub>max</sub> end).
  Each hive has a queen (the archive point with the largest hypervolume contribution in its region) that employed bees
  copy batch blocks from. Bees pick moves from a front-directed candidate list of critical-path moves; hive filters,
  repairs, mating flights, directed scouts and a seen-plan memory complete it.
- **Ants (the learning):** each hive keeps a co-batching memory, a MAX–MIN pheromone over job pairs and start-time
  buckets. It learns from the archive points of the hive's region and from every move the bees accept.
- **The coupling:** the C<sub>max</sub>-end hive **repacks** a window of batches around the most wasteful batch on the
  makespan's critical path. An ant guided by the hive's memory rebuilds the window, so the jobs can be packed into
  fewer, fuller batches, a move no single-job bee move can make.

Every plan the colony evaluates is feasible by construction, and every returned plan is verified independently.

## The problem in two sentences

Printed-circuit boards are first processed on unrelated parallel machines (Stage 1) and then baked together in batches in
one chamber of limited capacity (Stage 2); a board cools while it waits between the stages, so each board has a maximum
waiting time that depends on its cooling rate. The task is to form and sequence the batches so that makespan and maximum
tardiness are both small, which gives a Pareto front rather than one schedule.

## Folder map

```
Project2/
  README.md               this file
  requirements.txt        numpy (required); openpyxl, scipy, matplotlib (optional)
  code/
    run.py                batch runs; every setting is a constant in config.py
    config.py             which instances, seeds, budget, workers, output folder
    abac/                 the algorithm (colony.py is the main loop; config.py holds every parameter)
    tests/                tests and the regression fixture (reference_runs.json); run_all.py runs them
    doe_ext/              the extension of the designed experiment (stages 6 and 7)
  instances/
    official/             147 instances as json (official/json/); the Excel sources are in Loose/, Moderate/, Tight/
    tuning/               the 12 instances of the designed experiment
    tuning_ext/           4 extra tuning instances of the extension (made by code/doe_ext/make_instances.py)
  docs/
    Algorithm_Design.md                every component, equation and tuned value (links to the code)
  results/
    limit2n/              the official batch: run log (runs.jsonl, every run's front and plans), summary tables, figures
    comparison/           TJIT-ABAC against TJIT-MA and against the PSO benchmark: summary.md, tables per class,
                          instance and run, figures (also one per instance)
    doe/                  the five-stage designed experiment: design tables, fitted models, response surfaces, notes
    doe_ext/              the batch at the DOE-extension setting: run log (runs.jsonl) and vs_limit2n/ (its comparison)
    doe_ext_extend/       stage 6 of the DOE extension: run log, effects, response surfaces, desirability
  presentation/           the 15-minute talk (see below)
```

## Install

Python 3.10 or newer and numpy:

```bash
pip install -r requirements.txt
```

`openpyxl` is needed only to convert the Excel instances again (`python -m abac.excel`, run from `code/`); the 147 json
files used by every script are already in `instances/official/json/`. `scipy` and `matplotlib` are needed only by the
analysis scripts of `code/doe_ext/`. The code was developed and checked with Python 3.13.

## Run it

```bash
python code/run.py
```

All settings are constants in [`code/config.py`](code/config.py); the script takes no command-line arguments.

- `MODE = "demo"` (the default) runs six 10-job instances with 3 seeds at the full budget of 200,000 evaluations;
  it takes a few minutes with 4 workers. `MODE = "official"` is the official batch: all 147 official
  instances, 10 seeds, 200,000 evaluations (1,470 runs of 20 to 50 seconds each, so several hours on a few workers).
  `MODE = "tuning"` runs the 12 tuning instances.
- `PER_CLASS` and `SIZES` choose instances (for example `SIZES = [200]` for the 200-job instances only), `SEEDS`
  and `BUDGET` set the seeds and the evaluations per run, `WORKERS` the number of runs at once (each run is a fresh process
  of about 300 MB for 200 jobs), `PARAMS` changes algorithm parameters for an experiment (empty = the tuned settings),
  `TAG` names the output folder.
- Output: `runs/<TAG>/<Class>/<n>Jobs/<instance>/<instance>_s<seed>/` with `result.json` and `front.csv` (the Pareto front)
  per run, `runs/<TAG>/summary.csv` with one row per run, and `runs/<TAG>/runs.jsonl`, one line per run with its plans.
  Runs already in the folder are skipped, so a stopped batch continues where it left off.

From Python (in `code/`):

```python
from abac import run_abac, ABACParams, load_instance
inst = load_instance("../instances/official/json/100Jobs_Instance1_Tight.json")
result = run_abac(inst, ABACParams(seed=1))          # the tuned settings, 200,000 evaluations
print(result["front"], result["seconds"])
```

Every parameter, with its tuned value as the default, is in [`code/abac/config.py`](code/abac/config.py) (`ABACParams`).

## Tests

```bash
cd code
python -m tests.run_all
```

Fourteen tests, about ten seconds, no pytest needed. They check the TJIT decoder (worked example, incremental against
full evaluation, waiting limits), the exactness of the pruning rules (brute force), and the algorithm as a whole:
feasible, deterministic and exact to the budget, MAX–MIN bounds of the memory, the exact ant rebuild, the size-dependent
abandonment limit and the parameter checks. One test is a regression: the frozen settings reproduce the stored reference
runs in `code/tests/reference_runs.json` exactly (fronts, plans, evaluation and cycle counts).

## Results (147 official instances × 10 seeds, 200,000 evaluations)

Source: `results/limit2n/` (the official batch with the abandonment-limit rule; tables in `analysis.md`, `by_class.csv`,
`per_instance.csv`, `paired.csv`, and every run's RHD in `metrics.csv`). The other columns are earlier runs of the project on
the same instances and seeds: TJIT-ABAC with the fixed limit of 40, the untuned hybrid (the colony TJIT-ABAC grew out of) and
TJIT-MA (the memetic algorithm of Project 1). Their code is not part of this folder; their results are in the same tables.
RHD is the relative hypervolume deficit against one best-known front per instance, here the union of the runs of these four
arms; lower is better. Times: the TJIT-ABAC batch ran on another machine (24 workers), the others on one machine (6 workers),
so times are not compared across the two groups.

| Jobs | TJIT-ABAC RHD / s | TJIT-ABAC (limit 40) | TJIT hybrid (untuned) | TJIT-MA |
|---|---|---|---|---|
| 10 | **0.41 / 21.0** | 0.78 / 21.0 | 0.81 / 27.2 | 1.17 / 6.6 |
| 20 | 3.92 / 19.8 | 4.03 / 19.3 | **3.80 / 29.9** | 4.30 / 7.5 |
| 50 | **8.34 / 24.6** | 9.31 / 25.7 | 9.56 / 42.3 | 12.54 / 10.2 |
| 100 | **14.35 / 32.6** | 16.53 / 36.6 | 19.87 / 66.3 | 33.47 / 15.4 |
| 200 | **10.71 / 49.1** | 18.95 / 60.1 | 28.78 / 116.6 | 49.32 / 26.7 |
| **All** | **7.62 / 29.6** | 10.04 / 32.8 | 12.74 / 57.0 | 20.48 / 13.4 |

- **The limit rule** (instance means, paired): -2.42 RHD points against the fixed limit over all instances
  (95 % CI -3.17 to -1.72; Wilcoxon p = 6.9e-09; better on 85 instances, worse on
  35, equal on 27). It acts from 100 jobs up: -2.18 at 100 jobs (p = 0.0099) and
  -8.24 at 200 jobs (better on 29 of 30); -0.97 at 50 jobs (p = 0.047); no
  significant change at 10 and 20 jobs (p = 0.17 and 0.74), where the limit is still 40. In a same-machine sample
  the rule took 0.85–1.03 times the run time of the fixed limit (0.85 at 200 jobs).
- **Against TJIT-MA:** -12.86 points over all instances (95 % CI -15.54 to -10.31), and better on every
  100- and 200-job instance (30 of 30 and 30 of 30). TJIT-MA is faster per run (13.4 s
  against 29.6 s, about 2.2 times; the two were timed on different machines, so this is a rough guide).
- **Against the untuned hybrid:** -5.12 points (better at 50 jobs and up, level below).

### TJIT-ABAC against TJIT-MA, and against the PSO benchmark

`results/comparison/abac_vs_tjit_ma/` (summary in `summary.md`) compares the two algorithms alone: the reference front of each
instance is the non-dominated union of every run of the two algorithms and the PSO benchmark's points. Mean RHD over the 147
instances is **5.02 for TJIT-ABAC against 16.36 for TJIT-MA**. By size (TJIT-ABAC against TJIT-MA): 0.32 and 0.44 at 10 jobs,
2.33 and 2.47 at 20, 4.68 and 6.92 at 50, 7.19 and 20.89 at 100, 10.33 and 49.71 at 200. The paired difference over the
instances is −11.34 points (95 % interval ±2.72): TJIT-ABAC is better on 103 instances and worse on 19 (Wilcoxon p = 3·10⁻¹⁶),
and better on every 100- and 200-job instance. `results/comparison/abac_vs_pso/` measures TJIT-ABAC against the PSO benchmark
alone (`summary.md` there), where 99 % of TJIT-ABAC's runs weakly dominate the PSO's best front.

RHD depends on the reference front it is measured against, so the values of the tables above (reference: the four batches of
`results/limit2n/`) and of `results/comparison/` (reference: TJIT-ABAC, TJIT-MA and the PSO) differ; compare algorithms within
one table.

## How it was tuned

The settings are the preset of the development hybrid (the colony TJIT-ABAC grew out of), with eleven values retuned by a
five-stage designed experiment. Its tables and figures (design, screening effects, fitted models, response surfaces,
verification, confirmation) are in `results/doe/`, with the notes `results/doe/doe_notes.md`; the run code of those five
stages is not part of this submission. The extension of the experiment is in `code/doe_ext/` and `results/doe_ext_extend/`:
1. a definitive screening design over 18 factors;
2. a face-centred central composite response surface over the active factors;
3. a grid search of the fitted surfaces for the fastest settings predicted to match the previous best on every instance;
4. verification of three candidates on new seeds at 60/80/100 % of the budget;
5. confirmation on 10 new seeds at 200,000 evaluations.

The frozen choice and the values it replaced:

| Parameter | Tuned | Before | | Parameter | Tuned | Before |
|---|---|---|---|---|---|---|
| SN (food sources) | **15** | 24 | | eps_r (random-move share) | **0.25** | 0.15 |
| onlooker_ratio | **0.5** | 1.0 | | p_rand (random scouts) | **0.1** | 0.2 |
| Lc (candidates per bee) | **4** | 6 | | c_extra (targeted C-moves) | **0.15** | 0.3 |
| employed_best_of | **3** | 1 | | p_repack | **0.2** | 0.4 |
| limit_trials | **40** | 20 | | rp_hi (largest repack share) | **0.6** | 0.45 |
| mem_rho (evaporation) | **0.3** | 0.2 | | | | |

All parameters are in [`code/abac/config.py`](code/abac/config.py) (`ABACParams`); the defaults are the tuned values.
The design instances are in `instances/tuning/`, disjoint from the official set.

**Abandonment limit rule (added after the experiment).** The designed experiment fixed `limit_trials` at 40 for every size.
At 200 jobs a bee improves its source on only about 2 % of its trials, so a source was scouted (10-30 % of its jobs
destroyed and rebuilt) about 600 times per run, which undid the colony's progress. The limit is now
`max(limit_trials, ceil(limit_factor * n))` with `limit_factor = 2.0`: 40 up to 20 jobs (unchanged), 100 at 50, 200 at 100
and 400 at 200 jobs. In a check on seeds 1-3 it was better from 100 jobs up (200 jobs, Moderate and Tight: 17.8 → 8.0-8.4
RHD). `limit_factor = 0` restores the fixed limit. The results above are the full batch with the rule (`results/limit2n/`).

**DOE extension (stages 6 and 7).** Several tuned values ended on the boundary of the region the experiment explored, so
`code/doe_ext/` extends it: stage 6 is a definitive screening design of 10 factors centred on the tuned setting, with levels
that go past every old boundary (25 design points; the centre, the tuned setting itself, with 9 seeds), at the official
budget, on the 12 tuning instances plus four new ones (`instances/tuning_ext/`). Stage 7 confirms the recommended
candidates against the tuned setting on new seeds. Settings are in `code/doe_ext/config.py`; from `code/`:

```bash
python doe_ext/make_instances.py   # once: the four extra tuning instances (already in instances/tuning_ext/)
python doe_ext/run.py              # stage 6: about 1,300 runs; writes results/doe_ext_extend/runs.jsonl
python doe_ext/analyze.py          # effects, curvature, every point against the tuned setting, recommendation
python doe_ext/surface.py          # interactions, response surfaces, quality-time desirability
```

The run log of stage 6 is `results/doe_ext_extend/runs.jsonl`, so `analyze.py` works on the included data; `surface.py`
works from `results/doe_ext_extend/metrics.csv` and re-creates `results/doe_ext_extend/surface/`.

Outcome: the balanced desirability optimum of stage 6 (`DOE_EXT` in `code/config.py`) was run on the official instances and was
not better than the tuned setting: RHD +0.14 points (95 % CI −0.45 to 0.75), 17 % slower (`results/doe_ext/vs_limit2n/summary.md`).
The frozen defaults and the official batch stand.

## Presentation

The 15-minute talk is in `presentation/`:

- `TJIT-ABAC_Presentation_15min.pptx`: 22 slides with animations, including a 91-second animation of a complete run on a
  10-job instance (`10Jobs_Instance6_Moderate`, seed 4102, 200,000 evaluations), with the learned repacks and the pheromone
  memory shown as they happen. Play it in PowerPoint (the video is embedded; click it to play).
- `TJIT-ABAC_Presentation_15min_sequential.pdf`: the same slides as one page per click, as the overlays of a beamer deck.
- `TJIT-ABAC_Presentation_15min_Notes.docx`: what to say on each slide and what each click brings up.

The talk goes from the problem and the idea (the cast of the colony, one cycle) through each role with its equation (hives and
queens, employed bee, onlooker bee, scout bee, pheromone memory, the ant) to a complete run, the tuning and the results.

## Notes on the documents

- `docs/Algorithm_Design.md` follows the code; its links point into `code/abac/`.
- `instances/official/` holds 150 Excel files and 147 json files: the three 20-job `Instance8` files (one per class) have an
  empty due-date cell and are skipped by the converter, which reports them. The json files are what every run uses;
  `python -m abac.excel` (from `code/`, needs openpyxl) re-creates them identically.
