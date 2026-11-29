# ISYE Heuristics Project

Bi-objective scheduling of a thermally constrained two-stage hybrid flow shop (unrelated Stage 1 machines, one
batch chamber, temperature-dependent waiting limits), minimising makespan $C_{\max}$ and maximum tardiness
$T_{\max}$. Two algorithms for the same problem:

- **TJIT-MA** (Project 1), the Thermal Just-In-Time Memetic Algorithm;
- **TJIT-ABAC** (Project 2), the Thermal Just-In-Time Artificial Bee-Ant Colony: a multi-objective bee colony in three
  hives along the Pareto front, with a queen per hive, whose moves are guided by an ant colony's pheromone memory of which
  jobs belong in the same batch.

| Folder | Content |
|---|---|
| [`Project1/`](Project1/README.md) | TJIT-MA: code, instances, design of experiments, official runs and results |
| [`Project2/`](Project2/README.md) | TJIT-ABAC: code, tests, instances, design document, run logs, design of experiments, results |
| `Data/` | the official instances (Excel) and the benchmark PSO, MIP and dispatching-rule results |

## Project 1: TJIT-MA

Start with [`Project1/README.md`](Project1/README.md); how to run the code is in
[`Project1/code/README.md`](Project1/code/README.md), and the full implementation guide is
[`Project1/docs/Algorithm_Guide.pdf`](Project1/docs/Algorithm_Guide.pdf).

## Project 2: TJIT-ABAC

Start with [`Project2/README.md`](Project2/README.md). It explains the folder map, how to run the algorithm (`python code/run.py`
from `Project2/`; the default settings in `code/config.py` run a short demonstration, not the multi-hour official batch) and
how to run the tests (`python -m tests.run_all` from `Project2/code/`, about ten seconds). The design of every component, with
its equations and tuned values, is in [`Project2/docs/Algorithm_Design.md`](Project2/docs/Algorithm_Design.md).

On the 147 official instances (10 seeds, 200,000 evaluations per run) TJIT-ABAC's mean relative hypervolume deficit (RHD,
lower is better) is 5.02 against 16.36 for TJIT-MA (the reference front of each instance is the union of both algorithms'
runs and the PSO benchmark's points). It is better on 103 instances and worse on 19, better on every 100- and 200-job
instance, and level with TJIT-MA on small ones. It is slower per run: 29.6 s against 13.4 s on average (timed on different
machines, so only a rough guide). The tables, figures and run logs are in [`Project2/results/`](Project2/results); the
comparison with TJIT-MA and with the PSO benchmark is in [`Project2/results/comparison/`](Project2/results/comparison), and
the tuning experiment in [`Project2/results/doe/`](Project2/results/doe). The 15-minute talk (slides, one page per click,
speaker notes) is in [`Project2/presentation/`](Project2/presentation).
