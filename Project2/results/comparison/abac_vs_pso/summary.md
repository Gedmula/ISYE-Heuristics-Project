# Comparison: abac_vs_pso

Run sets: TJIT-ABAC (limit2n); 147 instances with 10 seeds of every algorithm.  RHD on one best-known front per instance (every run of these algorithms and the PSO's points); lower is better.  Paired differences are TJIT-ABAC minus the other (negative = TJIT-ABAC better); p = Wilcoxon signed-rank.

## Mean RHD by class

| Jobs | Scenario | Instances | TJIT-ABAC | PSO best |
|---|---|---|---|---|
| 10 | Loose | 10 | 0.50 | 42.21 |
| 10 | Moderate | 10 | 0.45 | 44.28 |
| 10 | Tight | 10 | 0.00 | 35.83 |
| 10 | all | 30 | 0.32 | 40.77 |
| 20 | Loose | 9 | 1.28 | 16.03 |
| 20 | Moderate | 9 | 2.27 | 31.85 |
| 20 | Tight | 9 | 3.07 | 75.58 |
| 20 | all | 27 | 2.21 | 41.15 |
| 50 | Loose | 10 | 5.29 | 73.27 |
| 50 | Moderate | 10 | 4.06 | 84.59 |
| 50 | Tight | 10 | 5.20 | 96.59 |
| 50 | all | 30 | 4.85 | 83.98 |
| 100 | Loose | 10 | 5.54 | 88.11 |
| 100 | Moderate | 10 | 4.66 | 98.30 |
| 100 | Tight | 10 | 21.87 | – |
| 100 | all | 30 | 10.69 | 93.21 |
| 200 | Loose | 10 | 26.97 | – |
| 200 | Moderate | 10 | 21.75 | – |
| 200 | Tight | 10 | 20.69 | – |
| 200 | all | 30 | 23.14 | – |
| all | Loose | 49 | 8.05 | 55.90 |
| all | Moderate | 49 | 6.73 | 65.60 |
| all | Tight | 49 | 10.31 | 67.08 |
| all | all | 147 | 8.36 | 62.38 |

## TJIT-ABAC against PSO

| Jobs | Scenario | Per instance: diff (95 % CI) | worse / better instances | p |
|---|---|---|---|---|
| 10 | Loose | -41.71 (±25.00) | 0/7 | 0.0156 |
| 10 | Moderate | -43.83 (±23.11) | 0/8 | 0.00781 |
| 10 | Tight | -35.83 (±24.08) | 0/7 | 0.0156 |
| 10 | all | -40.46 (±13.47) | 0/22 | 3.98e-05 |
| 20 | Loose | -14.75 (±11.13) | 0/8 | 0.00781 |
| 20 | Moderate | -29.58 (±19.96) | 1/7 | 0.0156 |
| 20 | Tight | -72.51 (±18.60) | 0/9 | 0.00391 |
| 20 | all | -38.94 (±13.33) | 1/24 | 1.19e-07 |
| 50 | Loose | -67.98 (±5.81) | 0/10 | 0.00195 |
| 50 | Moderate | -80.53 (±7.52) | 0/10 | 0.00195 |
| 50 | Tight | -94.12 (±2.59) | 0/8 | 0.00781 |
| 50 | all | -79.93 (±5.17) | 0/28 | 7.45e-09 |
| 100 | Loose | -82.57 (±4.82) | 0/10 | 0.00195 |
| 100 | Moderate | -93.64 (±1.02) | 0/10 | 0.00195 |
| 100 | all | -88.11 (±3.45) | 0/20 | 1.91e-06 |
| all | Loose | -52.70 (±10.65) | 0/35 | 2.48e-07 |
| all | Moderate | -62.72 (±11.10) | 1/35 | 5.82e-11 |
| all | Tight | -65.33 (±14.03) | 0/24 | 1.19e-07 |
| all | all | -59.67 (±6.77) | 1/94 | 2.69e-17 |

## Best values against the PSO's best result (instances with PSO results, all classes)

| Algorithm | Best Cmax vs PSO (%) | Best Tmax vs PSO (%) | Cmax better / same / worse | Tmax better / same / worse | Runs dominating the PSO's best front |
|---|---|---|---|---|---|
| TJIT-ABAC | +3.64 | +11.85 | 740/306/4 | 822/228/0 | 99 % |

## Time and front size (all instances)

| Algorithm | Mean seconds per run | Mean front size |
|---|---|---|
| TJIT-ABAC | 29.6 | 3.38 |

The batches ran on different occasions and machines: compare times only as a rough guide.
Figures: figures/ (rhd_by_class, rhd_distribution, best_values_vs_pso, dominates_pso_best, runtime_by_size, convergence_by_size, instances/).
