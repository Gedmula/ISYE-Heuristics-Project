# Comparison: abac_vs_tjit_ma

Run sets: TJIT-ABAC (limit2n), TJIT-MA (official); 147 instances with 10 seeds of every algorithm.  RHD on one best-known front per instance (every run of these algorithms and the PSO's points); lower is better.  Paired differences are TJIT-ABAC minus the other (negative = TJIT-ABAC better); p = Wilcoxon signed-rank.

## Mean RHD by class

| Jobs | Scenario | Instances | TJIT-ABAC | TJIT-MA | PSO best |
|---|---|---|---|---|---|
| 10 | Loose | 10 | 0.50 | 0.66 | 42.21 |
| 10 | Moderate | 10 | 0.45 | 0.44 | 44.28 |
| 10 | Tight | 10 | 0.00 | 0.22 | 35.84 |
| 10 | all | 30 | 0.32 | 0.44 | 40.78 |
| 20 | Loose | 9 | 1.27 | 1.89 | 14.94 |
| 20 | Moderate | 9 | 2.49 | 2.07 | 31.17 |
| 20 | Tight | 9 | 3.24 | 3.45 | 70.29 |
| 20 | all | 27 | 2.33 | 2.47 | 38.80 |
| 50 | Loose | 10 | 5.02 | 6.84 | 70.94 |
| 50 | Moderate | 10 | 4.47 | 5.92 | 84.52 |
| 50 | Tight | 10 | 4.55 | 7.99 | 96.52 |
| 50 | all | 30 | 4.68 | 6.92 | 83.10 |
| 100 | Loose | 10 | 5.74 | 9.58 | 87.36 |
| 100 | Moderate | 10 | 4.66 | 11.37 | 98.26 |
| 100 | Tight | 10 | 11.16 | 41.71 | – |
| 100 | all | 30 | 7.19 | 20.89 | 92.81 |
| 200 | Loose | 10 | 13.62 | 45.32 | – |
| 200 | Moderate | 10 | 9.04 | 49.08 | – |
| 200 | Tight | 10 | 8.33 | 54.73 | – |
| 200 | all | 30 | 10.33 | 49.71 | – |
| all | Loose | 49 | 5.31 | 13.08 | 54.86 |
| all | Moderate | 49 | 4.26 | 14.01 | 65.41 |
| all | Tight | 49 | 5.50 | 21.99 | 65.30 |
| all | all | 147 | 5.02 | 16.36 | 61.47 |

## TJIT-ABAC against TJIT-MA

| Jobs | Scenario | Per instance: diff (95 % CI) | worse / better instances | p | Per run: diff (95 % CI) | worse / better runs | p |
|---|---|---|---|---|---|---|---|
| 10 | Loose | -0.16 (±0.18) | 0/3 | – | -0.16 (±1.16) | 4/11 | 0.195 |
| 10 | Moderate | +0.01 (±1.20) | 2/2 | – | +0.01 (±0.91) | 13/11 | 0.213 |
| 10 | Tight | -0.22 (±0.43) | 0/3 | – | -0.22 (±0.19) | 0/30 | 1.38e-06 |
| 10 | all | -0.12 (±0.42) | 2/8 | 0.105 | -0.12 (±0.49) | 17/52 | 1.02e-05 |
| 20 | Loose | -0.62 (±1.31) | 3/4 | 0.578 | -0.62 (±0.75) | 15/22 | 0.222 |
| 20 | Moderate | +0.43 (±1.04) | 6/2 | 0.461 | +0.43 (±0.69) | 29/21 | 0.181 |
| 20 | Tight | -0.21 (±0.59) | 2/5 | 0.375 | -0.21 (±0.79) | 29/31 | 0.581 |
| 20 | all | -0.13 (±0.59) | 11/11 | 1 | -0.13 (±0.43) | 73/74 | 0.837 |
| 50 | Loose | -1.82 (±1.71) | 3/7 | 0.084 | -1.82 (±1.37) | 44/50 | 0.0306 |
| 50 | Moderate | -1.46 (±1.25) | 2/8 | 0.0488 | -1.46 (±1.38) | 42/53 | 0.0427 |
| 50 | Tight | -3.44 (±2.97) | 1/9 | 0.00977 | -3.44 (±1.76) | 31/69 | 5.57e-06 |
| 50 | all | -2.24 (±1.21) | 6/24 | 0.000137 | -2.24 (±0.88) | 117/172 | 7.37e-07 |
| 100 | Loose | -3.84 (±2.16) | 0/10 | 0.00195 | -3.84 (±1.19) | 23/77 | 1.61e-08 |
| 100 | Moderate | -6.71 (±1.87) | 0/10 | 0.00195 | -6.71 (±0.95) | 5/95 | 3.24e-17 |
| 100 | Tight | -30.56 (±3.73) | 0/10 | 0.00195 | -30.56 (±2.71) | 1/99 | 4.02e-18 |
| 100 | all | -13.70 (±4.61) | 0/30 | 1.86e-09 | -13.70 (±1.71) | 29/271 | 2.47e-43 |
| 200 | Loose | -31.70 (±5.96) | 0/10 | 0.00195 | -31.70 (±3.06) | 2/98 | 4.53e-18 |
| 200 | Moderate | -40.04 (±3.18) | 0/10 | 0.00195 | -40.04 (±2.09) | 0/100 | 3.9e-18 |
| 200 | Tight | -46.40 (±4.10) | 0/10 | 0.00195 | -46.40 (±2.16) | 0/100 | 3.9e-18 |
| 200 | all | -39.38 (±3.35) | 0/30 | 1.86e-09 | -39.38 (±1.58) | 2/298 | 6.4e-51 |
| all | Loose | -7.77 (±3.69) | 6/34 | 2.28e-07 | -7.77 (±1.33) | 88/258 | 2.65e-29 |
| all | Moderate | -9.76 (±4.47) | 10/32 | 2.71e-06 | -9.76 (±1.50) | 89/280 | 2.02e-35 |
| all | Tight | -16.49 (±5.51) | 3/37 | 1.39e-09 | -16.49 (±1.86) | 61/329 | 1.89e-47 |
| all | all | -11.34 (±2.72) | 19/103 | 3.03e-16 | -11.34 (±0.93) | 238/867 | 1.19e-108 |

## TJIT-ABAC against PSO

| Jobs | Scenario | Per instance: diff (95 % CI) | worse / better instances | p |
|---|---|---|---|---|
| 10 | Loose | -41.71 (±25.00) | 0/7 | 0.0156 |
| 10 | Moderate | -43.83 (±23.11) | 0/8 | 0.00781 |
| 10 | Tight | -35.84 (±24.08) | 0/7 | 0.0156 |
| 10 | all | -40.46 (±13.47) | 0/22 | 3.98e-05 |
| 20 | Loose | -13.67 (±9.37) | 0/8 | 0.00781 |
| 20 | Moderate | -28.68 (±19.39) | 1/7 | 0.0156 |
| 20 | Tight | -67.05 (±21.34) | 0/9 | 0.00391 |
| 20 | all | -36.47 (±13.00) | 1/24 | 1.19e-07 |
| 50 | Loose | -65.91 (±6.51) | 0/10 | 0.00195 |
| 50 | Moderate | -80.06 (±7.34) | 0/10 | 0.00195 |
| 50 | Tight | -94.02 (±2.59) | 0/8 | 0.00781 |
| 50 | all | -79.00 (±5.47) | 0/28 | 7.45e-09 |
| 100 | Loose | -81.62 (±4.89) | 0/10 | 0.00195 |
| 100 | Moderate | -93.60 (±1.04) | 0/10 | 0.00195 |
| 100 | all | -87.61 (±3.63) | 0/20 | 1.91e-06 |
| all | Loose | -51.68 (±10.54) | 0/35 | 2.48e-07 |
| all | Moderate | -62.38 (±11.08) | 1/35 | 5.82e-11 |
| all | Tight | -63.48 (±14.31) | 0/24 | 1.19e-07 |
| all | all | -58.69 (±6.78) | 1/94 | 2.69e-17 |

## Best values against the PSO's best result (instances with PSO results, all classes)

| Algorithm | Best Cmax vs PSO (%) | Best Tmax vs PSO (%) | Cmax better / same / worse | Tmax better / same / worse | Runs dominating the PSO's best front |
|---|---|---|---|---|---|
| TJIT-ABAC | +3.64 | +11.85 | 740/306/4 | 822/228/0 | 99 % |
| TJIT-MA | +3.58 | +11.72 | 748/300/2 | 822/228/0 | 99 % |

## Time and front size (all instances)

| Algorithm | Mean seconds per run | Mean front size |
|---|---|---|
| TJIT-ABAC | 29.6 | 3.38 |
| TJIT-MA | 13.4 | 4.47 |

The batches ran on different occasions and machines: compare times only as a rough guide.
Figures: figures/ (rhd_by_class, rhd_distribution, best_values_vs_pso, dominates_pso_best, runtime_by_size, convergence_by_size, instances/).
