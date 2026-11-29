# TJIT-ABAC with the size-dependent abandonment limit, against TJIT-ABAC with the fixed limit, the untuned hybrid and TJIT-MA

147 official instances x 10 seeds, 200,000 evaluations per run.  One reference per instance: the non-dominated union of every run of the four arms below; RHD = relative hypervolume deficit in percent against it (lower is better); means weight each instance equally.
The other arms' RHD is recomputed against this common reference, so it differs from values printed elsewhere.

| Arm | Instances | Runs | Mean RHD | Mean seconds per run | Mean front size |
|---|---|---|---|---|---|
| TJIT-ABAC | 147 | 1470 | 7.62 | 29.6 | 3.4 |
| TJIT-ABAC (limit 40) | 147 | 1470 | 10.04 | 32.8 | 3.3 |
| TJIT hybrid (untuned) | 147 | 1470 | 12.74 | 57.0 | 3.5 |
| TJIT-MA | 147 | 1470 | 20.48 | 13.4 | 4.5 |

Times: the TJIT-ABAC batch ran on another machine (24 workers), the others side by side on this one (6 workers); they are not comparable across the two groups.

## TJIT-ABAC minus each other arm (instance means; negative = TJIT-ABAC is better)

| Against | Group | Instances | Difference | 95 % interval | better / worse / equal | Wilcoxon p |
|---|---|---|---|---|---|---|
| TJIT-ABAC (limit 40) | all | 147 | -2.42 | [-3.17, -1.72] | 85 / 35 / 27 | 6.86e-09 |
| TJIT-ABAC (limit 40) | 10 | 30 | -0.38 | [-0.92, +0.03] | 4 / 2 / 24 | 0.173 |
| TJIT-ABAC (limit 40) | 20 | 27 | -0.10 | [-1.29, +0.88] | 11 / 13 / 3 | 0.742 |
| TJIT-ABAC (limit 40) | 50 | 30 | -0.97 | [-1.95, +0.10] | 21 / 9 / 0 | 0.0473 |
| TJIT-ABAC (limit 40) | 100 | 30 | -2.18 | [-3.67, -0.72] | 20 / 10 / 0 | 0.00993 |
| TJIT-ABAC (limit 40) | 200 | 30 | -8.24 | [-9.79, -6.65] | 29 / 1 / 0 | 9.31e-09 |
| TJIT-ABAC (limit 40) | Loose | 49 | -1.37 | [-2.37, -0.44] | 27 / 13 / 9 | 0.0144 |
| TJIT-ABAC (limit 40) | Moderate | 49 | -1.92 | [-2.97, -0.96] | 27 / 13 / 9 | 0.0009 |
| TJIT-ABAC (limit 40) | Tight | 49 | -3.96 | [-5.57, -2.44] | 31 / 9 / 9 | 4.39e-05 |
| TJIT hybrid (untuned) | all | 147 | -5.12 | [-6.51, -3.84] | 91 / 28 / 28 | 5.6e-12 |
| TJIT hybrid (untuned) | 10 | 30 | -0.40 | [-0.99, -0.01] | 4 / 1 / 25 | 0.0796 |
| TJIT hybrid (untuned) | 20 | 27 | +0.13 | [-0.72, +1.04] | 13 / 11 / 3 | 0.954 |
| TJIT hybrid (untuned) | 50 | 30 | -1.22 | [-2.31, -0.20] | 20 / 10 / 0 | 0.0248 |
| TJIT hybrid (untuned) | 100 | 30 | -5.52 | [-7.67, -3.39] | 24 / 6 / 0 | 2.69e-05 |
| TJIT hybrid (untuned) | 200 | 30 | -18.07 | [-20.42, -15.75] | 30 / 0 / 0 | 1.86e-09 |
| TJIT hybrid (untuned) | Loose | 49 | -2.95 | [-4.39, -1.62] | 31 / 11 / 7 | 0.000281 |
| TJIT hybrid (untuned) | Moderate | 49 | -5.28 | [-7.58, -3.22] | 30 / 9 / 10 | 4.71e-06 |
| TJIT hybrid (untuned) | Tight | 49 | -7.13 | [-10.05, -4.36] | 30 / 8 / 11 | 8.24e-05 |
| TJIT-MA | all | 147 | -12.86 | [-15.54, -10.31] | 105 / 17 / 25 | 9.62e-18 |
| TJIT-MA | 10 | 30 | -0.76 | [-1.93, +0.13] | 8 / 2 / 20 | 0.0745 |
| TJIT-MA | 20 | 27 | -0.37 | [-1.23, +0.40] | 12 / 10 / 5 | 0.615 |
| TJIT-MA | 50 | 30 | -4.20 | [-5.80, -2.66] | 25 / 5 / 0 | 1.4e-05 |
| TJIT-MA | 100 | 30 | -19.12 | [-22.79, -15.62] | 30 / 0 / 0 | 1.86e-09 |
| TJIT-MA | 200 | 30 | -38.60 | [-41.86, -35.32] | 30 / 0 / 0 | 1.86e-09 |
| TJIT-MA | Loose | 49 | -8.85 | [-12.44, -5.55] | 34 / 6 / 9 | 9.95e-07 |
| TJIT-MA | Moderate | 49 | -12.72 | [-17.14, -8.43] | 34 / 8 / 7 | 8.65e-07 |
| TJIT-MA | Tight | 49 | -17.02 | [-22.33, -11.93] | 37 / 3 / 9 | 2.63e-07 |
