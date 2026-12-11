# DOE extension (doe_ext) against tuned (limit 2n) (limit2n)

**Verdict: keep tuned (limit 2n)** (all-instance RHD difference +0.14 [-0.45, +0.75] (p 0.56): equal; time ratio 1.17: slower).

1470 paired runs (same instance and seed) on 147 instances; 1470 runs in doe_ext, 1470 in limit2n.  RHD against the non-dominated union of both batches per instance; difference = after − before (negative: DOE extension better).  Per-instance tests use the mean over the seeds (bootstrap 95 % interval, Wilcoxon); per-run tests pair the same instance and seed.  Time ratio: geometric mean of after / before.

| Jobs | Scenario | Inst. | RHD tuned (limit 2n) | RHD DOE extension | diff [95 % CI] (per instance) | better / worse | p | per-run p | s tuned (limit 2n) | s DOE extension | time ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | all | 30 | 0.40 | 0.59 | +0.19 [-0.33, +0.77] | 2 / 5 | 0.453 | 0.333 | 21.0 | 22.0 | 1.05 |
| 20 | all | 27 | 4.10 | 3.63 | -0.47 [-1.41, +0.61] | 15 / 9 | 0.145 | 0.0986 | 19.8 | 21.1 | 1.06 |
| 50 | all | 30 | 10.31 | 10.29 | -0.02 [-1.27, +1.09] | 12 / 18 | 0.598 | 0.629 | 24.6 | 28.3 | 1.15 |
| 100 | all | 30 | 20.65 | 20.18 | -0.47 [-2.07, +1.13] | 14 / 16 | 0.715 | 0.743 | 32.6 | 40.6 | 1.24 |
| 200 | all | 30 | 22.83 | 24.25 | +1.43 [-0.31, +3.22] | 10 / 20 | 0.177 | 0.312 | 49.1 | 66.6 | 1.36 |
| all | Loose | 49 | 11.48 | 11.14 | -0.34 [-1.38, +0.72] | 20 / 22 | 0.665 | 0.433 | 27.0 | 34.1 | 1.20 |
| all | Moderate | 49 | 11.64 | 11.68 | +0.03 [-0.86, +0.99] | 17 / 23 | 0.826 | 0.96 | 28.9 | 35.5 | 1.17 |
| all | Tight | 49 | 12.31 | 13.05 | +0.74 [-0.36, +1.87] | 16 / 23 | 0.241 | 0.226 | 33.0 | 38.5 | 1.14 |
| all | all | 147 | 11.81 | 11.96 | +0.14 [-0.45, +0.75] | 53 / 68 | 0.561 | 0.753 | 29.6 | 36.0 | 1.17 |

## Run statistics (means per run)

| Jobs | cycles tuned (limit 2n) | cycles DOE extension | scouts tuned (limit 2n) | scouts DOE extension | repacks tuned (limit 2n) | repacks DOE extension | kept tuned (limit 2n) | kept DOE extension | µs/eval tuned (limit 2n) | µs/eval DOE extension |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 5,800 | 5,043 | 1,910 | 2,054 | 3,256 | 5,793 | 125.2 | 194.7 | 105 | 110 |
| 20 | 4,224 | 3,570 | 1,188 | 1,245 | 3,925 | 7,048 | 79.3 | 123.0 | 99 | 105 |
| 50 | 4,065 | 3,254 | 467 | 870 | 4,062 | 6,834 | 15.6 | 36.4 | 123 | 141 |
| 100 | 3,897 | 3,187 | 192 | 372 | 3,896 | 6,688 | 6.0 | 10.8 | 163 | 203 |
| 200 | 3,723 | 3,110 | 56 | 135 | 3,728 | 6,533 | 4.9 | 7.7 | 246 | 333 |
| all | 4,344 | 3,634 | 754 | 929 | 3,770 | 6,570 | 45.5 | 73.5 | 148 | 180 |

## Convergence (mean RHD of the archive at shares of the budget)

| Jobs | 5 % | 10 % | 25 % | 50 % | 75 % | 100 % |
|---|---|---|---|---|---|---|
| 10 (tuned (limit 2n)) | 16.64 | 9.30 | 4.51 | 2.39 | 1.61 | 0.40 |
| 10 (DOE extension) | 16.22 | 10.03 | 5.94 | 2.67 | 1.20 | 0.59 |
| 20 (tuned (limit 2n)) | 30.55 | 21.24 | 10.81 | 6.13 | 4.90 | 4.10 |
| 20 (DOE extension) | 28.78 | 18.49 | 10.60 | 5.83 | 4.39 | 3.63 |
| 50 (tuned (limit 2n)) | 62.47 | 38.49 | 22.51 | 15.64 | 12.01 | 10.31 |
| 50 (DOE extension) | 65.77 | 41.64 | 23.33 | 15.38 | 11.82 | 10.29 |
| 100 (tuned (limit 2n)) | 93.18 | 73.25 | 43.49 | 29.56 | 24.03 | 20.65 |
| 100 (DOE extension) | 93.78 | 74.93 | 45.20 | 29.99 | 23.64 | 20.18 |
| 200 (tuned (limit 2n)) | 99.69 | 96.12 | 73.23 | 46.13 | 31.87 | 22.83 |
| 200 (DOE extension) | 99.71 | 96.57 | 75.92 | 48.69 | 33.16 | 24.25 |

Decision rule: adopt DOE extension if its all-instance RHD interval lies below zero and it is not slower by more than 5 %, or if its RHD is equal (interval contains zero, mean difference below 0.5) and it is at least 5 % faster; no size class may be significantly worse.

Files: by_class.csv, per_instance.csv, per_run.csv, run_stats.csv, convergence.csv, figures/.
