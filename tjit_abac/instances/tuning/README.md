# Tuning instances (ablation and DOE only; never the official test set)

Twelve synthetic instances of 10 to 200 jobs that the designed experiment used to set the algorithm's parameters. They are disjoint from the 147 official instances in `../official/`.

| File | Jobs | Machines | Q | Scenario | Origin |
|---|---|---|---|---|---|
| G1–G6 | 20, 20, 50, 50, 100, 100 | 2–3 | 4 / 8 | loose, tight, moderate, loose, tight, moderate | calibration set of the first project (generator parameters in each file's `meta`) |
| S1_20Jobs_Tight | 20 | 3 | 10 | tight | synthetic, calibration set |
| S2_50Jobs_Moderate | 50 | 3 | 10 | moderate | synthetic, calibration set |
| S3_100Jobs_Loose | 100 | 3 | 10 | loose | synthetic |
| S4_100Jobs_Tight | 100 | 3 | 10 | tight | synthetic |
| S5_200Jobs_Moderate | 200 | 3 | 10 | moderate | `abac.instance.generate_instance(200, 3, "Moderate", 1, seed=26305)` |
| S6_200Jobs_Tight | 200 | 3 | 10 | tight | `abac.instance.generate_instance(200, 3, "Tight", 1, seed=26306)` |

The `name` field of each file is its file name, so run folders do not clash with official instance names.
