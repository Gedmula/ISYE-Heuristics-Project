# Front-quality comparison: TJIT-MA, PSO

Instances with data: TJIT-MA 147, PSO 108; compared (every method has data): 105 of 150.
Runs per instance: TJIT-MA 10.0, PSO 4.7. A method's value on an instance is the mean over its runs; the reference front is the non-dominated union of every method's points on the instance.

- TJIT-MA has no data for 3 instance(s) (e.g. 20Jobs_Instance8_Loose, 20Jobs_Instance8_Moderate, 20Jobs_Instance8_Tight); those are not compared.
- PSO has no data for 42 instance(s) (e.g. 50Jobs_Instance1_Tight, 50Jobs_Instance6_Tight, 100Jobs_Instance1_Tight); those are not compared.

## All compared instances (normalised metrics: comparable across sizes)

| Metric | TJIT-MA | PSO | Reference front | Best goal |
|---|---|---|---|---|
| NNDS (no. of solutions) | **3.4638** | 2.3348 | 3.5143 | Higher |
| MID (mean ideal distance) (norm.) | **0.3780** | 0.9037 | 0.3743 | Lower |
| Spacing (S) (norm.) | 0.1292 | **0.1171** | 0.1270 | Lower |
| Max spread (MS) (norm.) | **0.6197** | 0.4311 | 0.6499 | Higher |
| Hypervolume (normalised) | **1.0218** | 0.3700 | 1.0479 | Higher |
| RHD (%, vs reference front) | **2.5091** | 60.9044 | 0.0000 | Lower |
| Rec (reference points recovered) | **0.5921** | 0.1591 | 1.0000 | Higher |

Bold = best method (mean over instances). Spacing is 0 by construction for a front of 1-2 points, which would reward tiny fronts; such fronts are left out of the Spacing means and tests (the tests use the instances where both methods have fronts of 3 or more points; see the instances column of tests.csv).

## Per size, objective units (mean over the instances of that size)

**10 jobs** (30 instances)

| Metric | TJIT-MA | PSO | Reference front | Best goal |
|---|---|---|---|---|
| NNDS (no. of solutions) | **2.2967** | 2.0733 | 2.3333 | Higher |
| MID (mean ideal distance) | **3.4555** | 3.8234 | 3.4624 | Lower |
| Spacing (S) | 2.1085 | **1.6460** | 1.8491 | Lower |
| Max spread (MS) | **6.1614** | 4.3657 | 6.2129 | Higher |
| Hypervolume (normalised) | **0.8609** | 0.5008 | 0.8703 | Higher |
| RHD (%, vs reference front) | **1.5449** | 38.9376 | 0.0000 | Lower |
| Rec (reference points recovered) | **0.9598** | 0.4210 | 1.0000 | Higher |

**20 jobs** (27 instances)

| Metric | TJIT-MA | PSO | Reference front | Best goal |
|---|---|---|---|---|
| NNDS (no. of solutions) | **3.7926** | 2.5648 | 4.0000 | Higher |
| MID (mean ideal distance) | **7.2159** | 13.7844 | 7.0990 | Lower |
| Spacing (S) | 2.8253 | **2.4980** | 2.5051 | Lower |
| Max spread (MS) | **13.2821** | 8.0121 | 13.5627 | Higher |
| Hypervolume (normalised) | **0.9848** | 0.4963 | 1.0071 | Higher |
| RHD (%, vs reference front) | **2.2255** | 48.8347 | 0.0000 | Lower |
| Rec (reference points recovered) | **0.7166** | 0.1510 | 1.0000 | Higher |

**50 jobs** (28 instances)

| Metric | TJIT-MA | PSO | Reference front | Best goal |
|---|---|---|---|---|
| NNDS (no. of solutions) | **3.7857** | 2.3125 | 3.7857 | Higher |
| MID (mean ideal distance) | **12.9962** | 53.9754 | 13.6315 | Lower |
| Spacing (S) | 6.7827 | **3.3107** | 6.1807 | Lower |
| Max spread (MS) | **26.4722** | 9.3373 | 29.8077 | Higher |
| Hypervolume (normalised) | **1.1361** | 0.2692 | 1.1682 | Higher |
| RHD (%, vs reference front) | **2.7644** | 76.7562 | 0.0000 | Lower |
| Rec (reference points recovered) | **0.3950** | 0.0000 | 1.0000 | Higher |

**100 jobs** (20 instances)

| Metric | TJIT-MA | PSO | Reference front | Best goal |
|---|---|---|---|---|
| NNDS (no. of solutions) | **4.3200** | 2.4475 | 4.2500 | Higher |
| MID (mean ideal distance) | **20.1879** | 131.3745 | 18.9130 | Lower |
| Spacing (S) | 9.9725 | **6.4587** | 9.7853 | Lower |
| Max spread (MS) | **38.4948** | 15.6813 | 42.9641 | Higher |
| Hypervolume (normalised) | **1.1531** | 0.1446 | 1.2009 | Higher |
| RHD (%, vs reference front) | **3.9811** | 87.9565 | 0.0000 | Lower |
| Rec (reference points recovered) | **0.1485** | 0.0000 | 1.0000 | Higher |

## Paired tests (instance means, normalised metrics; Wilcoxon signed-rank, Holm over the metrics)

| Jobs | Pair | Metric | Mean a | Mean b | a better / tie / b better | Holm p | Verdict |
|---|---|---|---|---|---|---|---|
| 10 | TJIT-MA vs PSO | NNDS | 2.2967 | 2.0733 | 11 / 11 / 8 | 0.42 |  |
| 10 | TJIT-MA vs PSO | MID | 0.5020 | 0.7759 | 20 / 5 / 5 | 0.0012 | TJIT-MA better |
| 10 | TJIT-MA vs PSO | Spacing | 0.1821 | 0.1787 | 4 / 2 / 5 | 1 |  |
| 10 | TJIT-MA vs PSO | MS | 0.7639 | 0.6632 | 12 / 8 / 10 | 0.52 |  |
| 10 | TJIT-MA vs PSO | HV | 0.8609 | 0.5008 | 25 / 5 / 0 | 4.2e-07 | TJIT-MA better |
| 10 | TJIT-MA vs PSO | RHD | 1.5449 | 38.9376 | 25 / 5 / 0 | 4.2e-07 | TJIT-MA better |
| 10 | TJIT-MA vs PSO | Rec | 0.9598 | 0.4210 | 25 / 5 / 0 | 5.8e-05 | TJIT-MA better |
| 20 | TJIT-MA vs PSO | NNDS | 3.7926 | 2.5648 | 22 / 0 / 5 | 0.00054 | TJIT-MA better |
| 20 | TJIT-MA vs PSO | MID | 0.5169 | 0.8197 | 23 / 0 / 4 | 5.6e-05 | TJIT-MA better |
| 20 | TJIT-MA vs PSO | Spacing | 0.1725 | 0.1380 | 6 / 0 / 16 | 0.054 |  |
| 20 | TJIT-MA vs PSO | MS | 0.8606 | 0.5613 | 24 / 0 / 3 | 3.2e-05 | TJIT-MA better |
| 20 | TJIT-MA vs PSO | HV | 0.9848 | 0.4963 | 27 / 0 / 0 | 1e-07 | TJIT-MA better |
| 20 | TJIT-MA vs PSO | RHD | 2.2255 | 48.8347 | 27 / 0 / 0 | 1e-07 | TJIT-MA better |
| 20 | TJIT-MA vs PSO | Rec | 0.7166 | 0.1510 | 27 / 0 / 0 | 2.8e-05 | TJIT-MA better |
| 50 | TJIT-MA vs PSO | NNDS | 3.7857 | 2.3125 | 23 / 0 / 5 | 0.00061 | TJIT-MA better |
| 50 | TJIT-MA vs PSO | MID | 0.2625 | 0.9727 | 28 / 0 / 0 | 5.2e-08 | TJIT-MA better |
| 50 | TJIT-MA vs PSO | Spacing | 0.1230 | 0.0842 | 7 / 0 / 14 | 0.029 | PSO better |
| 50 | TJIT-MA vs PSO | MS | 0.4726 | 0.2434 | 24 / 0 / 4 | 0.00025 | TJIT-MA better |
| 50 | TJIT-MA vs PSO | HV | 1.1361 | 0.2692 | 28 / 0 / 0 | 5.2e-08 | TJIT-MA better |
| 50 | TJIT-MA vs PSO | RHD | 2.7644 | 76.7562 | 28 / 0 / 0 | 5.2e-08 | TJIT-MA better |
| 50 | TJIT-MA vs PSO | Rec | 0.3950 | 0.0000 | 28 / 0 / 0 | 1.5e-05 | TJIT-MA better |
| 100 | TJIT-MA vs PSO | NNDS | 4.3200 | 2.4475 | 15 / 0 / 5 | 0.012 | TJIT-MA better |
| 100 | TJIT-MA vs PSO | MID | 0.1663 | 1.1122 | 20 / 0 / 0 | 1.3e-05 | TJIT-MA better |
| 100 | TJIT-MA vs PSO | Spacing | 0.0669 | 0.0643 | 6 / 0 / 5 | 0.97 |  |
| 100 | TJIT-MA vs PSO | MS | 0.2842 | 0.1700 | 16 / 0 / 4 | 0.059 |  |
| 100 | TJIT-MA vs PSO | HV | 1.1531 | 0.1446 | 20 / 0 / 0 | 1.3e-05 | TJIT-MA better |
| 100 | TJIT-MA vs PSO | RHD | 3.9811 | 87.9565 | 20 / 0 / 0 | 1.3e-05 | TJIT-MA better |
| 100 | TJIT-MA vs PSO | Rec | 0.1485 | 0.0000 | 20 / 0 / 0 | 0.00034 | TJIT-MA better |
| all | TJIT-MA vs PSO | NNDS | 3.4638 | 2.3348 | 71 / 11 / 23 | 6.3e-09 | TJIT-MA better |
| all | TJIT-MA vs PSO | MID | 0.3780 | 0.9037 | 91 / 5 / 9 | 3.6e-16 | TJIT-MA better |
| all | TJIT-MA vs PSO | Spacing | 0.1403 | 0.1150 | 23 / 2 / 40 | 0.01 | PSO better |
| all | TJIT-MA vs PSO | MS | 0.6197 | 0.4311 | 76 / 8 / 21 | 4e-08 | TJIT-MA better |
| all | TJIT-MA vs PSO | HV | 1.0218 | 0.3700 | 100 / 5 / 0 | 2.7e-17 | TJIT-MA better |
| all | TJIT-MA vs PSO | RHD | 2.5091 | 60.9044 | 100 / 5 / 0 | 2.7e-17 | TJIT-MA better |
| all | TJIT-MA vs PSO | Rec | 0.5921 | 0.1591 | 100 / 5 / 0 | 2.7e-17 | TJIT-MA better |
