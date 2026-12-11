# DOE extension: interactions, response surfaces and desirability

16 tuning instances × 25 design points (definitive screening design, centre = the tuned setting).  Models are fitted per instance; estimates are means over the instances with t-tests over them.  Run time is modelled as log seconds.  Figures in `figures/`.

## Fit

| Response | Terms | R² (design-point means) | predictive R² (leave one point out) |
|---|---|---|---|
| RHD | 11 | 0.71 | -0.07 |
| log time | 15 | 1.00 | 0.96 |

A negative predictive R² means the RHD model predicts a held-out design point worse than its mean: within the extended region RHD hardly moves beyond the seed noise.  Only the terms with p < 0.2 are kept for the optimisation (the others are set to zero).

## Terms

| Response | Term | estimate [95 % CI] | p | used |
|---|---|---|---|---|
| RHD | SN | +0.024 [-0.869, +0.916] | 0.955 | no |
| RHD | onlooker_ratio | +0.493 [+0.089, +0.897] | 0.0201 | yes |
| RHD | p_repack | -0.560 [-1.310, +0.190] | 0.132 | yes |
| RHD | rp_hi | -0.447 [-1.012, +0.118] | 0.112 | yes |
| RHD | limit_factor | +0.100 [-0.798, +0.998] | 0.815 | no |
| RHD | employed_best_of | +0.173 [-0.447, +0.793] | 0.561 | no |
| RHD | p_rand | +0.223 [-0.308, +0.753] | 0.385 | no |
| RHD | eps_r | +0.281 [-0.049, +0.610] | 0.0892 | yes |
| RHD | c_extra | -0.230 [-0.841, +0.382] | 0.436 | no |
| RHD | mem_rho | +0.183 [-0.505, +0.871] | 0.579 | no |
| RHD | eps_r² | -1.322 [-2.806, +0.161] | 0.0768 | yes |
| log time | SN | -0.010 [-0.019, -0.001] | 0.0363 | yes |
| log time | onlooker_ratio | -0.028 [-0.046, -0.009] | 0.0068 | yes |
| log time | p_repack | +0.101 [+0.063, +0.138] | 3.88e-05 | yes |
| log time | rp_hi | +0.032 [+0.016, +0.048] | 0.000822 | yes |
| log time | limit_factor | +0.036 [+0.006, +0.065] | 0.0217 | yes |
| log time | employed_best_of | -0.080 [-0.096, -0.065] | 1.55e-08 | yes |
| log time | p_rand | +0.002 [-0.015, +0.019] | 0.798 | yes |
| log time | eps_r | -0.042 [-0.058, -0.027] | 4.34e-05 | yes |
| log time | c_extra | +0.022 [+0.005, +0.039] | 0.0142 | yes |
| log time | mem_rho | -0.012 [-0.027, +0.003] | 0.103 | yes |
| log time | employed_best_of² | +0.107 [+0.074, +0.141] | 5.19e-06 | yes |
| log time | p_repack × mem_rho | -0.037 [-0.049, -0.024] | 1.47e-05 | yes |
| log time | onlooker_ratio × rp_hi | -0.022 [-0.032, -0.012] | 0.000311 | yes |
| log time | onlooker_ratio² | +0.046 [+0.004, +0.088] | 0.0341 | yes |
| log time | mem_rho² | -0.045 [-0.089, -0.000] | 0.0483 | yes |

Coefficients are per coded unit (low = −1, tuned = 0, high = +1); a main effect from low to high is twice the coefficient.  On log time, 0.1 ≈ 10 % slower per unit.

## Strongest second-order terms, tested one at a time

| Response | Term | estimate [95 % CI] | p |
|---|---|---|---|
| RHD | eps_r² | -1.322 [-2.806, +0.161] | 0.0768 |
| RHD | limit_factor × p_rand | +0.357 [-0.131, +0.846] | 0.14 |
| RHD | p_repack × p_rand | +0.423 [-0.205, +1.051] | 0.172 |
| RHD | limit_factor × mem_rho | +0.435 [-0.223, +1.093] | 0.18 |
| RHD | SN × onlooker_ratio | -0.342 [-0.866, +0.182] | 0.185 |
| RHD | SN × p_rand | +0.336 [-0.216, +0.889] | 0.214 |
| log time | employed_best_of² | +0.063 [+0.036, +0.091] | 0.000159 |
| log time | limit_factor × eps_r | -0.029 [-0.041, -0.016] | 0.00016 |
| log time | SN² | +0.071 [+0.038, +0.103] | 0.000315 |
| log time | p_repack × mem_rho | -0.021 [-0.033, -0.010] | 0.00104 |
| log time | limit_factor² | +0.068 [+0.031, +0.105] | 0.00131 |
| log time | eps_r × c_extra | -0.023 [-0.036, -0.010] | 0.00176 |

## Desirability optima

| Setting | G | G quality | G time | predicted RHD | RHD change vs tuned [95 % CI] | time ratio [95 % CI] | SN | onlooker_ratio | p_repack | rp_hi | limit_factor | employed_best_of | p_rand | eps_r | c_extra | mem_rho |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| balanced | 0.798 | 0.94 | 0.68 | 16.12 | -2.81 [-4.72, -0.89] | 1.04 [0.96, 1.13] | 20 | 0.4 | 0.3 | 0.75 | 1 | 3 | 0.05 | 0.15 | 0.05 | 0.4 |
| quality-first | 0.847 | 0.98 | 0.64 | 15.92 | -3.00 [-4.96, -1.05] | 1.08 [0.99, 1.19] | 20 | 0.3 | 0.3 | 0.75 | 1 | 3 | 0.05 | 0.15 | 0.05 | 0.4 |
| speed-first | 0.797 | 0.69 | 0.86 | 17.24 | -1.69 [-3.16, -0.21] | 0.87 [0.83, 0.91] | 20 | 0.4 | 0.1 | 0.75 | 1 | 3 | 0.05 | 0.15 | 0.05 | 0.2 |
| tuned (centre) | 0.485 | 0.33 | 0.72 | 18.92 | +0.00 [+0.00, +0.00] | 1.00 [1.00, 1.00] | 15 | 0.5 | 0.2 | 0.6 | 2 | 3 | 0.1 | 0.25 | 0.15 | 0.3 |
| best design point D11 | 0.085 | 1.00 | 0.01 | 15.82 | -3.10 [-5.08, -1.12] | 1.70 [1.53, 1.88] | 10 | 0.25 | 0.3 | 0.75 | 3 | 2 | 0.05 | 0.15 | 0.25 | 0.2 |

## Chosen for the official run: the balanced optimum

Changes from the tuned setting: SN 15 → 20, onlooker_ratio 0.5 → 0.4, p_repack 0.2 → 0.3, rp_hi 0.6 → 0.75, limit_factor 2 → 1, p_rand 0.1 → 0.05, eps_r 0.25 → 0.15, c_extra 0.15 → 0.05, mem_rho 0.3 → 0.4.

The chosen setting is a prediction from a screening design: run it on the official instances with a new TAG and compare it, paired by instance and seed, with the batch at the frozen settings.
