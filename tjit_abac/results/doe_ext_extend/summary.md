# DOE extension, stage 6 (region extension around the tuned setting)

16 instances (10 with at least 100 jobs), 25 design points (definitive screening design of 10 factors centred on the tuned setting), 1296 runs at 200,000 evaluations.  RHD against the stage's shared front per instance.  Seed-to-seed SD of the tuned setting's RHD: 7.95 points (mean over instances).

## Main effects (all instances; RHD effect = high minus low level, negative favours the high level)

| Factor | low / tuned / high | RHD effect [95 % CI] | p | time ratio high/low | p (time) | large-instance RHD effect |
|---|---|---|---|---|---|---|
| SN | 10 / 15 / 20 | +0.05 [-1.74, +1.83] | 0.955 | 0.980 | 0.0363 | +0.89 (p 0.423) |
| onlooker_ratio | 0.25 / 0.5 / 0.75 | +0.99 [+0.18, +1.79] | 0.0201 | 0.946 | 0.0068 | +0.66 (p 0.16) |
| p_repack | 0.1 / 0.2 / 0.3 | -1.12 [-2.62, +0.38] | 0.132 | 1.224 | 3.88e-05 | -0.83 (p 0.364) |
| rp_hi | 0.45 / 0.6 / 0.75 | -0.89 [-2.02, +0.24] | 0.112 | 1.066 | 0.000822 | -0.82 (p 0.241) |
| limit_factor | 1.0 / 2.0 / 3.0 | +0.20 [-1.60, +2.00] | 0.815 | 1.074 | 0.0217 | -0.08 (p 0.927) |
| employed_best_of | 2 / 3 / 4 | +0.35 [-0.89, +1.59] | 0.561 | 0.852 | 1.55e-08 | +0.24 (p 0.758) |
| p_rand | 0.05 / 0.1 / 0.15 | +0.45 [-0.62, +1.51] | 0.385 | 1.004 | 0.798 | +0.60 (p 0.365) |
| eps_r | 0.15 / 0.25 / 0.35 | +0.56 [-0.10, +1.22] | 0.0892 | 0.919 | 4.34e-05 | +0.54 (p 0.228) |
| c_extra | 0.05 / 0.15 / 0.25 | -0.46 [-1.68, +0.76] | 0.436 | 1.045 | 0.0142 | -0.84 (p 0.276) |
| mem_rho | 0.2 / 0.3 / 0.4 | +0.37 [-1.01, +1.74] | 0.579 | 0.976 | 0.103 | -0.40 (p 0.53) |

## Curvature at the tuned setting (pure quadratic coefficient on RHD)

| Factor | quadratic [95 % CI] | p |
|---|---|---|
| SN | -0.18 [-1.26, +0.89] | 0.721 |
| onlooker_ratio | -0.39 [-1.41, +0.64] | 0.437 |
| p_repack | +0.17 [-0.77, +1.11] | 0.705 |
| rp_hi | +0.21 [-0.89, +1.32] | 0.686 |
| limit_factor | +0.12 [-1.11, +1.35] | 0.841 |
| employed_best_of | +0.61 [-0.61, +1.84] | 0.302 |
| p_rand | -0.54 [-2.59, +1.50] | 0.579 |
| eps_r | -1.32 [-2.81, +0.16] | 0.0768 |
| c_extra | +0.11 [-1.40, +1.62] | 0.876 |
| mem_rho | -0.38 [-2.46, +1.71] | 0.706 |

## Best design points against the tuned setting (paired by instance)

| Point | RHD difference [95 % CI] | Wilcoxon p | time ratio | better / worse |
|---|---|---|---|---|
| D11 | -3.94 [-7.58, -0.30] | 0.0335 | 1.71 | 13 / 3 |
| D16 | -2.04 [-5.48, +1.40] | 0.252 | 1.08 | 9 / 7 |
| D03 | -1.90 [-4.79, +0.99] | 0.188 | 1.06 | 9 / 6 |
| D18 | -1.53 [-4.55, +1.48] | 0.454 | 1.10 | 9 / 6 |
| D06 | -1.40 [-4.84, +2.04] | 0.277 | 1.07 | 9 / 6 |
| D09 | -1.27 [-3.35, +0.81] | 0.229 | 1.25 | 9 / 6 |
| D05 | -1.21 [-3.98, +1.57] | 0.934 | 1.07 | 8 / 7 |
| D19 | -1.00 [-3.45, +1.45] | 0.454 | 1.21 | 9 / 6 |

## Recommendation for stage 7

- SN: high level saves time (0.98x) with no significant RHD effect
- onlooker_ratio: low level (0.25) improves RHD by 0.99 (p 0.0201), at 1.06x the time
- p_repack: low level saves time (0.82x) with no significant RHD effect
- rp_hi: low level saves time (0.94x) with no significant RHD effect
- limit_factor: low level saves time (0.93x) with no significant RHD effect
- employed_best_of: high level saves time (0.85x) with no significant RHD effect
- eps_r: high level saves time (0.92x) with no significant RHD effect
- c_extra: low level saves time (0.96x) with no significant RHD effect

Candidates (paste into config.CANDIDATES):

```
{
 "cand_quality": {
  "onlooker_ratio": 0.25
 },
 "cand_both": {
  "SN": 20,
  "p_repack": 0.1,
  "rp_hi": 0.45,
  "limit_factor": 1.0,
  "employed_best_of": 4,
  "eps_r": 0.35,
  "c_extra": 0.05,
  "onlooker_ratio": 0.25
 },
 "best_point_D11": {
  "SN": 10,
  "onlooker_ratio": 0.25,
  "p_repack": 0.3,
  "rp_hi": 0.75,
  "limit_factor": 3.0,
  "employed_best_of": 2,
  "p_rand": 0.05,
  "eps_r": 0.15,
  "c_extra": 0.25,
  "mem_rho": 0.2
 }
}
```
