# TJIT-ABAC parameter tuning: design of experiments

Material for the DOE section of the project report. Every number below comes from the stored DOE results. Items marked
**(recomputed)** were calculated from the stored per-run metrics (the per-run logs of the five stages and the script
that made these tables are not part of this folder). Where a stored summary
exists, the script also recomputes it and checks that the two agree. Every table is in a CSV in this folder and
every figure is in `figures/`.

Terms used in this file:

* **TJIT-ABAC at the initial settings**: the parameter values before the DOE.
* **Tuned settings**: the setting chosen by the DOE, candidate `opt2` at 100 % of the budget (`opt2_b100`). These
  are the defaults in `code/abac/config.py` (`ABACParams`).
* **Reference configuration**: a fixed solver configuration. It ran alongside the tuned arms in every stage and set
  the quality and time target. The DOE asked for settings at least as good as the reference configuration on every
  tuning instance, in less time.

## 0. Common protocol (all stages)

| Item | Value |
|---|---|
| Instances | The 12 tuning instances in `instances/tuning`. G1-G6: 20, 20, 50, 50, 100 and 100 jobs on 2-3 machines, Q = 4 or 8, scenarios loose, tight, moderate, loose, tight, moderate. S1_20Jobs_Tight, S2_50Jobs_Moderate, S3_100Jobs_Loose, S4_100Jobs_Tight, S5_200Jobs_Moderate and S6_200Jobs_Tight: 3 machines, Q = 10. None of them is in the official test set. |
| Budget | An exact number of evaluations per run (each decoded plan costs 1). The factor "budget share" scales the budget of a TJIT-ABAC arm. The reference configuration always gets the full stage budget. |
| Seeds | A new seed set for each stage. Within a stage, every arm uses the same seeds (common random numbers). |
| Execution | One fresh Python process per run, with 24 processes in parallel and the task order shuffled (seed 20261116), so every arm runs under the same machine load. Linux x86-64, Python 3.13.15. Every run completed. All returned plans were checked for feasibility. |
| Quality response: **RHD** | For each stage and each instance, the shared reference front is the non-dominated union of all final archives of all runs in that stage. The ideal and nadir points are the component-wise minimum and maximum over all of those points. HV is the hypervolume of a run's final archive in this normalised box. HV_ref is the hypervolume of the shared front. RHD = 100 (HV_ref - HV) / HV_ref, in percentage points, so 0 means the run found the shared front and lower is better. RHD values are comparable only within one stage. |
| Time response | Solver wall-clock seconds per run. Models use **log seconds**. Comparisons use the **geometric mean over instances of the time ratio** (arm / reference configuration, each ratio taken between per-instance means over seeds). |
| Aggregation | Each (arm, instance) cell is first averaged over seeds. Means across instances give each instance equal weight. All inference treats the 12 instances as the units, not the seeds. |
| Paired comparison with the reference configuration | Mean over instances of the per-instance RHD difference. Its 95 % interval is a bootstrap over instances (10,000 resamples). The p-value is a Wilcoxon signed-rank test over the 12 instance differences. |
| Per-instance verdict | Difference in mean RHD on one instance, with a 95 % bootstrap interval over seeds (4,000 resamples; the two seed sets are resampled independently). The verdict is "better" or "worse" when the interval excludes 0, otherwise "tie". |

## 1. Stage 1: definitive screening design (DSD)

**Purpose.** Find which of 18 candidate factors affect quality (RHD), run time or both, and decide which factors
go into the response-surface stage.

**Factors and levels.** Coded values are -1, 0 and +1. Three-level factors are coded piecewise-linearly, so a coded
unit can stand for a different step below and above the centre (for example limit_trials 10 / 20 / 40). Most centre
levels are the initial values; the exceptions are employed_best_of (initial 1), mating_every (initial 5), seen-plan
memory (initial on) and budget share (initial 100 %). Source: `factors_levels.csv`.

| Factor (ABACParams name) | Meaning | Low (-1) | Centre (0) | High (+1) | Initial |
|---|---|---|---|---|---|
| budget share | share of the 100,000-evaluation budget (not an ABACParams field) | 0.5 | 0.75 | 1.0 | 1.0 |
| SN | food sources = employed bees per cycle (3 hives) | 15 | 24 | 33 | 24 |
| onlooker_ratio | onlookers per cycle as a multiple of SN | 0.5 | 1.0 | 1.5 | 1.0 |
| limit_trials | abandonment limit (failed trials before a scout replaces a source) | 10 | 20 | 40 | 20 |
| Lc | candidate moves a bee builds per list | 4 | 6 | 8 | 6 |
| employed_best_of | candidates an employed bee may evaluate from one list | 1 | 2 | 3 | 1 |
| onlooker_best_of | candidates an onlooker bee may evaluate from one list | 1 | 2 | 3 | 2 |
| sample_tries | scale of the random tries of the swap/relocation samplers | 0.5 | 1.0 | 1.5 | 1.0 |
| eps_r | share of random moves in a candidate list | 0.05 | 0.15 | 0.25 | 0.15 |
| p_queen_end | probability of a queen block transplant at the end of the run | 0.5 | 0.7 | 0.9 | 0.7 |
| mating_every | cycles between mating flights | 5 | 10 | 20 | 5 |
| p_rand | probability that a scout builds a fresh randomised plan | 0.1 | 0.2 | 0.4 | 0.2 |
| c_extra | share of makespan-directed draws given to the targeted moves | 0.15 | 0.3 | 0.45 | 0.3 |
| p_repack | probability that a makespan-end employed bee does a learned repack | 0.2 | 0.4 | 0.6 | 0.4 |
| rp_hi | largest share of the jobs a repack rebuilds | 0.3 | 0.45 | 0.6 | 0.45 |
| rp_k | candidates scored exactly per repack rebuild step | 1 | 2 | 3 | 2 |
| mem_rho | evaporation rate of the co-batching memory | 0.1 | 0.2 | 0.3 | 0.2 |
| seen-plan memory | never evaluate the same plan twice (two-level switch; always on in TJIT-ABAC) | off | (none) | on | on |

**Design.** The DSD of Jones and Nachtsheim (2011), built from a Paley conference matrix of order 18 (q = 17).
The rows are C, -C and one centre run, giving **37 design points**. A three-level factor sits at its centre in 3 of
the 37 points (its two zero rows and the overall centre run). The two-level factor (seen-plan memory) is "on" in its
two zero rows and "off" in the centre run. Main effects of the three-level factors are orthogonal to each other and
are not biased by two-factor interactions or quadratic effects. Budget share was 0.5 in 17 points, 0.75 in 3 and 1.0
in 17. The design matrix is in `screening_design.csv`.

**Controls.** The reference configuration and TJIT-ABAC at the initial settings ran at the full budget.

**Replication.** 3 seeds (2101, 2102, 2103) for each design point and instance. There were no further centre
replicates.

**Budget.** 100,000 evaluations times the budget share (50,000, 75,000 or 100,000).

**Runs.** 39 arms × 12 instances × 3 seeds = **1,404 runs**, of which 1,332 were design runs. They used **107.1 million
evaluations** (99.9 million in the design runs).

**Analysis.** For each instance, an ordinary least-squares main-effects model (intercept plus 18 coded factors, 19
terms, 18 residual degrees of freedom) was fitted to the 37 cell means. One model was fitted for RHD and one for log
time. Effect = 2 × coefficient (high level minus low level). For each factor, the 12 per-instance effects give a mean,
a 95 % t-interval (11 df) and a two-sided p-value (unadjusted). A factor is "active" when p < 0.05. The run-time
effect is reported as the ratio high / low = exp(mean log effect); its interval is exp of the t-interval
**(recomputed**: the stored table gives only the ratio and p). Fit quality, from `model_fit.csv` **(recomputed)**:

* RHD: R^2 = 0.726 on average (range 0.562-0.878); adjusted R^2 = 0.452 (minimum 0.123).
* Log time: R^2 = 0.953 (0.932-0.976); adjusted R^2 = 0.907.

**Results** (`screening_effects.csv`, `figures/screening_effects.png`). Ten factors had a significant quality effect:

| Factor | RHD effect high - low [95 % CI] | p | Time ratio high/low [95 % CI] | p (time) | Decision for stage 2 |
|---|---|---|---|---|---|
| budget share 0.5 → 1 | -4.43 [-5.69, -3.17] | 9.0e-6 | 2.105 [2.042, 2.171] | 1.2e-14 | varied (time budget) |
| rp_hi 0.3 → 0.6 | -1.58 [-2.56, -0.60] | 0.0045 | 1.074 [1.046, 1.103] | 9.2e-5 | varied (trade-off) |
| p_rand 0.1 → 0.4 | +0.83 [0.19, 1.47] | 0.015 | 1.067 [1.040, 1.096] | 2.0e-4 | fixed at 0.1 (better and faster) |
| onlooker_best_of 1 → 3 | +1.31 [0.29, 2.32] | 0.016 | 0.672 [0.652, 0.692] | 6.6e-12 | varied (trade-off) |
| SN 15 → 33 | +1.01 [0.21, 1.82] | 0.018 | 1.035 [1.007, 1.063] | 0.018 | fixed at 15 (better and faster) |
| p_repack 0.2 → 0.6 | -1.41 [-2.59, -0.23] | 0.023 | 1.146 [1.095, 1.201] | 4.3e-5 | varied (trade-off) |
| seen-plan memory off → on | -2.80 [-5.16, -0.44] | 0.024 | 1.125 [1.092, 1.159] | 2.9e-6 | fixed on (better quality; two-level, so not varied) |
| onlooker_ratio 0.5 → 1.5 | +1.30 [0.16, 2.43] | 0.029 | 0.934 [0.899, 0.970] | 0.0023 | varied (trade-off) |
| mating_every 5 → 20 | +1.09 [0.13, 2.04] | 0.029 | 0.992 [0.965, 1.021] | 0.56 | fixed at 5 (better quality) |
| limit_trials 10 → 40 | -1.88 [-3.68, -0.07] | 0.043 | 0.878 [0.834, 0.926] | 2.0e-4 | fixed at 40 (better and faster) |

Five more factors affected run time only (quality p > 0.05). Each was fixed at its faster level:

* Lc 4 → 8: time × 1.294 [1.248, 1.342]; quality p = 0.069. Fixed at 4.
* employed_best_of 1 → 3: time × 0.780 [0.762, 0.800]; quality p = 0.093. Fixed at 3.
* eps_r 0.05 → 0.25: time × 0.971 [0.952, 0.990]; quality p = 0.088. Fixed at 0.25.
* c_extra 0.15 → 0.45: time × 1.034 [1.007, 1.061]; quality p = 0.24. Fixed at 0.15.
* mem_rho 0.1 → 0.3: time × 0.957 [0.927, 0.988]; quality p = 0.60. Fixed at 0.3.

Three factors showed no clear effect and kept their initial values: rp_k (2), sample_tries (1.0) and
p_queen_end (0.7).

**Rule that planned stage 2** (automatic, alpha = 0.05, at most 5 varied factors):

* Budget share is always varied.
* A three-level factor is also varied when its quality and time effects are both significant and pull in opposite
  directions (better quality costs time).
* A factor with only a quality effect is fixed at its better level. A factor with only a time effect is fixed at its
  faster level. Every other factor keeps its initial value.

Four factors met the trade-off condition: rp_hi, onlooker_best_of, p_repack and onlooker_ratio. With budget share,
that made 5 varied factors, so none was cut by the limit.

**Context.** In the same stage, TJIT-ABAC at the initial settings had a mean RHD of 10.11, against 17.60 for the
reference configuration. Its paired difference was -7.50 [-10.44, -4.59], its time ratio 1.093, and it was better on
5 instances and worse on none. The initial settings therefore already met the quality target, but they were slower
than the reference configuration. The DOE's job was to cut the time while keeping the quality at or above the target.

## 2. Stage 2: face-centred central composite design (response surface)

**Purpose.** Fit quadratic response surfaces of RHD and log time on each instance over the five varied factors, so
that stage 3 can search them.

**Factors.**

| Factor | -1 | 0 | +1 |
|---|---|---|---|
| budget share | 0.5 | 0.75 | 1.0 |
| onlooker_best_of | 1 | 2 | 3 |
| p_repack | 0.2 | 0.4 | 0.6 |
| rp_hi | 0.3 | 0.45 | 0.6 |
| onlooker_ratio | 0.5 | 1.0 | 1.5 |

The coding is linear here, because every one of these factors is symmetric about its centre.

**Fixed settings** (from stage 1): SN = 15, limit_trials = 40, Lc = 4, employed_best_of = 3, eps_r = 0.25,
mating_every = 5, p_rand = 0.1, c_extra = 0.15, mem_rho = 0.3, seen-plan memory on. All other parameters stayed at
the initial settings, including rp_k = 2, sample_tries = 1.0 and p_queen_end = 0.7.

**Design.** A face-centred central composite design (alpha = 1) with **27 design points** (`rsm_design.csv`):

* 16 corner points from a 2^(5-1) half fraction, generator onlooker_ratio = budget share × onlooker_best_of ×
  p_repack × rp_hi (defining relation I = x1 x2 x3 x4 x5, resolution V);
* 10 axial points;
* 1 centre point.

The reference configuration ran as a control at 100,000 evaluations.

**Replication.** 3 seeds (2201, 2202, 2203) for each point and instance. The centre point was not replicated beyond
the seeds.

**Budget.** 100,000 evaluations times the budget share.

**Runs.** 28 arms × 12 × 3 = **1,008 runs**, using **76.5 million evaluations** (72.9 million in the design runs).

**Model.** For each instance and each response (RHD, log seconds), a full quadratic was fitted by least squares to the
27 cell means. It has 21 terms: intercept, 5 linear, 10 two-factor interactions and 5 squares, which leaves 6 residual
df. The design matrix has rank 21 and condition number 7.18. The script refits the models and they match the stored
coefficients to 1e-6. The optimisation (stage 3) used the **12 per-instance models directly**. Averaging the
coefficients over the instances is only descriptive: the averages, with 95 % t-intervals over the 12 instances, are in
`rsm_coefficients.csv` and `figures/rsm_coefficients.png` **(recomputed)**. Because the model is linear in its
coefficients, the mean of the per-instance predictions equals the prediction from the averaged coefficients.

**Fit quality** (`model_fit.csv`, **recomputed**):

* RHD: R^2 = 0.837 on average (range 0.596-0.950). Adjusted R^2 averages 0.295 and is negative on G1 (-0.75) and
  G2 (-0.57); with only 6 residual df, the RHD surfaces are noisy on the small instances.
* Log time: R^2 = 0.977 (0.949-0.995); adjusted R^2 = 0.901 (minimum 0.777).

**Terms with 95 % intervals that exclude 0** (averaged coefficients per coded unit):

* RHD: budget share -2.995 [-3.861, -2.129]; p_repack -1.367 [-2.028, -0.705]; budget share × p_repack +0.672
  [0.063, 1.280]. rp_hi is just short of significance: -0.900 [-1.825, 0.024], p = 0.055. No quadratic RHD term was
  significant.
* Log time: budget share +0.372 [0.352, 0.391]; onlooker_best_of -0.128 [-0.146, -0.110]; p_repack +0.071
  [0.039, 0.103]; rp_hi +0.040 [0.016, 0.064]; budget share^2 -0.049; p_repack × rp_hi +0.024;
  p_repack × onlooker_ratio -0.028; onlooker_best_of × onlooker_ratio -0.027.

In short, a larger budget, more repacking and larger repacks improve quality and cost time, and more onlooker
candidates per list save time.

**Raw design results.** Point R12 (budget 1.0, onlooker_best_of 1, p_repack 0.6, rp_hi 0.6, onlooker_ratio 0.5) had
the lowest mean RHD, 11.14, at a time ratio of 1.025. R14 (budget 1.0, onlooker_best_of 3, p_repack 0.2, rp_hi 0.6,
onlooker_ratio 0.5) had 12.05 at 0.658. The reference configuration had a mean RHD of 17.55 and a mean time of 24.69 s.

**Surfaces.** `figures/rsm_surfaces.png` shows the predicted mean RHD (top row) and the predicted geometric-mean
time ratio to the reference configuration (bottom row) for three factor pairs: budget share × p_repack, budget share ×
rp_hi and p_repack × rp_hi. The factors not shown are held at the tuned setting (budget 1.0, onlooker_best_of 2,
p_repack 0.2, rp_hi 0.6, onlooker_ratio 0.5; marked with a star). The dashed line is the reference configuration's
mean RHD (17.55) in the RHD panels and a ratio of 1 in the time panels. The dots are design points.

## 3. Stage 3: optimisation of the fitted surfaces (no runs)

**Objective.** Minimise the predicted time ratio to the reference configuration:
exp(mean over instances of [log t_i(x) - log t_ref,i]).

**Constraint.** For every instance i, predicted RHD_i(x) must not exceed the reference configuration's measured
mean RHD on i in the stage 2 runs. The tolerance was 0 points and the required share of instances was 100 %.

**Grid.** 5 levels per coded factor (-1, -0.5, 0, 0.5, 1) over the 5 factors, giving **3,125 points**. Each point was
decoded piecewise-linearly, with integer factors rounded.

**Outcome** (**recomputed**; matches the stored optimum file):

* **No grid point met the constraint on all 12 instances (0 of 3,125).** The most any point achieved was 10 of 12
  instances (22 points, the fastest at a predicted ratio of 0.688).
* The main obstacle is G4. There the reference configuration's runs in stage 2 all reached the shared front
  (RHD 0.0), so the constraint needed a predicted RHD of 0 or less.
* Because nothing was feasible, the optimiser used its fallback rule. It ranked grid points by the **worst-instance
  shortfall**, max_i [predicted RHD_i(x) - RHD_ref,i], smallest first. It took the first three points that differed
  from every earlier pick by at least 0.75 coded units in some factor.

**Candidates** (`optimum_candidates.csv`, per-instance predictions in `optimum_per_instance.csv`):

| | budget | onlooker_best_of (coded → value) | p_repack | rp_hi | onlooker_ratio | Pred. mean RHD | Pred. time ratio | Instances matched | Worst shortfall |
|---|---|---|---|---|---|---|---|---|---|
| opt1 | 1.0 | -0.5 → 2 | 0.2 | 0.525 | 0.5 | 12.09 | 0.726 | 9/12 | +2.68 (G2) |
| opt2 | 1.0 | +0.5 → 2 | 0.2 | 0.6 | 0.5 | 11.30 | 0.684 | 8/12 | +3.49 (G4) |
| opt3 | 1.0 | -0.5 → 2 | 0.6 | 0.525 | 1.25 | 11.70 | 0.881 | 9/12 | +4.55 (S2) |

The reference configuration's mean RHD in stage 2 was 17.55.

**Rounding of onlooker_best_of.** The coded values -0.5 and +0.5 decode to 1.5 and 2.5, and Python's
round-half-to-even turns both into **2**. All three candidates therefore ran with onlooker_best_of = 2, its centre
and initial value. The surfaces predict the following for the settings as actually run **(recomputed)**:

* opt1: RHD 11.76, ratio 0.690, 8/12 instances matched;
* opt2: RHD 10.94, ratio 0.711, 8/12;
* opt3: RHD 11.76, ratio 0.812, 7/12.

## 4. Stage 4: verification

**Purpose.** Check the three candidates on new seeds, and test whether the budget (and so the time) can be cut.

**Design.** Each candidate ran at budget shares 60 %, 80 % and 100 % of 100,000 evaluations (60,000 / 80,000 /
100,000). That gives 9 arms. The reference configuration ran at 100,000.

**Seeds.** 5 new seeds: 2301-2305.

**Runs.** 10 arms × 12 × 5 = **600 runs**, using **49.2 million evaluations**.

**Results** (`verification.csv`, `verification_per_instance.csv`, `figures/verification.png`). The reference
configuration had a mean RHD of 17.89 and a mean time of 26.18 s.

| Candidate | Budget | Mean RHD | Mean time (s) | ΔRHD vs reference [95 % CI] | Time ratio | Wilcoxon p | Better / tie / worse | Worse on |
|---|---|---|---|---|---|---|---|---|
| opt1 | 100 % | 12.12 | 17.02 | -5.77 [-9.57, -2.40] | 0.665 | 0.0093 | 5 / 7 / 0 | none |
| opt1 | 80 % | 17.81 | 14.02 | -0.08 [-7.23, 8.51] | 0.549 | 0.38 | 4 / 6 / 2 | G3, G4 |
| opt1 | 60 % | 20.45 | 10.00 | +2.56 [-3.89, 9.64] | 0.391 | 0.57 | 2 / 8 / 2 | G3, G4 |
| **opt2** | **100 %** | **14.15** | **17.08** | **-3.74 [-9.62, 1.63]** | **0.667** | 0.30 | **4 / 7 / 1** | G2 |
| opt2 | 80 % | 17.75 | 13.93 | -0.14 [-7.78, 8.47] | 0.536 | 0.91 | 4 / 6 / 2 | G2, G4 |
| opt2 | 60 % | 22.45 | 9.96 | +4.56 [-4.49, 15.66] | 0.384 | 0.62 | 2 / 6 / 4 | G1, G4, S1, S2 |
| opt3 | 100 % | 15.52 | 19.77 | -2.37 [-10.03, 6.18] | 0.748 | 0.30 | 4 / 7 / 1 | G4 |
| opt3 | 80 % | 15.36 | 16.01 | -2.52 [-7.69, 2.51] | 0.613 | 0.30 | 3 / 7 / 2 | G2, S1 |
| opt3 | 60 % | 15.90 | 10.94 | -1.98 [-6.84, 2.34] | 0.426 | 0.79 | 3 / 6 / 3 | G2, G5, S1 |

Findings:

* At 100 % budget, all three candidates beat the reference configuration's mean RHD at about two thirds of its time.
* Only opt1 at 100 % was significant on the paired mean (Wilcoxon p = 0.009; Holm-adjusted over the stage's 9
  comparisons, p = 0.083).
* At 80 % and 60 %, opt1 and opt2 lost their advantage and became worse on 2 to 4 instances. Only opt3 kept a lower
  mean RHD at reduced budgets.

**Carried forward.** Five arms went on to confirmation: opt1_b100, opt2_b100, opt3_b100, opt3_b80 and opt3_b60.

**Note on the G4 interval.** For opt2_b100, G2 is the "worse" instance in the stored table. The comment in the DOE
configuration file names G4 instead. On G4 the interval's lower bound is -2.7e-15, which is a tie only by
floating-point rounding (ΔRHD = +12.1).

## 5. Stage 5: confirmation and selection

**Purpose.** Confirm the carried-forward settings on new seeds at the full official budget, then choose one.

**Design.**

* The 5 carried-forward TJIT-ABAC arms: opt1_b100, opt2_b100 and opt3_b100 at 200,000 evaluations; opt3_b80 at
  160,000; opt3_b60 at 120,000.
* TJIT-ABAC at the initial settings, at 200,000.
* The reference configuration, at 200,000.

**Seeds.** 10 new seeds: 3101-3110.

**Runs.** The arms above make 7 × 12 × 10 = **840 runs** and **153.6 million evaluations**. The stage also held 360
runs of three further comparison configurations that are outside this report. Their final archives are part of the
stored shared reference front, so they affect RHD. The reported RHD values are kept exactly as stored.

**Results** (`confirmation.csv`, `confirmation_per_instance.csv`, `figures/confirmation_per_instance.png`). The
reference configuration had a mean RHD of 14.31 and a mean time of 53.68 s.

| Arm | Evaluations | Mean RHD | Mean time (s) | ΔRHD vs reference [95 % CI] | Time ratio | Wilcoxon p | Holm p* | Better / tie / worse | Worst-instance Δ |
|---|---|---|---|---|---|---|---|---|---|
| opt1_b100 | 200,000 | 12.20 | 35.36 | -2.11 [-5.77, 1.91] | 0.676 | 0.11 | 0.66 | 4 / 8 / 0 | +15.43 |
| **opt2_b100 (chosen)** | 200,000 | **12.06** | **35.54** | **-2.25 [-5.34, 0.35]** | **0.676** | 0.42 | 0.90 | **4 / 8 / 0** | **+3.03** |
| opt3_b100 | 200,000 | 11.47 | 40.89 | -2.84 [-6.50, 0.79] | 0.760 | 0.13 | 0.66 | 5 / 6 / 1 | +11.16 |
| opt3_b80 | 160,000 | 12.15 | 32.05 | -2.16 [-5.76, 1.33] | 0.594 | 0.30 | 0.90 | 5 / 6 / 1 | +7.06 |
| opt3_b60 | 120,000 | 14.02 | 22.69 | -0.29 [-4.24, 3.63] | 0.431 | 1.00 | 1.00 | 3 / 6 / 3 | +12.81 |
| initial settings | 200,000 | 11.10 | 60.45 | -3.21 [-6.73, -0.09] | 1.131 | 0.15 | 0.66 | 6 / 6 / 0 | +4.41 |

\* Holm adjustment over these 6 TJIT-ABAC comparisons **(recomputed)**. The stored Holm values were adjusted over all
9 comparisons in the stage.

**Tuned settings (opt2_b100) against the reference configuration, per instance:**

* Better on G6 (-4.58), S3 (-4.30), S5 (-12.80) and S6 (-11.46).
* Ties on G1, G2, G3, G4, G5, S1, S2 and S4. The largest difference is on G4: +3.03 [-3.03, 10.61].
* Not worse on any instance.
* Time ratios on individual instances range from 0.55 to 0.88.

**Tuned settings against the initial settings (recomputed, same methods):**

* ΔRHD = +0.96 [-0.32, 2.31], Wilcoxon p = 0.27.
* Time ratio 0.598.
* 0 instances better, 11 ties, 1 worse (S5, +2.25 [0.54, 3.93]).

The retuning therefore cut run time by about 40 % at the same evaluation budget. The cost in mean RHD (about 1
point) was not significant.

**Convergence** (`figures/convergence.png`). The stored curves give the mean RHD over seeds and instances of the
archive after every 3,333 evaluations, measured against the confirmation stage's shared front.

| Arm | 50k | 100k | 150k | 200k |
|---|---|---|---|---|
| Tuned settings | 20.8 | 15.7 | 13.2 | 12.06 |
| Initial settings | 19.5 | 14.6 | 12.2 | 11.10 |
| Reference configuration | 27.8 | 19.5 | 16.4 | 14.31 |

The tuned settings reach the reference configuration's final RHD (14.31) after about 130,000 evaluations. The
initial settings reach it after about 107,000. The curves are per evaluation, not per second. The tuned settings use
about 0.60 of the initial settings' time per run.

**Selection.** The frozen choice is **opt2_b100**. The stored files do not record the reason. In the confirmation,
it was one of two arms with no instance worse than the reference configuration (with opt1_b100). It had the same
time ratio as opt1_b100 (0.676), but the narrowest worst case of all candidates (+3.03 points, against +15.43 for
opt1_b100) and the smallest upper bound of the paired interval (+0.35).

## 6. Final settings

Source: `final_settings.csv`. The tuned values agree with `ABACParams` (the script checks this).

| Parameter | Initial | Tuned | Fixed by |
|---|---|---|---|
| SN | 24 | **15** | stage 1: quality effect (low better, also faster) |
| onlooker_ratio | 1.0 | **0.5** | stages 2-3: response surface and optimisation (coded -1 in opt1 and opt2) |
| limit_trials | 20 | **40** | stage 1: quality effect (high better, also faster) |
| Lc | 6 | **4** | stage 1: time effect only (low faster) |
| employed_best_of | 1 | **3** | stage 1: time effect only (high faster) |
| eps_r | 0.15 | **0.25** | stage 1: time effect only (high faster) |
| p_rand | 0.2 | **0.1** | stage 1: quality effect (low better, also faster) |
| c_extra | 0.3 | **0.15** | stage 1: time effect only (low faster) |
| p_repack | 0.4 | **0.2** | stages 2-3: response surface and optimisation (coded -1 in opt1 and opt2) |
| rp_hi | 0.45 | **0.6** | stages 2-3 (opt2: coded +1), then stage 5 selection of opt2 over opt1 (0.525) |
| mem_rho | 0.2 | **0.3** | stage 1: time effect only (high faster) |
| onlooker_best_of | 2 | 2 | stages 2-3: varied; the candidates' coded ±0.5 decode to 2 |
| budget | 100 % | 100 % | stages 2-4: reduced budgets were worse on more instances in verification |
| mating_every | 5 | 5 | stage 1: quality effect, better level 5 = initial value |
| seen-plan memory | on | on | stage 1: quality effect, better level = initial value |
| sample_tries, p_queen_end, rp_k | 1.0, 0.7, 2 | unchanged | stage 1: no clear effect |

**Abandonment limit.** In the DOE the limit was fixed at limit_trials. The size-dependent rule
limit = max(limit_trials, ceil(limit_factor · n)) with limit_factor = 2.0 was added to TJIT-ABAC after the DOE. It
was not part of the DOE, and every DOE result above uses the fixed limit.

## 7. What the files do not establish

* **Why opt2_b100 was chosen** over opt1_b100. Both had 0 worse instances and the same time ratio in the
  confirmation. Section 5 lists the measurable differences.
* **The feasibility target was not met by the fitted surfaces** (0 of 3,125 grid points). The candidates came from the
  smallest-worst-shortfall fallback, not from the constrained minimum-time rule.
* **The quality target was met only empirically.** In verification the chosen setting was still worse than the
  reference configuration on one instance (G2). In the confirmation it was worse on none, but its paired mean
  advantage (-2.25 points) has an interval that includes 0.
* **No pure-error estimate.** The design points were not replicated beyond the seeds. The seed-to-seed spread is
  absorbed in the cell means, so the RSM fit has no lack-of-fit test, only R^2 and adjusted R^2.
