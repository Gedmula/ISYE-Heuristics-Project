# GED Project 1 – Thermally constrained two-stage hybrid flow shop

**TJIT-MA – Thermal Just-In-Time Memetic Algorithm.** A metaheuristic that approximates the Pareto front of makespan $C_{\max}$ and maximum tardiness $T_{\max}$ for a two-stage hybrid flow shop with a thermal waiting limit between the stages.

TJIT-MA is an NSGA-II genetic algorithm (genetic algorithm family) built on an exact *Thermal Just-in-Time* (TJIT) schedule decoder. It adds a **batch-preserving crossover (BPX)** and a **Pareto tabu local search** applied to children, which makes it a memetic algorithm. Its engine is a constructive heuristic (STBC), a problem-specific neighbourhood (CCBN), a tabu memory and an external Pareto archive.

> **Full implementation guide (PDF):** [`docs/Algorithm_Guide.pdf`](docs/Algorithm_Guide.pdf) — every formula, step, parameter and design choice needed to re-implement the algorithm. Its source is [`docs/Algorithm_Guide.html`](docs/Algorithm_Guide.html).
> **How to run the code:** [`code/README.md`](code/README.md). **Design notes and derivations:** [`Algorithm_Design.md`](Algorithm_Design.md).

---

## Contents

1. [The problem](#1-the-problem)
2. [How a solution is represented and evaluated](#2-how-a-solution-is-represented-and-evaluated)
3. [Shared components](#3-shared-components)
4. [TJIT-MA](#4-tjit-ma)
5. [Parameters](#5-parameters)
6. [Results](#6-results)
7. [Folder layout](#7-folder-layout)

---

## 1. The problem

* $n$ jobs (printed circuit boards) pass through **Stage 1**: $m$ unrelated parallel machines, time $p_{jm}$ for job $j$ on machine $m$.
* They then go through **Stage 2**: one batch chamber with capacity $Q$. A batch $B_k$ holds jobs with total size $\sum_{j\in B_k}s_j\le Q$ and takes $P_k=\max_{j\in B_k}p^{(2)}_j$.
* **Thermal limit:** a job leaves Stage 1 hot and cools as $T_j(t)=T_0e^{-\lambda_jt}$. It must enter the chamber before it drops below $T_{\min}$, so its wait between the stages is limited to

$$W_j=\frac{1}{\lambda_j}\ln\frac{T_0}{T_{\min}}.$$

* **Two objectives**, both minimised: $C_{\max}$ (makespan) and $T_{\max}=\max_j\max(0,C_j-d_j)$ (maximum tardiness). The algorithm returns a set of trade-off schedules (a Pareto front), not a weighted sum.

## 2. How a solution is represented and evaluated

**Solution = batch plan.** An ordered list of batches $x=(B_1,\dots,B_K)$, with a Stage 1 machine for every job. Example: `[{J1@M1, J3@M2}, {J2@M2, J4@M1}]`. The search changes only *which jobs are batched together, in which order, on which machine*. The Stage 1 sequence and every start time are computed exactly by the decoder.

**TJIT decoder (Thermal Just-in-Time).** For each batch in order:

1. For each machine's group of jobs in the batch (a *cell*), sort by decreasing $W_j+p_{jm}$ and compute its slack $\sigma_{km}=\min_j(W_j-a_j)$, where $a_j$ is the work processed after $j$ in the cell.
2. The earliest end of the cell is $E_{km}=R_m+\sum_j p_{jm}$.
3. The batch starts at $t_k=\max(A_{k-1},\max_m E_{km})$, when the chamber is free and every cell is done.
4. Each machine finishes its cell **just in time**: $R_m=\max(E_{km},\,t_k-\sigma_{km})$. Jobs therefore don't cool while waiting.
5. The batch ends at $A_k=t_k+P_k$, and all its jobs complete then.

The result is $C_{\max}=A_K$ and $T_{\max}=\max_k(A_k-\min_{j\in B_k}d_j)^+$.

A plan is thermally feasible **if and only if every cell has $\sigma_{km}\ge 0$**. That check is local to one cell, so every move can be kept feasible without penalties.

```mermaid
flowchart TD
    S(["Start: batch plan x = (B1..BK)"]) --> I["R[m] = 0 for every machine, A = 0, k = 1"]
    I --> D1{"k > K?"}
    D1 -- Yes --> O["C_max = A,  T_max = max over batches (A_k - D_k)+"] --> E(["End"])
    D1 -- No --> C["For each cell (k,m): sort jobs by decreasing W_j + p_jm;<br/>slack sigma_km = min (W_j - a_j);  E_km = R[m] + work"]
    C --> T["Batch start t_k = max(A, max_m E_km)"]
    T --> R["Each cell ends just in time:<br/>R[m] = max(E_km, t_k - sigma_km)"]
    R --> P["P_k = max p2_j;  A = t_k + P_k;  every job of B_k completes at A"]
    P --> N["k = k + 1"] --> D1
```

## 3. Shared components

| Component | What it does |
|---|---|
| **STBC** construction | Builds plans batch by batch while simulating the TJIT timeline. Uses a priority *view* (EDD, LPT, TIGHT or a BLEND of EDD and LPT), seeds each batch with a job that can be ready when the chamber frees, and adds jobs while their extra cost is at most $\gamma\,p^{(2)}_j$. There are up to 12 deterministic constructions (6 views × 2 values of $\gamma$, identical plans removed), plus randomised ones (pick one of the best 3 jobs or the best 2 machines). |
| **CCBN** neighbourhood | Eight move types: N1 relocate, N2 swap, N3 merge, N4 split, N5 reposition / EDD re-sort, N6 machine change, N7 ejection, N8 thermal unpin. Moves are *targeted*: C-moves at the critical path of $C_{\max}$, T-moves at the critical tardy batch, R-moves at random (15 %). |
| **Front-directed candidate list** | $L_c$ candidates. The share of T-moves is $p_T=0.2+0.6(1-\rho_C)$, where $\rho_C\in[0,1]$ is the position of the current plan between the archive's lowest and highest $C_{\max}$. |
| **Incremental evaluation** | Re-sweeps only from the first changed batch and stops when the timeline re-joins the cached one. Every evaluation counts against the budget $\mathcal B$ (200,000). |
| **Tabu memory** | When job $j$ leaves a batch that started at $t$, putting it back into a batch starting within $t\pm\frac12\bar P$ is tabu. Machine changes are tabu as (job, old machine). The tenure is $\lceil\theta\sqrt n\,u\rceil$ with $u\sim U(0.8,1.2)$. A tabu move is still allowed if its result enters the archive (aspiration). |
| **Pareto archive** | Keeps every non-dominated plan evaluated. Supplies the hypervolume contribution (HVC), the amount of domination $\bar\Delta$ and the crowding distance used for choices. |
| **Extreme-point intensification** | A short tabu search from each end of the archive, comparing lexicographically: $(C_{\max},T_{\max})$ at one end, $(T_{\max},C_{\max})$ at the other. It stops at the instance lower bound. |

```mermaid
flowchart LR
    I[("Instance")] --> ST["STBC construction<br/>(initial plans)"]
    ST --> GA["TJIT-MA<br/>(NSGA-II + BPX)"]
    GA --> LS["Pareto tabu local search<br/>(CCBN moves: C / T / R targeted)"]
    LS --> EV["TJIT incremental<br/>exact evaluation"]
    GA --> EV
    EV --> AR["Pareto archive"]
    AR -->|"guides p_T, aspiration,<br/>local-search choices"| GA
    AR --> F(["Approximate Pareto front"])
```

**Pareto tabu local search** (applied to children, and used by the extreme-point intensification):

```mermaid
flowchart TD
    S(["Start: plan x, iterations L_TS"]) --> D0{"L_TS iterations done?"}
    D0 -- Yes --> R["Return the visited non-dominated plan<br/>with the largest HV contribution"] --> E(["End"])
    D0 -- No --> G["Build L_c front-directed CCBN candidates"]
    G --> V["Evaluate each exactly; offer each to the archive"]
    V --> F["Drop tabu candidates unless they entered the archive"]
    F --> D1{"Any candidate dominates x?"}
    D1 -- Yes --> B["x = dominating candidate with the largest HVC<br/>(tie: smallest domination by archive)"]
    D1 -- No --> W["x = non-dominated candidate closest to the archive<br/>(tabu walk: may worsen)"]
    B --> T["Make the reverse move tabu"]
    W --> T
    T --> D0
```

## 4. TJIT-MA

An NSGA-II genetic algorithm (non-dominated sorting, crowding distance, elitist survival). It has two additions: **batch-preserving crossover (BPX)**, which copies whole batches from one parent into the other, and a **Pareto tabu local search** applied to children (memetic algorithm).

**Steps**

1. **Initial population of $N$.**
   * The non-dominated deterministic STBC plans (up to $N/3$).
   * 50 % randomised STBC plans.
   * 20 % perturbed plans (1–4 random moves).
   * The rest: random feasible plans.
   * Near-duplicates (partition distance below 0.05) are rejected.
2. **Rank** the population by non-dominated sorting, then compute the crowding distance within each front.
3. **Select** two parents by binary tournament: lower rank wins, then larger crowding distance.
4. **Crossover**, with probability $p_c$: BPX. Copy a block of consecutive batches from the donor, remove those jobs from the receiver, and insert the block at the same *relative* time. Merge two adjacent batches if that is not worse.
5. **Mutate**, with probability $p_m$: apply one front-directed CCBN move.
6. **Local search.** If the child entered the archive, or with probability $p_{ls}$, run the Pareto tabu local search for $L_{TS}$ iterations with $L_c$ candidates each.
7. **Survive.** Keep the best $N$ of parents plus offspring by rank, then crowding distance. Exact duplicates are removed, and plans sharing an objective vector are demoted one front, except the most distinct one.
8. **Every 10 generations**, run extreme-point intensification. **After 10 generations without archive change**, replace the worst 15 % with new randomised plans (immigrants).
9. Stop when the budget is used and return the archive.

```mermaid
flowchart TD
    S(["Start"]) --> I["Initial population N:<br/>non-dominated deterministic STBC (up to N/3),<br/>50% randomised STBC, 20% perturbed, rest random feasible;<br/>reject near-duplicates"]
    I --> AR["Archive = non-dominated plans"]
    AR --> D0{"Budget used?"}
    D0 -- Yes --> REP["Report the Pareto archive"] --> E(["End"])
    D0 -- No --> RK["Non-dominated sorting (rank) + crowding distance"]
    RK --> SEL["Binary tournament: select parents p1, p2"]
    SEL --> D1{"r #lt; pc?"}
    D1 -- Yes --> X["BPX crossover: copy a block of whole batches<br/>from the donor into the receiver"]
    D1 -- No --> CP["Children = copies of the parents"]
    X --> D2{"r #lt; pm?"}
    CP --> D2
    D2 -- Yes --> MU["Mutation: one front-directed CCBN move"]
    D2 -- No --> D3
    MU --> D3{"Child entered archive  or  r #lt; p_ls?"}
    D3 -- Yes --> LS["Pareto tabu local search<br/>(L_TS iterations x L_c candidates)"]
    D3 -- No --> ADD
    LS --> ADD["Add child to offspring Q"]
    ADD --> D4{"N offspring?"}
    D4 -- No --> SEL
    D4 -- Yes --> SV["Elitist survival: best N of P and Q<br/>by rank, then crowding distance"]
    SV --> D5{"Generation multiple of 10?"}
    D5 -- Yes --> IN["Extreme-point intensification"] --> D6
    D5 -- No --> D6{"Archive unchanged for 10 generations?"}
    D6 -- Yes --> IM["Replace the worst 15% with immigrants"] --> D0
    D6 -- No --> D0
```

**Pseudocode**

```text
TJIT-MA(instance, budget B, N, L_TS, p_ls, Lc, pc = 0.9, pm = 0.3, ls_mode):
    P <- initial_population(N)            # see step 1; every plan evaluated and offered to archive A
    while budget left:
        rank <- nondominated_sort(P);  cd <- crowding_distance(P, rank)
        Q <- []
        while |Q| < N:
            p1, p2 <- tournament(P), tournament(P)                    # (rank, -cd) smaller wins
            children <- [BPX(p1, p2), BPX(p2, p1)] if rand < pc else [p1, p2]
            for c in children:
                evaluate(c);  if a merged variant is not dominated by c: c <- merged
                if rand < pm:  c <- one front-directed CCBN move of c
                if ls_mode != none and (c entered A or rand < p_ls):
                    c <- PARETO_TABU_LS(c, L_TS iterations, Lc candidates)
                Q.append(c)
        P <- survive(P + Q, N)                 # NSGA-II elitism with duplicate demotion
        every 10 generations: intensify_extremes(A)
        if A unchanged for 10 generations: replace worst 15% of P by randomised STBC plans
    return A

BPX(receiver p1, donor p2):
    block <- consecutive batches B_u..B_v of p2, length ~ U{1..ceil(K2/2)}, starting with
             prob. 0.5 at the donor batch with the least waste Q*P_k - sum s_j p2_j, else at random
    child <- p1 with the block's jobs removed (empty batches dropped)
    insert block at the first position q with t_q / Cmax(p1) >= t_u / Cmax(p2)
    return child  (+ one merge of adjacent shrunken batches if capacity and cells allow)
```

## 5. Parameters

| Parameter | Meaning | Value ($n$ = number of jobs) |
|---|---|---|
| $\mathcal B$ | exact evaluations per run | 200,000 |
| $N$ | population size | **$7.72\,(n/50)^{-0.73}$**, within 3–16 (16 / 15 / 8 / 5 / 3 at 10 / 20 / 50 / 100 / 200 jobs) |
| $L_c$ | candidates per local-search iteration | **$61.5\,(n/50)^{0.68}$**, within 24–192 (24 / 33 / 62 / 99 / 158) |
| $p_{ls}$ | local-search probability | **$0.252 - 0.132\log_2(n/50)$**, within 0.05–0.5 (0.5 / 0.43 / 0.25 / 0.12 / 0.05) |
| $L_{TS}$ | local-search iterations per call | **120** |
| $p_c$, $p_m$ | crossover / mutation probability | **0.3** / 0.35 |
| $\varepsilon_r$, $p_{\min}$ | random-move share; floor of the C/T split | **0.6** / 0.2 |
| | generations between extreme-point intensifications; iterations of each | **28** / 40 |
| | generations without archive change before immigrants; share replaced | 7 / 0.175 |
| $\theta$ | tabu tenure factor ($\lceil\theta\sqrt n\,u\rceil$) | 0.5 |
| `ls_mode` | local search: `tabu`, `descent` or `none` (pure NSGA-II) | `tabu` |
| `intensify_mode` | extreme-point intensification: `tabu`, `descent` or `off` | `tabu` |

The values come from a response-surface design of experiments with instance-size scaling (`code/doe_rsm/`), run only on generated instances (the official ones were never used). It went through a definitive screening design on 13 factors, two face-centred central composite designs crossed with instance size, and a confirmation on 150 holdout instances. Bold values were significant in the response-surface designs; the others were fixed from the screening. $N$, $L_c$ and $p_{ls}$ follow a size law, $x(n) = x_{50}(n/50)^b$ (additive in $\log_2(n/50)$ for $p_{ls}$), kept within the range the designs tested. In the confirmation, this setting had a mean RHD of 6.2 % against 16.4 % for the earlier tuned setting ($N$ = 20, $L_{TS}$ = 30, $p_{ls}$ = 0.5, $L_c$ = 16), and 11.2 % against 44.4 % at 200 jobs (`results/doe_rsm/phase3/analysis/`). These values are the `DEFAULTS` in `code/tjitma/algorithm.py` and the selection in `results/selection.json`. `LEGACY_DEFAULTS` keeps the earlier values, so the earlier $3^3$ DOE (`code/doe/`) can be reproduced.

## 6. Results

*The numbers below were produced with the earlier tuned setting ($N$ = 20, $L_{TS}$ = 30, $p_{ls}$ = 0.5, $L_c$ = 16, other values as in `LEGACY_DEFAULTS`). The runs in `runs/tjitma/iise/` have since been re-run with the size-scaled setting of §5; the numbers here have not been updated to them yet.*

TJIT-MA was run 10 times (seeds 1–10, 200k evaluations each, DOE-tuned parameters) on all 147 official instances, 1,470 runs in total. Every plan of every run was verified feasible. The benchmark PSO results in `Data/` allow a comparison on 105 instances (1,050 runs): the benchmark has no 200-job results (30 instances), and on 12 Tight instances (all ten 100-job ones and two 50-job ones) none of its runs ended feasible.

| | best $C_{\max}$ below the PSO's best | best $T_{\max}$ below the PSO's best | front dominates every benchmark point |
|---|---|---|---|
| TJIT-MA (mean over 10 runs) | 3.6 % | 11.8 % | 1,035 of 1,050 runs (98.6 %) |

The PSO's best values are the lowest $C_{\max}$ and $T_{\max}$ it reached in any of its 25 runs; no weighted objective is used. The improvement grows with size and with tighter thermal windows, up to 11.3 % and 29.3 % on the 50-job Tight instances. Taking the best of the 10 runs of each instance, TJIT-MA was better than the PSO's best in 159 of 210 comparisons (105 instances × 2 objectives) and equal in 51, and never worse. Against the same best known front, the mean relative hypervolume deficit (RHD) was 2.3 % for TJIT-MA and 54 % for the PSO. The 15 runs that do not dominate every benchmark point are on five 20-job instances.

Results are stable across runs: the coefficient of variation of the best $C_{\max}$ over the 10 runs of an instance is 0.22 % on average (0.46 % for the best $T_{\max}$). A run takes about 17 s at 10 jobs and 65 s at 200 jobs.

Full tables and figures are in `runs/tjitma/iise/benchmark/`, and every run's fronts, figures and Gantt charts are under `runs/tjitma/iise/`.

## 7. Folder layout

```text
Project1/
  README.md               this file
  docs/                   Algorithm_Guide.pdf (+ its HTML source)
  Algorithm_Design.md     design notes, derivations, evidence
  code/                   implementation; see code/README.md for how to run everything
    common/               shared engine: TJIT (evaluator.py), STBC (stbc.py), CCBN (moves.py),
                          tabu.py, pareto.py, ls.py, runner.py, benchmark.py, plots.py
    tjitma/               TJIT-MA: algorithm.py, config.py (settings), run.py
    doe/                  design of experiments (pilot, screening, confirmation, selection)
    milp/                 exact Pareto fronts for small instances (HiGHS)
  instances/              calibration/ (G1-G6), holdout_provisional/, iise/ (official set, from Data/)
  results/                DOE results (tables, figures, selection.json)
  runs/                   algorithm runs: runs/<alg>/<TAG>/<Class>/<n>Jobs/<instance>/ (seeds/ + best-seed outputs)
```
