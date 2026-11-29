# TJIT-ABAC: Algorithm Design

**TJIT-ABAC** (Thermal Just-In-Time Artificial Bee–Ant Colony) approximates the Pareto front of the makespan $C_{\max}$ and the maximum tardiness $T_{\max}$ for a two-stage hybrid flow shop: unrelated parallel machines (Stage 1) feed one capacitated batch chamber (Stage 2), and every job must enter the chamber within a job-specific waiting limit derived from its cooling rate (PCB burn-in).

It is the Project 2 algorithm of the graduate heuristics course. Project 2 must use particle swarm optimization, ant colony optimization (ACO) or GRASP. **TJIT-ABAC qualifies through its ant colony**: a MAX–MIN co-batching pheromone per hive that learns which jobs belong in the same batch and when, and an ant that rebuilds windows of batches step by step with the classical random-proportional rule $\tau^\alpha\eta^\beta$ (in the learned repack and in the scouts of the makespan-end hive). Section 2.3 explains how these parts make up a full ACO component.

The Project 1 algorithm of the same team was **TJIT-MA**, a memetic algorithm. TJIT-ABAC reuses four of its building blocks unchanged in substance: the **batch-plan representation**, the **exact TJIT decoder**, the **STBC construction heuristic** and the **critical-path moves** (with their machine rule). Everything else in this document is part of the bee–ant colony built around them.

The code is in [`../code/abac/`](../code/abac/). Every parameter and its tuned value is in [`config.py`](../code/abac/config.py) (`ABACParams`), and the main loop is in [`colony.py`](../code/abac/colony.py). This document follows the code. Where the code and an earlier text disagree, the code wins.

---

## Contents

1. [Problem and notation](#1-problem-and-notation)
2. [Design principles and the two colonies](#2-design-principles-and-the-two-colonies)
3. [Architecture](#3-architecture)
4. [Components in detail](#4-components-in-detail)
   - 4.1 [Representation](#41-solution-representation-batch-plan)
   - 4.2 [TJIT decoder](#42-thermal-just-in-time-tjit-decoder)
   - 4.3 [STBC and the initial food sources](#43-stbc-and-the-initial-food-sources)
   - 4.4 [Hives, regions and queens](#44-hives-regions-and-queens)
   - 4.5 [Front-directed candidate list](#45-the-front-directed-candidate-list)
   - 4.6 [Exact pruning rules](#46-exact-pruning-rules)
   - 4.7 [Seen-plan memory](#47-seen-plan-memory-and-canonical-keys)
   - 4.8 [Employed bees, queen transplant and the bee step](#48-employed-bees)
   - 4.9 [Acceptance rule and repairs](#49-acceptance-rule-and-repairs)
   - 4.10 [Onlooker bees](#410-onlooker-bees)
   - 4.11 [Co-batching memory](#411-the-co-batching-memory-the-ants-pheromone)
   - 4.12 [Learned repack](#412-the-learned-repack)
   - 4.13 [Mating flights](#413-mating-flights)
   - 4.14 [Scouts and the abandonment limit](#414-scouts-and-the-abandonment-limit)
   - 4.15 [Pareto archive](#415-pareto-archive)
   - 4.16 [Stopping and verification](#416-stopping-criterion-and-verification)
5. [Parameters](#5-parameters)
6. [Origins of the ideas](#6-origins-of-the-ideas)
7. [References](#7-references)

---

## 1. Problem and notation

### 1.1 The thermal test line

A set of boards (jobs) is first tested one at a time on one of $m$ unrelated parallel test stations (Stage 1). The boards are then tested in batches in one environmental chamber (Stage 2). The chamber holds boards up to its capacity $Q$. A batch runs as long as its longest board. A board leaves Stage 1 at temperature $T_0$ and cools exponentially at its own rate $\lambda_j$. The chamber test is valid only if the board enters the chamber at or above $T_{\min}$. This gives every job its own maximum wait between the two stages.

### 1.2 Notation

| Symbol | Meaning |
|---|---|
| $J=\lbrace 1,\dots,n\rbrace$ | jobs (boards) |
| $M=\lbrace 1,\dots,m\rbrace$ | unrelated parallel Stage 1 machines |
| $p_{jm}$ | Stage 1 processing time of job $j$ on machine $m$; $\underline{p}_j=\min_m p_{jm}$ |
| $p^2_j$ | chamber (Stage 2) time of job $j$ |
| $s_j$ | size of job $j$ in the chamber |
| $Q$ | chamber capacity |
| $d_j$ | due date of job $j$ |
| $T_0,\ T_{\min},\ \lambda_j$ | exit temperature, lowest valid entry temperature, cooling rate of job $j$ |
| $W_j$ | maximum wait of job $j$ between Stage 1 and the chamber, Eq. (1) |
| $\pi=(B_1,\dots,B_K)$ | a batch plan: an ordered list of $K$ batches; $B_k$ is a set of (job, machine) pairs |
| $P_k=\max_{j\in B_k}p^2_j$ | chamber time of batch $k$ |
| $D_k=\min_{j\in B_k}d_j$ | due date of batch $k$ |
| $t_k,\ A_k=t_k+P_k$ | start and completion of batch $k$ in the chamber |
| $C^1_j$ | Stage 1 completion of job $j$ |
| $C_j=A_{k(j)}$ | completion of job $j$, where $k(j)$ is the batch that holds $j$ |
| $\mathcal{A}$ | the Pareto archive; $E=200{,}000$ the evaluation budget, $e$ the evaluations used |

### 1.3 Waiting (thermal) constraint

A job that waits $w$ time units enters the chamber at $T_0e^{-\lambda_j w}$. The condition $T_0e^{-\lambda_j w}\ge T_{\min}$ gives the waiting limit:

$$
t_{k(j)}-C^1_j\;\le\;W_j=\frac{\ln\left(T_0/T_{\min}\right)}{\lambda_j}\qquad\forall j\in J. \tag{1}
$$

The other constraints are standard. Each job is processed once on one Stage 1 machine. A machine processes one job at a time. Every batch satisfies $\sum_{j\in B_k}s_j\le Q$. A batch starts only after all its jobs have finished Stage 1 and the previous batch has left the chamber ($t_k\ge A_{k-1}$, with $A_0=0$).

### 1.4 Objectives

Both objectives are minimized:

$$
C_{\max}=\max_{j}C_j=A_K,\qquad T_{\max}=\max_{j}\max\left(0,\,C_j-d_j\right)=\max_k\left(A_k-D_k\right)^+ . \tag{2}
$$

The objectives conflict. Full batches of jobs with similar chamber times, sequenced for throughput, give a low $C_{\max}$ but delay urgent jobs. Expediting urgent jobs leaves the chamber partly empty or puts short jobs into long batches. The algorithm returns an approximation of the Pareto front of non-dominated $(C_{\max},T_{\max})$ pairs, and every returned plan is feasible.

### 1.5 Lower bounds

The lower bounds scale the deposits of the co-batching memory (Section 4.11). They are computed once per instance ([`instance.py`](../code/abac/instance.py)):

$$
LB_C=\max\Big(\tfrac{1}{m}\textstyle\sum_j\underline{p}_j+\min_j p^2_j,\;\ \min_j\underline{p}_j+L_2,\;\ \max_j(\underline{p}_j+p^2_j)\Big),\qquad
LB_T=\max_j\max\left(0,\ \underline{p}_j+p^2_j-d_j\right),
$$

where $L_2$ is the chamber load bound. To compute it, the jobs are sorted by decreasing $p^2_j$ and their sizes are poured, fractionally, into consecutive chunks of capacity $Q$. Each chunk adds the chamber time of the job that opens it.

---

## 2. Design principles and the two colonies

### 2.1 Design principles

1. **Feasible and exact by construction.** A food source is a batch plan, and the TJIT decoder turns it into an exact schedule. Every move checks capacity and the thermal slack of the cells it changes when the move is generated. The search therefore never evaluates an infeasible plan and needs no penalties and no infeasibility repair.
2. **Organized by the front.** The two objectives are set by different parts of a schedule: the makespan by the chamber's critical path, the maximum tardiness by one late batch. The colony is therefore divided by front position into three hives, three archive regions, three queens and three memories: one for the $C_{\max}$ end, one for the knee and one for the $T_{\max}$ end.
3. **Learn to steer, not to build.** The ants' memory does not build plans from scratch, which is costly and rarely beats local search. It guides one move, the learned repack, which rebuilds a window of an existing plan and is kept only if it helps.
4. **Charge every evaluation.** Every new plan the decoder times costs one unit of the budget, whichever component produced it. Plans evaluated before are skipped at no cost. Moves that provably cannot improve either objective are pruned before they are evaluated.

### 2.2 The two colonies: bees search, ants learn

The **bee colony searches**. It holds $SN=15$ food sources (batch plans), changes them with targeted moves, decides which changes to keep, recombines hives through queens and mating flights, and restarts stagnant sources with scouts.

The **ant colony learns**. Each hive has a co-batching memory that records which jobs end up in the same batch, and at what relative start time, in the best plans of the hive's region of the front and in the moves its bees accept. An ant uses this memory to rebuild windows of plans.

The two colonies meet in the **learned repack**: a bee of the $C_{\max}$-end hive hands a window of its plan to an ant, and the ant repacks it into fewer, fuller batches.

### 2.3 Why an ant colony component (and why it makes TJIT-ABAC an ACO algorithm)

On large instances the chamber sets the makespan. The sum of the batch times is close to $C_{\max}$, so **one batch fewer is worth more than any small change in job order**. Freeing a batch requires several jobs to move among several batches at once. The bee moves change one job, or one block of batches, at a time. The only bee move that removes a batch merges two adjacent batches whose loads fit, which is rare when the batches are nearly full. The batching literature shows that ants are good at exactly the missing skill: they learn which jobs belong together and fill batches to capacity (Levine & Ducatelle, 2004; Jia & Leung, 2015; Zheng et al., 2019). It also shows their weakness: a full construction for every solution is expensive. TJIT-ABAC therefore uses ants for one thing only, rebuilding a window of an existing plan.

The ant component has all the defining ingredients of ACO (Dorigo et al., 1996; Dorigo & Gambardella, 1997; Stützle & Hoos, 2000):

| ACO ingredient | In TJIT-ABAC | Section |
|---|---|---|
| Pheromone trails on solution components | job-pair grouping trails $\tau_{ij}$ and job × start-time trails $\theta_{jq}$, in a $C_{\max}$ layer and a $T_{\max}$ layer, one memory per hive | 4.11 |
| Pheromone update by solution quality | deposits from the archive points of each hive's region (weighted by quality relative to the lower bounds) and from every accepted move; evaporation $\rho=0.3$ | 4.11 |
| Trail limits (MAX–MIN Ant System) | $\tau_{\max}=1/\rho$, $\tau_{\min}=\tau_{\max}/(2n)$, trails start at $\tau_{\max}$ | 4.11 |
| Probabilistic step-by-step construction $\propto\tau^\alpha\eta^\beta$ | the ant opens a batch with a seed job and fills it job by job, $\alpha=1$, $\beta=4$, with a candidate list and exact feasibility | 4.12 |
| Ants combined with local search | the ant's plan is judged by the bees' acceptance rule and followed by a repair; the ant also rebuilds C-end scouts | 4.12, 4.14 |

Three parts of TJIT-ABAC use this component: the **MAX–MIN co-batching memory**, the **ant rebuild in the learned repack** (C-end employed bees, probability $p_{\text{repack}}=0.2$), and the **ant rebuild in the C-end scouts**. In an ablation the same rebuild with uniform trails (no learning) gave no significant gain. The benefit therefore comes from the learned pheromone, not from the rebuild alone.

### 2.4 Concept mapping

| Concept | In TJIT-ABAC |
|---|---|
| Food source | a batch plan (4.1), timed exactly by the TJIT decoder (4.2) |
| Nectar | the objective vector $(C_{\max},T_{\max})$; sources are compared by Pareto dominance |
| Hive | one of three groups of five sources, re-formed every cycle by front position: C-end, knee, T-end |
| Queen | the archive point of the hive's region with the largest exclusive hypervolume contribution |
| Employed bee | one per source and cycle: learned repack (C-end hive), queen transplant, or a bee step on a candidate list |
| Onlooker bee | chooses a source by Pareto rank, crowding and recent success, then makes the same bee step |
| Scout bee | rebuilds a source after $\max(40,2n)$ failed trials, starting from a gap in the archive |
| Drone, brood, worker | the best source of another hive; the queen with a block of the drone's batches; a short improving search on the brood |
| Pheromone | the co-batching memory of each hive: job-pair grouping trails and start-time trails in a C layer and a T layer |
| Ant | the rebuild of a window of batches, guided by the memory of the C-end hive |
| Colony memory | one shared Pareto archive; every evaluated plan is offered to it |

---

## 3. Architecture

### 3.1 Layers and modules

TJIT-ABAC is built in six layers. Each layer uses only the layers below it, with one exception: the colony control reads the archive to elect queens and to place plans on the front.

| Layer | Module | Responsibility |
|---|---|---|
| Problem data | [`instance.py`](../code/abac/instance.py), [`excel.py`](../code/abac/excel.py) | read an instance; windows $W_j$; lower bounds $LB_C$, $LB_T$ |
| | [`construct.py`](../code/abac/construct.py) | STBC (priority views EDD, LPT, TIGHT, BLEND), randomized STBC, random feasible plans |
| Evaluation | [`decoder.py`](../code/abac/decoder.py) | TJIT sweep, cell slack, incremental decoding, critical paths |
| | [`plan.py`](../code/abac/plan.py) | batch plans (immutable tuples) and helpers |
| | [`verify.py`](../code/abac/verify.py) | independent check of every returned plan |
| Colony memory | [`archive.py`](../code/abac/archive.py), [`pareto.py`](../code/abac/pareto.py) | sorted Pareto archive; dominance, sorting, crowding, hypervolume contributions |
| Learning (ants) | [`pheromone.py`](../code/abac/pheromone.py), [`memory.py`](../code/abac/memory.py) | MAX–MIN trails; the per-hive memory and its updates |
| | [`ant.py`](../code/abac/ant.py), [`repack.py`](../code/abac/repack.py) | the ant's construction of a window; window choice; learned repack |
| Move generation | [`moves.py`](../code/abac/moves.py), [`targeted.py`](../code/abac/targeted.py) | move generators, candidate list, partner choice, targeted C-moves, repairs D10 and D11 |
| | [`pruning.py`](../code/abac/pruning.py) | plan view, exact pruning rules, sampled swaps and relocations, machine rule |
| | [`hive.py`](../code/abac/hive.py) | regions, queens, transplant, repairs 10–12, hive filters, scout targets, directed rebuild, canonical keys |
| Colony control (bees) | [`colony.py`](../code/abac/colony.py) | food sources, the bee phases, mating, scouts, the main loop (`run_abac`) |
| | [`config.py`](../code/abac/config.py), [`runner.py`](../code/abac/runner.py) | parameters (tuned defaults); batch runs and result files |

### 3.2 Data structures

Plans are immutable and hashable. A source, the archive and a memory deposit can all refer to the same plan without copying it.

| Structure | Contents | Used by |
|---|---|---|
| Batch plan | a tuple of batches; a batch is a tuple of (job, machine) pairs sorted by job | every layer |
| Schedule | $C_{\max}$, $T_{\max}$, feasibility; per batch $t_k,P_k,A_k,D_k$, the arc that set $t_k$ (`mstar`), the cells with $(E,R,\sigma,\text{work},\text{held})$; the decoder state $(R,A)$ before every batch and the running lateness | decoder, moves, memory |
| Lazy schedule | objectives of an evaluated plan; the full schedule is built (from the same base and $k_{\min}$) only if something asks for it | every evaluation |
| Plan view | a schedule with its $C_{\max}$ path, the critical tardy batch $k^\star$, its urgent job $u$ and the path to $k^\star$; job → (batch, machine); per batch: cells, load, longest job, earliest-due job | candidate list, pruning, repairs, repack |
| Food source | plan, schedule, hive, trial counter, success record of the last 10 trials, origin | bee phases |
| Context | instance, parameters, evaluation counter, archive, set of seen canonical keys, clock | every evaluation |
| Archive | parallel lists of $C$, $T$ and plans sorted by $C$; a version counter | queens, regions, front position $\rho$, scouts, memory |
| Queens | one archive entry per hive | transplants, mating |
| Hive memory | one pheromone per hive, the archive version last learned from, one-evaporation-per-cycle flags, a cache of decoded archive plans | learning layer |
| Pheromone | grouping trails $\tau^L$ ($n\times n$) and start-time trails $\theta^L$ ($n\times 10$) for $L\in\lbrace C,T\rbrace$, their summation reading $\tilde\theta^L$, $\tau_{\min}$, $\tau_{\max}$ | repack, C-end scouts |

### 3.3 Information flow

Three loops run through the colony, and they share one budget:

- **Evaluation loop** (sources → decoder → archive). A bee turns its source into candidate plans. The decoder times them and returns their objectives, which decide acceptance. Every evaluated plan is offered to the archive.
- **Guidance loop** (archive → regions and queens → sources). Every cycle the archive is cut into regions, and each region elects a queen. Queens feed their hives through block transplants and mating flights. The archive also places each plan on the front (its position sets the mix of moves) and shows scouts where the front has gaps.
- **Learning loop** (archive and accepted moves → memory → repack). Each hive's memory learns from the archive points of its region and from the batches its bees' accepted moves create. The C-end memory guides the ant that rebuilds a window, and the rebuilt plan goes back through the decoder like any other candidate.

The memory itself costs no evaluation. It reads only plans that were already evaluated, and its updates draw no random numbers.

### 3.4 The main cycle

```mermaid
flowchart TD
    A["Initial food sources (SN = 15): deterministic, randomized and perturbed STBC plans, random feasible plans; every evaluated plan is offered to the archive"] --> B
    B["Start of cycle: rank sources by (Cmax, Tmax) and split them into 3 hives; cut the archive into 3 regions; elect one queen per region"] --> C
    C{"Employed bee of each source: C-end hive and U < p_repack = 0.2?"}
    C -- yes --> D["Learned repack: an ant rebuilds a window around the most wasteful critical batch"]
    C -- no --> E{"queen available and U < p_queen(e/E)?"}
    E -- yes --> F["Queen block transplant, then one repair"]
    E -- no --> G["Bee step: front-directed list of Lc = 4 candidates; hive filter (ends) or partner bias (knee); up to 3 evaluations"]
    D --> H["Acceptance rule; if accepted: trial = 0, memory deposit, one repair"]
    F --> H
    G --> H
    H --> I["Onlooker bees: 8 picks by roulette on rank, crowding and recent success; bee step with up to 2 evaluations"]
    I --> J{"cycle divisible by 5?"}
    J -- yes --> K["Re-elect queens; mating flights: 2 drones per queen, 5 worker steps per brood; best brood replaces the worst source of the hive"]
    J -- no --> L
    K --> L["Scouts: every source with trial >= max(40, 2n) is rebuilt from an archive gap (C-end: ant rebuild) or, with p = 0.1, as a randomized STBC plan"]
    L --> M["Memory update: if the archive changed, each hive learns from the points of its region; refresh the start-time readings"]
    M --> N{"budget spent?"}
    N -- no --> B
    N -- yes --> O["Verify every archived plan independently; return the archive"]
```

*The budget is checked inside every evaluation, so the run stops the moment the 200,000th evaluation is used, wherever that happens.*

**Algorithm 1: TJIT-ABAC** ([`colony.py`](../code/abac/colony.py), `run_abac`)

```text
Input : instance; ABACParams (Section 5); budget E
Output: archive A (approximate Pareto front), every plan verified

 1  A ← ∅; Seen ← ∅; e ← 0                         # archive, seen keys, evaluations used
 2  limit ← max(limit_trials, ceil(limit_factor · n))   # = max(40, 2n)
 3  X ← InitialSources()                           # Section 4.3
 4  every trail of the three hive memories ← τ_max # Section 4.11
 5  AssignHives(X)
 6  cycle ← 0
 7  while e < E:                                   # also stops inside any phase when e = E
 8      cycle ← cycle + 1
 9      AssignHives(X); Q ← ElectQueens(A)         # Section 4.4
10      for each source x in X:                    # employed phase
11          if hive(x) = C-end and U(0,1) < p_repack: LearnedRepack(x)      # 4.12
12          else: EmployedBee(x)                                            # 4.8
13      w_i ← onlooker weight of every source (Eq. 13)
14      repeat round(onlooker_ratio · SN) = 8 times:                        # onlooker phase
15          draw x with probability w_x / Σ w; BeeStep(x, partner(x), best_of = 2)
16      if cycle mod mating_every = 0:
17          Q ← ElectQueens(A); MatingFlights(Q)                            # 4.13
18      for each source x with trial(x) ≥ limit: Scout(x)                   # 4.14
19      UpdateMemories(A)                                                   # 4.11
20  verify every plan of A independently; return A                          # 4.16
```

### 3.5 The evaluation pipeline

Every plan the colony considers, from any phase, goes through the same pipeline ([`colony.py`](../code/abac/colony.py), `Context.evaluate`). Its stages are ordered by cost, so most candidates are discarded before the one costly step, the decode.

```mermaid
flowchart LR
    G["Generate a candidate: C-, T- or R-move, queen transplant, learned repack, brood, worker step, scout"] --> F
    F{"Rules 1-2: capacity and cell slack (checked when the move is built)"}
    F -- fails --> X1["never built"]
    F -- passes --> P{"Rules 3-6 (swaps, relocations): can a path element shrink? identical jobs?"}
    P -- cannot improve --> X2["pruned, no cost"]
    P -- may improve --> S{"Rules 7-9: canonical key already in Seen?"}
    S -- yes --> X3["skipped at no cost; the bee takes its next candidate"]
    S -- no --> BU{"budget left?"}
    BU -- no --> STOP["stop the run"]
    BU -- yes --> D["Incremental TJIT decode from the first changed batch; charge 1 evaluation; add the key to Seen"]
    D --> AR["Offer (Cmax, Tmax) to the archive: enters unless weakly dominated"]
    AR --> AC{"Acceptance rule (Eq. 12)"}
    AC -- accepted --> R["replace the source; trial = 0; memory deposit; one repair"]
    AC -- rejected --> T["trial = trial + 1"]
```

The early stages do most of the filtering. In a 20-job example run (200,000 evaluations), 67,980 candidate plans were found in the seen set and skipped at no cost, about a third as many as the plans that were decoded.

### 3.6 Life cycle of a food source

```mermaid
stateDiagram-v2
    [*] --> Active: born (initial STBC plan, scout, or brood)
    Active --> Active: move accepted (trial = 0) or rejected (trial + 1)
    Active --> Stagnating: trial >= limit / 2
    Stagnating --> Active: move, transplant or repack accepted (trial = 0)
    Stagnating --> Abandoned: trial >= limit = max(40, 2n)
    Abandoned --> Active: scout rebuild (new food source, empty success record)
```

A **stagnating** source receives path moves only (random share $\varepsilon_r=0$), which is the neighbourhood shrinking of the Bees Algorithm. Its last trials are spent on the moves most likely to help. Independently of these states, the source's hive is reassigned at the start of every cycle from its rank on the front.

### 3.7 Cost per operation and one cycle at a glance

| Operation | Evaluations | Notes |
|---|---|---|
| Initial sources | about 12 + 15 + 3–12 | the 12 deterministic STBC plans; each plan that becomes a source (re-evaluated when added); each step of a perturbation |
| Employed bee (bee step) | 1–3 | the next candidate is tried only if the previous one was rejected |
| Onlooker bee | 1–2 | the same bee step, best of 2 |
| Queen transplant | 1 + 1 | the child, then one repair of it |
| Repair after an accepted move | 1 | only the first repair candidate; kept if it weakly dominates |
| Learned repack | 1 | the ant's rebuild costs nothing until the rebuilt plan is decoded |
| Mating flight (per queen) | up to 2 × (1 + 5) | two broods, five worker steps each |
| Scout | 1 | the rebuilt plan |
| Plan seen before | 0 | skipped |
| Memory update, queen election, re-decoding an archived plan | 0 | they re-read plans that were already charged |

With the tuned settings a cycle costs about 35–55 evaluations, so a run completes roughly 3,700–5,800 cycles. In the 20-job example run (`20Jobs_Instance1_Moderate`, seed 4101, 4,300 cycles) the budget split was: bee steps of employed bees 45.8 %, transplants and their repairs 13.2 %, repairs after moves 1.1 %, learned repacks 2.1 %, onlookers 31.9 %, mating flights 5.4 %, scouts 0.6 %. The memory used no evaluations.

Measured run time per run (147 official instances × 10 seeds, 200,000 evaluations, 24 runs at once on one workstation): 21.0 s at 10 jobs, 19.8 s at 20, 24.6 s at 50, 32.6 s at 100 and 49.1 s at 200 jobs. That is about 100 µs per evaluation at 10–20 jobs and 246 µs at 200 jobs. The cost of an evaluation grows far more slowly than the instance size because of incremental decoding, lazy schedules and pruning before evaluation.

---

## 4. Components in detail

Notation in the pseudocode: $U$ is a fresh uniform random number on $[0,1)$, `hive(x)` is 0 (C-end), 1 (knee) or 2 (T-end), and `Q[h]` is the queen of hive $h$.

### 4.1 Solution representation: batch plan

*Reused from TJIT-MA (Project 1).*

**Purpose.** A food source is a **batch plan** $\pi=(B_1,\dots,B_K)$: an ordered list of batches that together hold every job exactly once, each within capacity, with a Stage 1 machine for every job. The position of a batch is its place in the chamber sequence. The jobs of batch $k$ on machine $m$ form a **cell** $(k,m)$, the unit on which the thermal constraint is checked. The plan holds no Stage 1 sequence and no times, because the decoder derives them exactly.

**Properties the search relies on.**
- Its genes are the decisions that set both objectives: grouping (batch times and chamber load), batch order (tardiness) and machines (Stage 1 readiness).
- A move changes only the batches it touches. Unchanged batches keep their object identity, so the decoder finds the first changed batch $k_{\min}$ and re-sweeps from there.
- Feasibility is local. Capacity is a property of one batch and the thermal limit a property of one cell, so a move can be checked where it acts.
- $K$ is not fixed. Merges, splits, new batches, repairs and the learned repack change it.

**Data structure.** `tuple` of batches; a batch is a `tuple` of `(job, machine)` pairs sorted by job ([`plan.py`](../code/abac/plan.py)).

### 4.2 Thermal Just-In-Time (TJIT) decoder

*Reused from TJIT-MA (Project 1); incremental evaluation, lazy schedules and caching were added for TJIT-ABAC.*

**Purpose.** Time a plan exactly so that every Stage 1 cell finishes as late as its batch allows (just in time). Every job then enters the chamber inside its window, and the chamber is never delayed by holding a cell back.

**Cell slack.** Within cell $(k,m)$ the jobs run back to back in **decreasing $W_j+p_{jm}$**. An adjacent-exchange argument shows that this order maximizes the cell's slack. With $a_j$ the work processed after job $j$ in its cell:

$$
\sigma_{km}=\min_{j\in(k,m)}\left(W_j-a_j\right),\qquad w_{km}=\sum_{j\in(k,m)}p_{jm}. \tag{3}
$$

The cell may finish up to $\sigma_{km}$ before its batch starts. The cell is feasible if and only if $\sigma_{km}\ge 0$. Slack depends only on the cell's own jobs and machine. Removing jobs can only raise it, and adding jobs can only lower it.

**Sweep.** Let $R_m$ be the time machine $m$ finishes its previous cell. The batches are swept in plan order:

$$
E_{km}=R_m+w_{km},\qquad t_k=\max\Big(A_{k-1},\ \max_{m}E_{km}\Big),\qquad R_m\leftarrow\max\left(E_{km},\ t_k-\sigma_{km}\right),\qquad A_k=t_k+P_k. \tag{4}
$$

A batch starts as soon as the chamber is free and every cell is ready. A cell that could finish earlier than $t_k-\sigma_{km}$ is deliberately **held** so that its jobs do not cool below $T_{\min}$. This planned idle time is what distinguishes TJIT timing from as-soon-as-possible timing. Then $C_{\max}=A_K$ and $T_{\max}=\max_k(A_k-D_k)^+$.

**Critical paths.** Backtracking the maxima of Eq. (4) from $A_K$ gives the critical path of the makespan:

$$
C_{\max}=\sum_{k\in\mathcal{B}^\star}P_k+\sum_{(k,m)\in\Omega^\star}w_{km}-\sum_{(k,m)\in\Pi^\star}\sigma_{km}, \tag{5}
$$

where $\mathcal{B}^\star$ is the set of batches whose chamber time lies on the path, $\Omega^\star$ the cells whose Stage 1 work lies on it, and $\Pi^\star$ the held cells on it (a held cell continues the path at its batch start). The same backtrack from the **critical tardy batch** $k^\star=\arg\max_k(A_k-D_k)$ gives the path that sets $T_{\max}$. The **urgent job** $u$ is the job of $k^\star$ with the earliest due date. The moves of Section 4.5 aim at these two paths: a change off both paths cannot improve either objective (Section 4.6).

**Algorithm 2: Evaluate (incremental TJIT decoder)** ([`decoder.py`](../code/abac/decoder.py), `objectives`, `decode`; [`colony.py`](../code/abac/colony.py), `Context.evaluate`)

```text
Input : plan π; optionally an evaluated base plan and its first changed batch k_min
Output: (Cmax, Tmax, feasible), whether π entered the archive; the full schedule only on demand

 1  if e ≥ E: stop the run (BudgetSpent)
 2  e ← e + 1; Seen ← Seen ∪ {key(π)}
 3  if a base is given and k_min > 0: restore (R, A, late) from the base's state before batch k_min
 4  else: R_m ← 0 for all m; A ← 0; late ← −∞; k_min ← 0
 5  for k = k_min … K−1:
 6      for each cell (k, m): σ_km, w_km from Eq. (3)   # cached per (jobs, machine)
 7      t ← max(A, max_m (R_m + w_km))                  # chamber free and every cell ready
 8      for each cell (k, m): R_m ← max(R_m + w_km, t − σ_km)  # hold a cell that would cool
 9      A ← t + P_k; late ← max(late, A − D_k)
10  Cmax ← A; Tmax ← max(0, late)
11  entered ← feasible and A.offer((Cmax, Tmax), π)
12  return a lazy schedule (objectives now; cells, states and paths built only if a source keeps π)
```

**Parameters.** None.

**Cost.** One evaluation per call. The work is proportional to the batches from $k_{\min}$ on: a move near the end of a 200-job plan costs a fraction of a full decode. Cell slacks and per-batch facts are cached by identity. A full schedule, needed for the plan view and the critical paths, is built only for plans a source keeps. Re-decoding a plan that was already charged (queens, archive plans for the memory) is free.

### 4.3 STBC and the initial food sources

*STBC is reused from TJIT-MA (Project 1).*

**Purpose.** Start the colony from a few strong plans, many diverse ones and some perturbed copies of the strong ones.

**Synchronized Thermal Batch Construction (STBC)** ([`construct.py`](../code/abac/construct.py)) builds a plan one batch at a time while simulating the TJIT timeline $(R,A)$, so every decision sees real times. Jobs are ranked by a **priority view**:

| View | Order |
|---|---|
| EDD | increasing $d_j$ |
| LPT | decreasing $p^2_j$ |
| TIGHT | increasing $W_j$ |
| BLEND($\omega$) | increasing $\omega\,r^{\text{LPT}}_j+(1-\omega)\,r^{\text{EDD}}_j$ (ranks in the two views) |

```text
STBC(view, γ, ω; optional rng, top_r)
 1  U ← jobs in the order of the view; R_m ← 0; A ← 0; π ← ()
 2  while U ≠ ∅:
 3      e_j ← min_m (R_m + p_jm) for j in U
 4      ready ← jobs of U with e_j ≤ A + p̄1        # p̄1 = mean Stage 1 time
 5      seed ← first of ready (else the job of U with the smallest e_j)
 6              [randomized: one of the first 3; machine one of the 2 best]
 7      open batch B = {seed} on its best machine (machine rule, Section 4.5)
 8      loop:
 9          r0, P0, L0 ← ready time, chamber time and lateness (r0 + P0 − D)^+ of B
10          for j among the first 2Q jobs of U with s(B) + s_j ≤ Q and a feasible machine m:
11              c_j ← (r1 − r0) + max(0, p2_j − P0)          # delay + chamber-time increase
12              if view ∈ {EDD, BLEND}: c_j ← c_j + (L1 − L0)  # increase in batch lateness
13              keep j if c_j ≤ γ · p2_j
14          if nothing kept: break
15          add the kept job with the smallest c_j [randomized: one of the 3 best]
16      close B with one TJIT step (Eq. 4); append it to π
17  return π
```

A small $\gamma$ builds many tight batches, and a large $\gamma$ fewer and fuller ones.

**Initial sources** (`_init_sources` in [`colony.py`](../code/abac/colony.py)):

| Source | Number (SN = 15) | How it is built |
|---|---|---|
| Deterministic STBC | up to $\lfloor SN/3\rfloor=5$ | the non-dominated plans among the 12 deterministic plans: views EDD, LPT, TIGHT and BLEND with $\omega\in\lbrace 0.25,0.5,0.75\rbrace$, each with $\gamma\in\lbrace 0.5,1.0\rbrace$; all 12 are evaluated |
| Randomized STBC | up to $\mathrm{round}(0.5\,SN)=8$ | random view, $\gamma\sim U(0.4,1.0)$, $\omega\sim U(0.2,0.8)$, top-3 random choices |
| Perturbed STBC | up to $\mathrm{round}(0.2\,SN)=3$ | a random deterministic plan changed by 1–4 random feasible R-moves, each evaluated |
| Random feasible | the rest | random job order; next-fit batching (a new batch when full or with probability 0.3); a random machine that keeps the cell feasible |

Duplicate plans are rejected (5q + 5 tries per group, 10 SN for the random plans). Only on tiny instances, where too few distinct plans exist, are copies allowed. Every source starts with trial counter 0 and an empty success record.

**Cost.** About 30–45 evaluations in total (Section 3.7).

### 4.4 Hives, regions and queens

**Purpose.** Organize the colony by front position, so that each hive works on its own end of the front under the guidance of the most valuable archive point there.

**Hive assignment.** At the start of every cycle the sources are sorted lexicographically by $(C_{\max},T_{\max})$. The source of rank $r$ (from 0) goes to hive

$$
h(r)=\min\left(H-1,\ \left\lfloor rH/SN\right\rfloor\right),\qquad H=3. \tag{6}
$$

Hive 0 holds the five sources at the makespan end (**C-end**), hive 2 the five at the tardiness end (**T-end**) and hive 1 the **knee**. Because the split is redone every cycle, a source that moves along the front changes hive with it.

**Regions.** The archive (sorted by $C$) is cut into $H$ regions of equal $C_{\max}$ width $\delta=(C_{\text{last}}-C_{\text{first}})/H$. A point with makespan $c$ lies in region $\min\left(H-1,\lceil(c-C_{\text{first}})/\delta\rceil-1\right)$, and the first point lies in region 0, so a point on a boundary goes to the lower region.

**Queens.** The queen of a region is its point with the largest **exclusive hypervolume contribution**. With the front sorted by $C$ and normalized by its own extent, $x_i=(C_i-C_0)/(C_{N-1}-C_0)$ and $y_i=(T_i-T_{N-1})/(T_0-T_{N-1})$, and with the reference value $1.1$ beyond each extreme:

$$
\Delta_i=\left(x_{i+1}-x_i\right)\left(y_{i-1}-y_i\right),\qquad x_N=1.1,\quad y_{-1}=1.1 \tag{7}
$$

(a single-point front has $\Delta_0=1$). Ties go to the point with the smaller index. An empty region takes the archive point nearest its centre. The queen is the point whose loss would shrink the dominated area the most, which makes it a well-placed, isolated point rather than a crowded one. Queens are re-elected every cycle and again before each mating flight.

**Hive order.** Inside hive $h$, sources are ranked by the hive's own preference. Mating flights use this order to pick drones and the source a brood replaces. The C-end hive uses lexicographic $(C,T)$, the T-end hive $(T,C)$, and the knee the Euclidean distance to the archive's ideal point, normalized by the archive's extent (ties broken by $C$, then $T$).

**Algorithm 3: AssignHives and ElectQueens** ([`colony.py`](../code/abac/colony.py) `_assign_hives`; [`hive.py`](../code/abac/hive.py) `elect_queens`)

```text
AssignHives(X):
 1  sort X by (Cmax, Tmax, id); for r = 0 … SN−1: hive(X[r]) ← min(H−1, ⌊r·H/SN⌋)

ElectQueens(A):
 2  Δ ← exclusive hypervolume contribution of every point of A (Eq. 7)
 3  δ ← (C_last − C_first)/H
 4  for h = 0 … H−1:
 5      I_h ← points of A in region h
 6      Q[h] ← argmax_{i ∈ I_h} Δ_i   if I_h ≠ ∅   else the point nearest C_first + (h + ½)δ
 7  return Q
```

**Parameters.** `hives` $H=3$ (fixed by design).
**Cost.** No evaluations; $O(N)$ for an archive of $N$ points.

### 4.5 The front-directed candidate list

*The C- and T-move generators and the machine rule extend the critical-path moves of TJIT-MA (Project 1). The pools, the position-dependent mix and the targeted moves are new in TJIT-ABAC.*

**Purpose.** Give a bee a short list of feasible moves aimed at the objective in which its plan has the most room to improve.

**Move pools** ([`moves.py`](../code/abac/moves.py) `generate`). Every draw first picks a generator by the shares below. Each slot gets up to `max_tries` = 6 attempts. Sampled swaps take up to 80 random tries and sampled relocations up to 60 (both scaled by `sample_tries` = 1).

| Pool | Generators (share of the pool's draws) |
|---|---|
| **C-moves** (makespan path) | with probability $c_{\text{extra}}=0.15$ a **targeted move** (one of three, uniformly). Otherwise: pruned swap (40 %), pruned relocation (25 %), merge a critical batch with its predecessor or successor (13 %), unpin a held cell on the path (12 %), move a critical batch one place earlier or later (10 %) |
| **T-moves** (tardiness path) | pruned swap (35 %), pruned relocation (25 %), urgent job $u$ to a new single-job batch at position $k^\star-\lbrace 0,1,2\rbrace$ (12 %), split $k^\star$ by due date into halves (12 %), move $k^\star$ 1–2 places earlier (11 %), stable EDD re-sort of the batches by $D_k$ (5 %) |
| **R-moves** (diversity) | random feasible swap (45 %), random feasible relocation (40 %), machine change of a random job (15 %) |

- **Pruned swaps and relocations** draw the first job from the *relevant jobs* of the targeted path: the longest job of every path batch in $\mathcal{B}^\star$, every job of a path cell in $\Omega^\star\cup\Pi^\star$, and for T also $u$. The partner job or target batch is random. The move is kept only if it passes rules 1–6 (Section 4.6).
- **Unpin.** Pick a random held cell on the $C_{\max}$ path and its binding job, the one that attains $\sigma$. With probability 0.6 move that job to another machine of the same batch (if its cell stays feasible); otherwise relocate it to the next batch.
- **Targeted C-moves** ([`targeted.py`](../code/abac/targeted.py)) act on the dominant (longest) job $j$ of a path batch $a$. Batch $a$ is the most wasteful path batch with probability 0.7, otherwise a random one. The waste of a batch is $\omega_k=QP_k-\sum_{i\in B_k}s_ip^2_i$.
  - *Free-rider relocation*: move $j$ to the batch whose chamber time is closest above $p^2_j$ (capacity permitting; the 3 closest are tried).
  - *Dominant-job swap*: swap $j$ with a shorter job of a batch at least as long (3 best by gap, then by length).
  - *Ejection*: insert $j$ into a full batch at least as long by ejecting that batch's shortest job (one whose removal makes room) to a neighbouring batch, or to a new batch after it.
- **Machine rule** (the TJIT-MA rule for a job entering batch $k$). Among the machines whose new cell keeps $\sigma\ge 0$, choose the one that minimizes lexicographically (i) the batch's ready time $\hat t=\max(A_{k-1},E_{km'}\ \forall m')$, then (ii) the new machine-free time $\max(E,\hat t-\sigma)$. Inside the sampled swaps and relocations the machine is drawn at random from the two best.

**Position-dependent mix.** The share of T-moves depends on where the plan lies on the current front, and no objective weights are involved. Let $C^{\mathcal A}_{\min}$ and $C^{\mathcal A}_{\max}$ be the archive's makespan extremes:

$$
\rho=\mathrm{clip}_{[0,1]}\frac{C_{\max}(x)-C^{\mathcal A}_{\min}}{C^{\mathcal A}_{\max}-C^{\mathcal A}_{\min}},\qquad
p_T=p_{\min}+(1-2p_{\min})(1-\rho), \tag{8}
$$

with $p_T=0$ if $T_{\max}(x)=0$ and $p_T=0.5$ if the archive has a single makespan. A list of $L_c$ candidates holds

$$
n_T=\left\lceil(1-\varepsilon_r)\,p_T\,L_c\right\rceil,\qquad n_C=\max\left(0,\left\lceil(1-\varepsilon_r)L_c\right\rceil-n_T\right),\qquad n_R=\max(0,\,L_c-n_T-n_C). \tag{9}
$$

A plan at the makespan end ($\rho=0$) receives mostly T-moves, which extend the front toward lower tardiness. A plan at the tardiness end receives mostly C-moves. With the tuned $L_c=4$, $\varepsilon_r=0.25$, $p_{\min}=0.2$: $(n_T,n_C,n_R)=(3,0,1)$ at $\rho=0$, $(2,1,1)$ in the middle and $(1,2,1)$ at $\rho=1$. A **stagnating** source ($\text{trial}\ge\text{limit}/2$) and a mating worker use $\varepsilon_r=0$, so they draw path moves only.

**Algorithm 4: CandidateList** ([`moves.py`](../code/abac/moves.py) `candidate_list`)

```text
Input : source x (its plan view), archive A, random share ε (ε_r, or 0 when stagnating)
Output: list L of at most Lc distinct feasible candidates

 1  compute ρ and p_T (Eq. 8); n_T, n_C, n_R (Eq. 9)
 2  L ← (); keys ← ∅
 3  for (pool, count) in ((T, n_T), (C, n_C), (R, n_R)):
 4      repeat count times:
 5          c ← Generate(x, pool)                    # up to 6 tries; rules 1–6
 6          if c = none and pool ≠ R: c ← Generate(x, R)
 7          if c ≠ none and description(c) ∉ keys: append c to L; add description(c) to keys
 8  return L
```

**Parameters.** $L_c=4$ (DOE), $\varepsilon_r=0.25$ (DOE), $c_{\text{extra}}=0.15$ (DOE), $p_{\min}=0.2$, `max_tries` = 6, `sample_tries` = 1.0 (fixed).
**Cost.** No evaluations. Building the list needs the plan view (paths) of the source, which is cached per source until its plan changes.

### 4.6 Exact pruning rules

*Own design.*

**Purpose.** Remove moves that are infeasible, or that provably cannot improve either objective, before any evaluation is spent on them. The rules change the cost of the search, not its decisions.

| Rule | Removes a candidate, or repairs a plan, when | Kind |
|---|---|---|
| 1 Capacity | a receiving batch would exceed $Q$ | feasibility |
| 2 Thermal slack | no machine keeps the receiving cell at $\sigma\ge 0$ | feasibility |
| 3 C-path contact | no changed batch lies on the $C_{\max}$ path | exact pruning |
| 4 T-path contact | no changed batch lies on the path to $k^\star$ (or is $k^\star$) | exact pruning |
| 5 Direction | no element of the touched path can get smaller | exact pruning |
| 6 Symmetry | the two jobs of a swap are identical (same $s$, $p^2$, $d$, $W$ and Stage 1 times) | exact pruning |
| 7–9 Seen plan | the plan's canonical key (identical jobs interchangeable, jobs of a batch sorted) was evaluated before (Section 4.7) | skip at no cost |
| 10 Free rider | repair: a job of a shrunk batch moves into an earlier batch whose time it does not raise | repair |
| 11 Forward merge | repair: a shrunk batch merges into its predecessor ($P_k\le P_{k-1}$, capacity, slack) | repair |
| 12 Tail fold | repair: a trailing single-job batch moves into an earlier batch whose time it does not raise | repair |
| D10 EDD exchange | repair: two adjacent chamber-bound batches near $k^\star$ with $D_k>D_{k+1}$ swap places | repair |
| D11 Dominant-job descent | repair: the dominant job of a changed batch moves into the next batch, where it is a free rider and due no earlier | repair |

**Why rules 3–5 are exact** ([`pruning.py`](../code/abac/pruning.py)). Every term of the sweep (4) is a lower bound that the new schedule also satisfies, and $C_{\max}$ equals the length (5) of its critical path. If no element of that path can get smaller, the old path is still a path of the new schedule, so $C_{\max}$ cannot fall. A path element can get smaller only if:
- a path batch's $P_k$ drops (its dominant job leaves and nothing as long enters),
- a path cell loses a job (its work falls and its slack rises; adding jobs only raises work and lowers slack), or
- the batch order on the path changes, which swaps and relocations into existing batches cannot do. A relocation that empties its batch changes the order and is therefore never pruned.

The same argument on the path to $k^\star$, plus "$D_{k^\star}$ rises" (its urgent job leaves and the incoming job is due later), covers $T_{\max}$. A pruned move yields a plan weakly dominated by its source. The source's own point was offered to the archive, so such a plan neither dominates its source nor enters the archive, and the acceptance rule (Eq. 12) would reject it. **Pruning removes only moves no bee would accept.** A brute-force test over about 23,000 moves found no pruned move that could have improved $C_{\max}$ or $T_{\max}$ (`code/tests/test_pruning.py`).

In code, a change is a tuple (batch $k$, leaving job $x$ on machine $m_x$, incoming job $y$). Rule 5 holds for C if, for some change, $k\in\mathcal{B}^\star$ and $\max(\text{longest remaining},\,p^2_y)<P_k$, or $(k,m_x)\in\Omega^\star\cup\Pi^\star$. For T the same test is made on the path to $k^\star$, with the extra case $k=k^\star$ and $\min(\text{earliest remaining due date},\,d_y)>D_{k^\star}$.

**Cost.** No evaluations; the tests use cached per-batch facts.

### 4.7 Seen-plan memory and canonical keys

*Own design.*

**Purpose.** Never charge the budget twice for the same schedule.

**Rule.** Every evaluated plan's **canonical key** is stored in the set `Seen`. Two jobs are *identical* if they have the same $(s_j,p^2_j,d_j,W_j,(p_{jm})_m)$. They are interchangeable and give the same schedule. The key of a batch is the hash of the sorted tuple of (job signature, machine) pairs. The key of a plan is the hash of the sequence of batch keys in chamber order ([`hive.py`](../code/abac/hive.py) `canonical_key`). Batch keys are cached by batch identity. Any candidate whose key is already in `Seen` is skipped. A bee then takes its next candidate at no cost, and a repair, brood or worker step is simply dropped.

**Cost.** No evaluations; one hash per new batch.

### 4.8 Employed bees

**Purpose.** Every source sends one employed bee per cycle. The bee does one of three things:

```mermaid
flowchart LR
    S["employed bee of source x"] --> R{"hive(x) = C-end and U < 0.2?"}
    R -- yes --> RP["learned repack (4.12)"]
    R -- no --> Q{"U < p_queen(e/E)?"}
    Q -- yes --> TR["queen transplant + one repair"]
    Q -- no --> BS["bee step, best of 3"]
```

**Queen-transplant probability.** It rises linearly over the budget, so the colony explores early and converges on the queens late, as the guidance weight does in gbest-guided ABC:

$$
p_{\text{queen}}(e)=p_{q,\text{start}}+\left(p_{q,\text{end}}-p_{q,\text{start}}\right)\min\left(1,\ e/E\right)=0.3+0.4\,\min(1,e/E). \tag{10}
$$

#### 4.8.1 Queen transplant (batch-preserving crossover)

**Rule.** A block of one or two consecutive batches of the donor (the queen) is copied into the receiver (the source). With probability 0.5 the block starts at the donor's least wasteful batch, otherwise at a random batch. It is inserted before the first receiver batch whose relative start $t_k/C_{\max}$ is at least the block's relative start in the donor. The block's jobs leave their old receiver batches, and emptied batches are dropped.

The child is always feasible. A copied cell keeps its slack, because slack depends only on the cell's own jobs and machine, and removing jobs from a cell can only raise its slack. Capacity also holds: copied batches are unchanged, and the other batches only lose jobs.

**Algorithm 5: Transplant** ([`hive.py`](../code/abac/hive.py) `transplant`)

```text
Input : decoded receiver X, decoded donor D (queen, or a drone in a mating flight); max block length 2
Output: child plan and its first changed batch, or none

 1  ℓ ← random integer in [1, min(2, |D|)]
 2  u ← (U < 0.5) ? argmin_k waste(D_k) : random batch of D;  u ← min(u, |D| − ℓ)
 3  block ← D[u … u+ℓ−1];  J_B ← jobs of the block;  rel ← t_u(D) / Cmax(D)
 4  kept ← (); q ← none
 5  for each batch X_k in order:
 6      if q = none and t_k(X)/Cmax(X) ≥ rel: q ← |kept|
 7      X_k' ← X_k without the jobs of J_B; if X_k' ≠ ∅: append X_k' to kept
 8  if q = none: q ← |kept|
 9  child ← kept[0:q] + block + kept[q:]
10  if child = X: return none
11  return child, first batch in which child differs from X
```

**Algorithm 6: EmployedBee** ([`colony.py`](../code/abac/colony.py) `employed`, `queen_move`)

```text
Input : source x (not repacking this cycle); evaluations used e; queens Q
 1  y ← a random other source of hive(x)                           # the partner
 2  if U < p_queen(e/E):                                          # Eq. (10)
 3      if Q[hive(x)] = none or its plan = x.plan: BeeStep(x, y, 3); return
 4      r ← Transplant(x, Q[hive(x)]);  if r = none: BeeStep(x, y, 3); return
 5      (π', k) ← r
 6      if π' ∈ Seen: trial(x) ← trial(x) + 1; record failure; return      # no cost
 7      s' ← Evaluate(π', base = x, k)
 8      ρ' ← first repair candidate of π' for the batches that lost jobs  # rules 11, 12, 10, D10, D11
 9      if ρ' exists and ρ' ∉ Seen:
10          s'' ← Evaluate(ρ'); if s'' weakly dominates s': s' ← s''      # entered = entered' or entered''
11      Settle(x, s')                         # Eq. (12); on acceptance DepositMove (no second repair)
12  else:
13      BeeStep(x, y, 3)
```

#### 4.8.2 The bee step

**Rule.** A bee step builds the source's candidate list and chooses candidates one at a time:

- **End hives (C-end, T-end): hive filter.** With probability `filter_p` = 1 the bee takes the candidate with the best filter score. The filter is the heuristic preference of each end of the front:

$$
\Phi_C(\pi)=\sum_k\Big(\max_{j\in B_k}p^2_j-\min_{j\in B_k}p^2_j\Big),\qquad \Phi_T(\pi)=\sum_{k=1}^{K-1}\mathbf{1}\left[D_k>D_{k+1}\right]. \tag{11}
$$

  The C-end hive prefers batches of similar chamber time, since a small spread wastes less chamber time. The T-end hive prefers an EDD-consistent batch order (few inversions). Only the difference to the source is computed, on the changed batches. Ties are broken at random.
- **Knee hive: partner bias.** With probability 0.5 the bee takes the candidate that recreates the most job pairings found in a random partner source of the same hive. It counts the co-batchings a swap or relocation creates whose two jobs also share a batch in the partner. If no candidate scores above 0, or otherwise, it takes a random candidate.

The chosen candidate is evaluated incrementally. If it is rejected, the bee may evaluate the next candidate of the same list, up to `employed_best_of` = 3 evaluations for an employed bee and `onlooker_best_of` = 2 for an onlooker. The first acceptable candidate wins. A candidate whose plan is in `Seen` is skipped at no cost.

**Algorithm 7: BeeStep** ([`colony.py`](../code/abac/colony.py) `bee`)

```text
Input : source x; partner y; evaluation limit m (3 employed, 2 onlooker)
 1  ε ← 0 if trial(x) ≥ limit/2 else ε_r                       # stagnating: path moves only
 2  L ← CandidateList(x, ε)
 3  if L = ∅: trial(x) ← trial(x) + 1; record failure; return
 4  tried ← 0; acc ← false
 5  loop:
 6      if hive(x) ∈ {C-end, T-end} and U < filter_p: c ← argmin_{c ∈ L} ΔΦ_hive(c)   # Eq. (11)
 7      else if U < partner_bias and some c scores > 0: c ← a best-scoring c (pairings with y)
 8      else: c ← a random candidate of L
 9      π' ← apply(c)
10      if π' ∉ Seen:
11          tried ← tried + 1; s' ← Evaluate(π', base = x, c.k_min)
12          acc ← AcceptanceRule(x, s')                            # Eq. (12)
13          if acc or tried ≥ m: break
14      if |L| ≤ 1: break
15      L ← L \ {c}
16  if acc: replace x by s'; trial(x) ← 0; DepositMove(hive(x), old plan, s'); Repair(x)
17  else:   trial(x) ← trial(x) + 1
18  append acc to the success record of x (last 10 trials)
```

**Parameters.** $p_{q,\text{start}}=0.3$, $p_{q,\text{end}}=0.7$, `partner_bias` = 0.5, `filter_p` = 1.0 (fixed); `employed_best_of` = 3 (DOE), `onlooker_best_of` = 2 (fixed).
**Cost.** Bee step 1–3 evaluations; transplant 1 + 1.

### 4.9 Acceptance rule and repairs

**Acceptance rule.** Every bee move, transplant, repack and mating-worker step uses the same rule. A feasible candidate $x'$ replaces its source $x$ if

$$
f(x')\prec f(x)\quad\text{or}\quad\Big(f(x)\nprec f(x')\ \text{and}\ x'\ \text{entered}\ \mathcal{A}\Big). \tag{12}
$$

A source therefore moves to a non-dominated neighbour only when that neighbour is new to the front. It can slide along the front, but never to a point the archive already covers better. An accepted move resets the trial counter, and a rejected one increments it.

**Repair.** After every accepted bee move or repack, the repair candidates are built for the batches of the new plan that lost jobs (if none did, batch 0 stands in). They are listed in this order:
1. forward merge (rule 11),
2. tail fold (rule 12),
3. free rider (rule 10),
4. D10 EDD exchange (for $k\in[k^\star-3,k^\star]$),
5. D11 dominant-job descent.

**Only the first candidate** is evaluated, and it is kept only if it weakly dominates the source. A kept repair also deposits its new batches in the hive's memory. Repairs turn the fragments that relocations and transplants leave behind into tight batches. A batch that lost a job may now merge into its predecessor, or one of its jobs may ride free in an earlier batch whose time it does not raise. A repair costs one evaluation instead of a full bee trial.

**Algorithm 8: Settle and Repair** ([`colony.py`](../code/abac/colony.py) `settle`, `post_repair`; [`hive.py`](../code/abac/hive.py) `repair_candidates`; [`targeted.py`](../code/abac/targeted.py) `d10_candidate`, `d11_candidate`)

```text
Settle(x, s'):
 1  if feasible(s') and (f(s') ≺ f(x) or (not f(x) ≺ f(s') and s' entered A)):
 2      replace x by s'; trial(x) ← 0; success
 3  else: trial(x) ← trial(x) + 1; failure

Repair(x, π_before):
 4  S ← batches of x.plan that are strict subsets of a batch of π_before   (or {0})
 5  R ← [rule 11 merges for k ∈ S with P_k ≤ P_{k−1}] + [rule 12 tail fold]
        + [rule 10 free riders for jobs of S] + [D10] + [D11 for S]
 6  if R = ∅: return
 7  π' ← apply(R[0]);  if π' ∈ Seen: return
 8  s' ← Evaluate(π', base = x, k_min)
 9  if s' weakly dominates x: π_old ← x.plan; replace x by s'; DepositMove(hive(x), π_old, s')
```

**Cost.** One evaluation per accepted move (0 if the repair plan was seen or no candidate exists).

### 4.10 Onlooker bees

**Purpose.** Spend extra trials on sources that are non-dominated, isolated and recently productive, in the manner of waggle-dance recruitment.

**Rule.** Each cycle, $\mathrm{round}(0.5\,SN)=8$ onlookers choose sources by roulette. The sources are sorted into Pareto fronts by non-dominated sorting. Let $r_i$ be the front index of source $i$ (0 = first front), $cd_i$ its crowding distance within its front (infinite at the boundaries and for fronts of at most two points), and $s_i$ the number of accepted moves in its last 10 trials. Its weight is

$$
w_i=\frac{1}{1+r_i}\,\Big(1+\min(1,cd_i)\Big)\,\Big(1+s_i\Big),\qquad P(i)=w_i\Big/\sum_k w_k. \tag{13}
$$

A source on the first front with a large crowding distance and three recent successes has weight 8, sixteen times that of a crowded source on the second front with none (0.5). The onlooker then makes the same bee step (Algorithm 7) on the chosen source, with a random partner from that source's hive and at most two evaluations. The weights are computed once per cycle, after the employed phase.

**Parameters.** `onlooker_ratio` = 0.5 (DOE), `onlooker_best_of` = 2, `recruit_window` = 10 (fixed).
**Cost.** 8 × (1–2) evaluations per cycle.

### 4.11 The co-batching memory (the ants' pheromone)

*Own design on MAX–MIN foundations.*

**Purpose.** Learn, for each region of the front, which jobs belong in the same batch and at what relative time. This knowledge lets an ant repack windows into fewer, fuller batches.

**Structure** ([`pheromone.py`](../code/abac/pheromone.py), [`memory.py`](../code/abac/memory.py)). Each hive $h$ keeps its own memory with two layers $L\in\lbrace C,T\rbrace$:
- a symmetric **job-pair grouping** matrix $\tau^L_{ij}$ ($n\times n$), and
- a **start-time** table $\theta^L_{jq}$ over $N_q=10$ buckets of the relative batch start, $q(k)=\min\left(N_q-1,\ \lfloor N_q\,t_k/C_{\max}\rfloor\right)$.

**MAX–MIN bounds.** Every trail starts at $\tau_{\max}$ and stays within

$$
\tau_{\max}=\frac{1}{\rho_m},\qquad \tau_{\min}=\frac{\tau_{\max}}{2n},\qquad \tau\leftarrow\max\left(\tau_{\min},\,(1-\rho_m)\,\tau\right)\ \text{(evaporation)}, \tag{14}
$$

with $\rho_m=0.3$. Evaporation is applied **at most once per cycle per hive**, at the hive's first deposit in that cycle.

**Deposit amounts.** A plan with objectives $(C,T)$ deposits in the two layers

$$
q_C=\min\left(1,\ \frac{LB_C}{C}\right),\qquad q_T=\frac{1}{1+\max(0,\,T-LB_T)/\bar p^2}, \tag{15}
$$

where $\bar p^2$ is the mean chamber time. A plan at the lower bounds deposits 1, and worse plans deposit less. A deposit of weight $w$ updates every pair of jobs that share a batch and the start-time trail of each job at its batch's bucket, capped at $\tau_{\max}$:

$$
\tau^L_{ij}\leftarrow\min\left(\tau_{\max},\ \tau^L_{ij}+w\,q_L\right)\ \ (i,j\in B_k),\qquad
\theta^L_{j,q(k)}\leftarrow\min\left(\tau_{\max},\ \theta^L_{j,q(k)}+w\,q_L\right)\ \ (j\in B_k). \tag{16}
$$

**Two learning sources.**
1. **Region elites (archive).** At the end of every cycle in which the archive changed, the archive is cut into the $H$ regions. Every point of hive $h$'s region deposits all its batches in hive $h$'s memory with weight $w=1/|\text{region}_h|$. Each hive thus learns from the elites of its own part of the front. The region index here is $\min(H-1,\lfloor(c-C_{\text{first}})/\delta\rfloor)$, so a point exactly on a boundary goes to the upper region; for queens it goes to the lower region (Section 4.4).
2. **Accepted moves.** Every move a bee accepts deposits **only the batches it created**, with weight $w=0.2$, in the source's hive. This covers ordinary moves, transplants, repacks and kept repairs. The starts and objectives come from the new plan.

**Summation reading.** The start-time trails are read by summation over the earlier buckets, refreshed at the end of every cycle with deposits:

$$
\tilde\theta^L_{jq}=c\,\theta^L_{jq}+(1-c)\,\frac{1}{q+1}\sum_{q'=0}^{q}\theta^L_{jq'},\qquad c=0.5. \tag{17}
$$

A job whose good start times lie early therefore keeps a strong reading at later buckets and is not left behind.

**Who reads it.** The memory only reads the colony. It draws no random number and changes nothing the bees see. With the tuned settings the ant uses the makespan weight $\lambda=1$, so the search reads only the **C layer of the C-end hive's memory** ($\tau^C$ and $\tilde\theta^C$): in the learned repack and in the C-end scouts. The other memories and the T layers are maintained in the same way and are available for a general ant weight $\lambda<1$ and for analysis.

**Algorithm 9: Co-batching memory updates** ([`memory.py`](../code/abac/memory.py))

```text
DepositMove(h, π_before, s'):                   # after every accepted move
 1  N ← batches of s'.plan that are not in π_before
 2  if N ≠ ∅: EvaporateOnce(h); Deposit(h, N, starts of N in s', Cmax(s'), Tmax(s'), w = 0.2)

UpdateMemories(A):                              # end of every cycle
 3  if A changed since the last update:
 4      split A into H regions R_0 … R_{H−1}
 5      for each h with R_h ≠ ∅:
 6          EvaporateOnce(h)
 7          for each point (C, T, π) of R_h: Deposit(h, batches of π, their starts, C, T, w = 1/|R_h|)
 8  for each hive h that received deposits this cycle: recompute θ̃ (Eq. 17); clear its flag

Deposit(h, batches, starts, C, T, w):
 9  for L ∈ {C, T}: a ← w · q_L(C, T)                                   # Eq. (15)
10      for each batch B_k: for each pair i < j in B_k: τ^L_ij ← min(τ_max, τ^L_ij + a)
11                          for each j in B_k: θ^L_{j,q(k)} ← min(τ_max, θ^L_{j,q(k)} + a)

EvaporateOnce(h):
12  if hive h is not flagged this cycle: every trail ← max(τ_min, (1 − ρ_m)·trail); flag h
```

**Parameters.** $\rho_m$ = `mem_rho` = 0.3 (DOE); `mem_move_weight` = 0.2, `mem_buckets` = 10, `mem_c` = 0.5 (fixed).
**Cost.** No evaluations. Evaporation touches a hive's $n^2+10n$ values per layer, once per cycle in which the hive learned. A deposit touches only the job pairs of the batches deposited. Archive plans are decoded once (free) and cached.

### 4.12 The learned repack

*Own design; the ant's construction rule follows ACO for batching.*

**Purpose.** Free a batch at the makespan end by rebuilding a window of batches with the ant, so that the window's jobs fit into fewer, fuller batches of similar chamber time.

**Window choice** ([`repack.py`](../code/abac/repack.py) `window`). A C-end employed bee (probability $p_{\text{repack}}=0.2$) picks the batch on the makespan path with the most wasted chamber capacity (ties: the earlier batch):

$$
k^\circ=\arg\max_{k\in\mathcal{B}^\star}\Big(Q\,P_k-\sum_{j\in B_k}s_j\,p^2_j\Big). \tag{18}
$$

It then grows a window of consecutive batches around $k^\circ$ until the window covers at least $\max(2,\mathrm{round}(\gamma n))$ jobs, with $\gamma\sim U(0.15,0.6)$. At each step it extends forward with probability 0.5 (always forward at the plan's start, always backward at its end).

**Ant rebuild** ([`ant.py`](../code/abac/ant.py) `construct`, with $\lambda=1$). The ant replays the decoder's sweep over the batches before the window to obtain the exact state $(R,A)$. It then rebuilds the window's jobs batch by batch and appends the batches after the window unchanged.

- **Open a batch.** The seed job is drawn from the unscheduled window jobs with weight

$$
\left[\tilde\theta^C_{j,q}\right]^{\alpha}\left[\eta^{\text{seed}}_j\right]^{\beta},\qquad
\eta^{\text{seed}}_j=\frac{p^2_j/\max_i p^2_i}{1+\max(0,\,e_j-A)/\bar p^2},\qquad e_j=\min_m\left(R_m+p_{jm}\right), \tag{19}
$$

  where $A$ is the time the chamber frees and $q=\min(9,\lfloor 10A/\hat C\rfloor)$ its bucket. $\hat C$ is the source's $C_{\max}$ (for C-end scouts, the archive's smallest $C_{\max}$). Long jobs that are ready in time are preferred. When more than $2k$ jobs are unscheduled, a cheap pre-filter keeps the $2k$ jobs with the best $p^2_j/\max p^2-\max(0,e_j-A)/\bar p^2$. The seed is placed on its machine by the machine rule for a single-job cell.
- **Fill it.** The candidates are the unscheduled jobs that fit the remaining capacity and are **thermally eligible**: some machine keeps their cell's slack non-negative (Eq. 3), and the machine rule picks it. A cheap pre-filter on $\lvert p^2_j-P\rvert+\Delta t_j$ keeps the $2k$ most promising jobs. The exact slack test then stops once $k$ eligible candidates are found with at least one that does not delay the batch. Candidates that do not delay the batch start form the list $L_0$, and those that do form $L_1$. The ant draws from $L_0$ while it is not empty, then from $L_1$ with probability $p_{\text{ext}}$, and otherwise closes the batch. A candidate is drawn with weight

$$
\left[\bar\tau_j\right]^{\alpha}\left[\eta_j\right]^{\beta},\qquad
\bar\tau_j=\frac{1}{\lvert B\rvert}\sum_{i\in B}\tau^C_{ij},\qquad
\eta_j=\frac{1}{1+\left(\lvert p^2_j-P_B\rvert+\Delta t_j\right)/\bar p^2}, \tag{20}
$$

  where $\Delta t_j$ is the delay job $j$ would cause to the batch start and $P_B$ the batch's current chamber time. The memory term is the average trail to the jobs already in the batch, as in Levine and Ducatelle's bin packing. The heuristic prefers jobs whose chamber time matches the batch.
- **Close it.** The batch is closed with the decoder's own sweep step (Eq. 4), so the rebuilt plan is timed exactly.

The new plan costs one evaluation from $k_{\min}=k_0$ (the window's first batch). It is judged by the acceptance rule and, if accepted, followed by a memory deposit and a repair. A rebuilt plan equal to the source or already seen is not evaluated, and the trial counter is incremented.

```mermaid
flowchart TD
    A["C-end employed bee, U < 0.2"] --> B["k° = most wasteful batch on the Cmax path (Eq. 18)"]
    B --> C["grow a window around k° to max(2, round(γn)) jobs, γ ~ U(0.15, 0.6)"]
    C --> D["replay the sweep up to the window: exact (R, A)"]
    D --> E["open a batch: seed by start-time trail x seed heuristic (Eq. 19)"]
    E --> F["eligible candidates: fit capacity, some machine keeps slack >= 0; split into L0 (no delay), L1 (delay)"]
    F --> G{"L0 non-empty, or L1 and U < 0.3?"}
    G -- yes --> H["draw a job by avg grouping trail x heuristic (Eq. 20); add it on its machine"]
    H --> F
    G -- no --> I["close the batch with the exact sweep step"]
    I --> J{"window jobs left?"}
    J -- yes --> E
    J -- no --> K["append the batches after the window; evaluate once; acceptance rule; repair and deposit if accepted"]
```

**Algorithm 10: LearnedRepack** ([`colony.py`](../code/abac/colony.py) `repack`; [`repack.py`](../code/abac/repack.py); [`ant.py`](../code/abac/ant.py))

```text
Input : source x of the C-end hive; memory of hive 0 (layer C)
 1  k° ← argmax over C-path batches of waste (Eq. 18)
 2  target ← max(2, round(U(rp_lo, rp_hi)·n)); k0 ← k°; k1 ← k° + 1
 3  while window [k0, k1) holds fewer than target jobs and can grow:
 4      if k1 < K and (k0 = 0 or U < 0.5): k1 ← k1 + 1 else: k0 ← k0 − 1
 5  replay the sweep over batches 0 … k0−1 → (R, A); V ← jobs of batches k0 … k1−1
 6  while V ≠ ∅:                                                       # the ant
 7      draw seed j from the 2k pre-filtered jobs of V with weight (Eq. 19); place it by the machine rule
 8      loop:
 9          L0, L1 ← up to k eligible jobs of V that fit, without / with a delay of the start
10          if L0 ≠ ∅: pool ← L0
11          else if L1 ≠ ∅ and U < p_ext: pool ← L1
12          else: break
13          draw j from pool with weight (Eq. 20); add it to its cell; update load, P_B, D_B, start
14      close the batch with the exact sweep step (Eq. 4); append it
15  append batches k1 … K−1 unchanged → π'
16  if π' feasible and π' ≠ x.plan and π' ∉ Seen:
17      s' ← Evaluate(π', base = x, k0); Settle(x, s'); if accepted: DepositMove; Repair
18  else: trial(x) ← trial(x) + 1
```

**Parameters.** $p_{\text{repack}}=0.2$ (DOE), $\gamma\sim U(0.15,\ rp_{hi}=0.6)$ ($rp_{hi}$ DOE, $rp_{lo}$ fixed), $\alpha=1$, $\beta=4$, $k=2$ candidates scored exactly, $p_{\text{ext}}=0.3$ (fixed).
**Cost.** One evaluation. The ant's construction is not charged (its result is timed by the decoder's own arithmetic), and the 2k pre-filters keep its work near linear in the window size.

**Effect.** In the 20-job example run, 13 of the 75 accepted repacks freed a batch. On a 200-job example the last 14 batches were rebuilt into 13 fuller ones, and the makespan fell from 1,328 to 1,295. The ablation (uniform trails, no learning) gave no significant gain, so the improvement comes from the memory.

### 4.13 Mating flights

**Purpose.** Recombine the hives. The hive filters make the sources of one hive alike, and broods bring in batches shaped by another part of the front.

**Rule.** Every `mating_every` = 5 cycles, the queens are re-elected and each queen mates with two **drones**: the best source of each other hive (by that hive's order), excluding a source identical to the queen. If needed, random archive members fill the drone set up to two. A **brood** is the queen with a block of the drone's batches transplanted into it (Algorithm 5 with the queen as receiver and the drone as donor), so it keeps most of the queen and borrows a piece of another region's plan. A **worker** spends five improving steps on each brood. Each step evaluates a random candidate from the brood's list (path moves only, $\varepsilon=0$) and keeps it under the acceptance rule (Eq. 12). The best brood (by the hive's order) replaces the worst source of the queen's hive, unless that source dominates it or has the same plan. The brood becomes a new food source (trial 0, empty success record).

**Algorithm 11: MatingFlights** ([`colony.py`](../code/abac/colony.py) `mating_flights`)

```text
 1  for each hive h with a queen q:
 2      drones ← best source of every other hive g ≠ h (by the order of g), plan ≠ q
 3      while |drones| < 2 and archive members remain: add a random archive member (≠ q, not a drone)
 4      broods ← ()
 5      for each drone d (at most 2):
 6          r ← Transplant(receiver = q, donor = d); if r = none or r.plan ∈ Seen: continue
 7          b ← Evaluate(r.plan, base = q, r.k); if infeasible: continue
 8          repeat 5 times:                                           # the worker
 9              L ← CandidateList(b, ε = 0); if L = ∅: break
10              c ← random candidate of L; if apply(c) ∈ Seen: continue
11              b' ← Evaluate(apply(c), base = b); if AcceptanceRule(b, b'): b ← b'
12          append b to broods
13      if broods ≠ ∅:
14          β ← best brood by the order of h; ω ← worst source of hive h
15          if β.plan ≠ ω.plan and not f(ω) ≺ f(β): replace ω by β as a new food source; trial(ω) ← 0
```

**Parameters.** `mating_every` = 5, `drones` = 2, `worker_steps` = 5 (fixed).
**Cost.** Up to 2 × (1 + 5) = 12 evaluations per queen, every fifth cycle.

### 4.14 Scouts and the abandonment limit

**Purpose.** Restart a source that has stopped improving, aiming at a gap of the front rather than restarting at random.

**Abandonment limit.**

$$
\text{limit}=\max\left(\ell_0,\ \lceil f_\ell\, n\rceil\right)=\max(40,\ 2n),
$$

with $\ell_0$ = `limit_trials` = 40 and $f_\ell$ = `limit_factor` = 2.0. That is 40 failed trials up to 20 jobs, 100 at 50 jobs, 200 at 100 and 400 at 200 jobs. After the onlooker and mating phases, every source with $\text{trial}\ge\text{limit}$ is rebuilt.

**Rule** ([`colony.py`](../code/abac/colony.py) `scout`; [`hive.py`](../code/abac/hive.py) `scout_target`, `directed_plan`).
- With probability $p_{\text{rand}}=0.1$ (or while the archive is empty) the scout builds a fresh **randomized STBC** plan.
- Otherwise it is **directed**. Its base plan is an end, chosen at random, of the **largest normalized gap** between neighbouring archive points in its hive's region. The region's two outside neighbours are included, and gaps are measured as Euclidean distances on the archive normalized to its own extent. For the C-end and T-end hives, with probability $p_{\text{extreme}}=0.1$ the base is instead the hive's extreme archive point (smallest $C_{\max}$ or smallest $T_{\max}$). An empty region uses the archive point nearest its centre.
- **C-end hive: ant rebuild.** A random window of the base plan holding $\mathrm{round}(U(0.1,0.3)\cdot n)$ jobs is rebuilt by the ant of Section 4.12, with the C-end memory and $\hat C$ = the archive's smallest $C_{\max}$. The window starts at a random batch and grows forward, then backward if the plan ends. If the ant's plan were infeasible, the LPT directed rebuild below is used.
- **Knee and T-end hives: directed rebuild** (iterated-greedy destruction and construction) with the priority view BLEND (knee) or EDD (T-end).
- If the directed plan was already seen, the scout falls back to a randomized STBC plan.

The new plan is evaluated (one evaluation) and becomes a **new food source** with trial 0 and an empty success record.

**Algorithm 12: Scout** and **Algorithm 13: DirectedRebuild**

```text
Scout(x):
 1  if A = ∅ or U < p_rand: π ← RandomizedSTBC()
 2  else:
 3      b ← ScoutTarget(A, hive(x))          # gap end, or extreme point with p_extreme (end hives)
 4      π ← none
 5      if hive(x) = C-end:
 6          window ← random window of b holding round(U(0.1, 0.3)·n) jobs
 7          π ← ant rebuild of the window (memory of hive 0, λ = 1, Ĉ = smallest Cmax in A)
 8      if π = none: π ← DirectedRebuild(b, view = LPT / BLEND / EDD for C-end / knee / T-end)
 9      if π ∈ Seen: π ← RandomizedSTBC()
10  s ← Evaluate(π); replace x by s as a new food source; trial(x) ← 0

DirectedRebuild(b, view):
11  remove D ← max(1, round(U(0.1, 0.3)·n)) random jobs from b; drop emptied batches
12  for each removed job j in the order of the view:
13      F ← batches with s(B) + s_j ≤ Q and a machine m that keeps the cell's σ ≥ 0
14      if F ≠ ∅:
15          B ← argmin_{B ∈ F} ( max(0, p2_j − P_B),  tie: |D_B − d_j| for EDD, |P_B − p2_j| otherwise,  index )
16          add j to B on its fastest feasible machine
17      else:
18          open {j} on its fastest machine: at the end (LPT), else before the first batch due later than d_j
19  return the plan
```

**Why the limit grows with the instance (size rule, own design).** The designed experiment (Section 5) fixed the limit at 40 for every size, on tuning instances of which only two have 200 jobs. The rule $\max(40,2n)$ was **added after the tuning**, when the full official batch showed that large instances need their sources kept longer:

- At 200 jobs a bee improves its source on only about 2 % of its trials. With a limit of 40, a source therefore had about a 45 % chance ($0.98^{40}$) of being abandoned before it improved. A run scouted about 610 times, against about 50 with a limit of 400.
- The higher acceptance rate under the fixed limit (9.2 % of the employed bees' trials, against 2.6 %) came mostly from easy gains on freshly rebuilt, poor plans. The colony kept undoing its own progress.
- In checks on three seeds the rule lowered the mean relative hypervolume deficit (RHD) on ten Moderate and Tight 200-job instances from 17.8 to 8.4 (8.0 at limits of 200 and 800). On ten more 200-job instances not used to find the cause it fell from 17.5 to 9.4, on five Loose 200-job instances from 10.5 to 7.4, and at 100 jobs from 11.8 to 8.0. At 50 jobs it made no difference.
- Over the full official batch (147 instances × 10 seeds) it lowered the mean RHD by 2.4 points: 8.2 at 200 jobs, 2.2 at 100 and 0.9 at 50, with no change up to 20 jobs, where the limit is still 40. It cost no extra time (0.85–1.03 times as long in a same-machine sample), because fewer scouts rebuild fewer plans.

**Parameters.** `limit_trials` = 40 (DOE), `limit_factor` = 2.0 (size rule), $p_{\text{rand}}=0.1$ (DOE), `destroy_min` = 0.1, `destroy_max` = 0.3, $p_{\text{extreme}}=0.1$ (fixed).
**Cost.** One evaluation per scout. In the 20-job example run scouts used 0.6 % of the budget.

### 4.15 Pareto archive

**Purpose.** Hold every non-dominated feasible plan evaluated during the run, so that no good plan is lost from a colony of only 15 sources. The archive is the colony's long-term memory.

**Rule** ([`archive.py`](../code/abac/archive.py)). The archive is **unbounded** and kept as parallel lists sorted by $C$, so $T$ strictly decreases along it. A new point $(c,t)$ is rejected if an archived point weakly dominates it. The test checks the last point with $C\le c$, found by binary search. Otherwise the point is inserted at its position, and the points it dominates, which follow it in sorted order while their $T\ge t$, are removed as one slice. A point with equal $C$ and larger $T$ is replaced. Of several plans with equal objectives, the first one is kept. Every evaluated feasible plan is offered to the archive, whichever phase produced it. A version counter tells the memory when the archive has changed.

The archive supplies the queens and regions (4.4), the front position $\rho$ of the candidate lists (4.5), the scouts' targets (4.14) and the memory's elite deposits (4.11).

**Cost.** $O(\log N)$ for the dominance test; insertion is a list splice.

### 4.16 Stopping criterion and verification

**Stopping.** The run stops when the evaluation budget $E=200{,}000$ is spent. Every decoded plan is charged, including initial plans, repairs, broods, worker steps, repacks and scouts, which keeps comparisons fair (Mernik et al., 2015). The check is made inside `Evaluate`, so the run stops exactly at the 200,000th evaluation, in whichever phase it falls. An optional wall-clock limit (`time_limit`) exists but is off (`None`) in the official runs.

**Verification** ([`verify.py`](../code/abac/verify.py)). Every plan of the returned archive is checked independently from first principles. The check recomputes job start and finish times and tests:
1. partition (every job exactly once),
2. valid machines and processing times,
3. no overlap on a Stage 1 machine and nothing before time 0,
4. capacity of every batch,
5. every batch starts after all its jobs finish Stage 1,
6. one batch at a time in plan order, each lasting $\max p^2_j$,
7. the thermal condition on temperature, $T_0e^{-\lambda_j w_j}\ge T_{\min}$, rather than on $W_j$,
8. $C_{\max}$ and $T_{\max}$ recomputed from the times equal the reported values.

A violation stops the run with an error, so every returned front consists of verified feasible plans.

---

## 5. Parameters

All parameters are fields of `ABACParams` in [`config.py`](../code/abac/config.py), and their defaults are the official settings. **How set**:
- **DOE**: tuned by the designed experiment.
- **Size rule**: added after the DOE (Section 4.14).
- **Fixed**: fixed by design.

**Designed experiment.** The parameters were set by a five-stage designed experiment on 12 tuning instances (synthetic, 10 to 200 jobs, disjoint from the official set). The responses were the relative hypervolume deficit and the run time, measured against a fixed reference configuration run in the same pool:
1. a definitive screening design (Jones & Nachtsheim, 2011) over 18 factors (37 configurations × 12 instances × 3 seeds);
2. a face-centred central composite response surface (Box & Wilson, 1951) over the five factors with trade-off effects, with the other factors fixed at their better or faster level;
3. a grid search of the fitted quadratic surfaces for the fastest settings predicted to match the reference on every instance;
4. verification of three candidates on new seeds at 60, 80 and 100 % of the budget;
5. confirmation on 10 new seeds at 200,000 evaluations. The chosen setting was better than the reference on 4 tuning instances and worse on none, at 0.68 times its run time.

| Component | Parameter (`ABACParams`) | Value | Meaning | How set |
|---|---|---|---|---|
| Budget | `budget` | 200,000 | exact evaluations per run (every decoded plan costs 1) | Fixed (course protocol) |
| | `time_limit` | None | optional wall-clock cap in seconds | Fixed (off) |
| | `seed` | per run | random seed | — |
| Colony | `SN` | **15** | food sources = employed bees (3 hives of 5) | DOE |
| | `onlooker_ratio` | **0.5** | onlookers per cycle = round(0.5 · SN) = 8 | DOE |
| | `limit_trials` | **40** | floor of the abandonment limit | DOE |
| | `limit_factor` | 2.0 | limit = max(limit_trials, ⌈limit_factor · n⌉) = max(40, 2n) | Size rule |
| | `hives` | 3 | front regions: C-end, knee, T-end | Fixed |
| Neighbourhood | `Lc` | **4** | candidates per bee list | DOE |
| | `employed_best_of` | **3** | candidates an employed bee may evaluate | DOE |
| | `onlooker_best_of` | 2 | candidates an onlooker may evaluate | Fixed |
| | `eps_r` | **0.25** | share of random (R) moves in a list | DOE |
| | `p_min` | 0.2 | floor of the C/T split, Eq. (8) | Fixed |
| | `max_tries` | 6 | generator attempts per list slot | Fixed |
| | `sample_tries` | 1.0 | scales the 80 swap / 60 relocation sampling tries | Fixed |
| | `c_extra` | **0.15** | share of C-draws for the targeted moves | DOE |
| | `partner_bias` | 0.5 | knee hive: P(take the candidate that copies most partner pairings) | Fixed |
| | `filter_p` | 1.0 | end hives: P(take the hive filter's favourite) | Fixed |
| Queens, mating | `p_queen_start`, `p_queen_end` | 0.3 → 0.7 | transplant probability, linear in $e/E$, Eq. (10) | Fixed |
| | `mating_every` | 5 | cycles between mating flights | Fixed |
| | `drones` | 2 | drones per queen | Fixed |
| | `worker_steps` | 5 | improving steps per brood | Fixed |
| | `recruit_window` | 10 | trials remembered for onlooker recruitment, Eq. (13) | Fixed |
| Scouts | `p_rand` | **0.1** | P(random STBC plan instead of a directed rebuild) | DOE |
| | `destroy_min`, `destroy_max` | 0.1, 0.3 | share of jobs a directed scout rebuilds, U(0.1, 0.3) | Fixed |
| | `p_extreme` | 0.1 | end hives: P(start from the extreme archive point) | Fixed |
| Memory | `mem_rho` | **0.3** | evaporation; $\tau_{\max}=1/0.3$, $\tau_{\min}=\tau_{\max}/(2n)$ | DOE |
| | `mem_move_weight` | 0.2 | weight of an accepted move's deposit | Fixed |
| | `mem_buckets` | 10 | start-time buckets of $t/C_{\max}$ | Fixed |
| | `mem_c` | 0.5 | summation reading mix, Eq. (17) | Fixed |
| Learned repack | `p_repack` | **0.2** | P(a C-end employed bee repacks) | DOE |
| | `rp_lo` | 0.15 | smallest window share | Fixed |
| | `rp_hi` | **0.6** | largest window share; $\gamma\sim U(0.15,0.6)$ | DOE |
| | `rp_alpha`, `rp_beta` | 1.0, 4.0 | ant exponents on memory and heuristic | Fixed |
| | `rp_k` | 2 | candidates scored exactly per rebuild step | Fixed |
| | `rp_p_ext` | 0.3 | P(take a job that delays the batch start once no free job is left) | Fixed |
| Bookkeeping | `hv_every` | 1 | record the archive every k cycles (history only) | — |

Bold values are the eleven set by the DOE.

**Constants in the code (fixed by design, not in `ABACParams`):**

| Constant | Value | Where |
|---|---|---|
| STBC deterministic set | views EDD, LPT, TIGHT, BLEND($\omega$ = 0.25, 0.5, 0.75) × $\gamma\in\lbrace 0.5,1.0\rbrace$ | `construct.deterministic_set` |
| Randomized STBC | $\gamma\sim U(0.4,1.0)$, $\omega\sim U(0.2,0.8)$, random view, top-3 choices, top-2 seed machine | `construct.randomized` |
| Initial composition | ≤ ⌊SN/3⌋ deterministic, round(0.5 SN) randomized, round(0.2 SN) perturbed (1–4 R-moves), rest random | `colony._init_sources` |
| Random feasible plan | new batch with probability 0.3 | `construct.random_plan` |
| Transplant | block of 1–2 batches; least wasteful start with probability 0.5 | `hive.transplant` |
| Targeted C-moves | most wasteful path batch with probability 0.7; 3 best options tried | `targeted.py` |
| Unpin | machine change with probability 0.6, else next batch | `moves.gen_unpin` |
| Hypervolume contribution | reference 1.1 beyond each normalized extreme | `pareto.contributions` |
| MAX–MIN lower bound | $\tau_{\min}=\tau_{\max}/(2n)$ | `pheromone.py` |
| Repack window growth | forward with probability 0.5 | `repack.window` |
| Repair | only the first candidate evaluated; kept if weakly dominating | `colony.post_repair` |

---

## 6. Origins of the ideas

**Own design** marks what this team designed. "Reused from TJIT-MA" marks the team's own Project 1 components.

| Component | Adopted from the literature | Own design (this team) |
|---|---|---|
| Problem setting | batch processing machines and batch-forming (Uzsoy, 1994; Lee et al., 1992; Potts & Kovalyov, 2000; Damodaran et al., 2006); limited waiting (Su, 2003; Joo & Kim, 2009); the thermal PCB version (Hulett & Damodaran, 2026) | — |
| Batch-plan representation | — | **Own design** (reused from TJIT-MA): ordered batches with machines, cells as the unit of thermal feasibility |
| TJIT decoder | right-shifting Stage 1 toward its batch is related to Li et al. (2020) | **Own design** (reused from TJIT-MA): exact just-in-time sweep with cell slack $\sigma_{km}$ and held cells; critical paths with held-cell arcs. New in TJIT-ABAC: incremental re-sweep from $k_{\min}$, lazy schedules |
| STBC construction | batch-forming around similar processing times (Lee et al., 1992; Damodaran et al., 2006) | **Own design** (reused from TJIT-MA): synchronized construction on the live TJIT timeline with four priority views |
| Food sources, employed / onlooker / scout phases, trial counter and limit | ABC (Karaboga, 2005; Karaboga & Basturk, 2007; Karaboga & Akay, 2009) | discrete batch-plan moves in place of the search equation |
| Discrete neighbourhood moves | discrete ABC for shop scheduling (Pan et al., 2011; Tasgetiren et al., 2011; Pan et al., 2013) | — |
| Critical-path moves | critical-path / block neighbourhoods (Nowicki & Smutnicki, 1996) | **Own design** (reused from TJIT-MA): C- and T-path moves on the TJIT graph with the machine rule. New: targeted moves (free rider, dominant swap, ejection), unpin |
| Front-directed candidate list | — | **Own design**: C/T/R pools with a mix set by the plan's position on the front, no objective weights |
| Exact pruning | — | **Own design**: rules 1–6 with a proof that pruned moves can never be accepted |
| Seen-plan memory | — | **Own design**: canonical keys with identical jobs interchangeable; skipped plans cost nothing |
| Multi-objective ABC, external archive | Akbari et al. (2012); Zou et al. (2011); Li et al. (2011); Xiang et al. (2015) | acceptance rule "dominates, or is not dominated and enters the archive"; unbounded sorted archive with $O(\log N)$ test |
| Onlooker selection | Pareto rank and crowding (Deb et al., 2002); hypervolume-based onlookers (Chen et al., 2025); waggle-dance recruitment | recent-success multiplier $(1+s_i)$ in Eq. (13) |
| Hives / sub-colonies | VEABC (Omkar et al., 2011); forager migration (Biswas et al., 2014); multi-colony MOABC (Xiang & Zhou, 2015); sub-colonies (Lei & Yang, 2022) | **Own design**: three hives re-formed every cycle by front position (C-end, knee, T-end), each with its own filter or partner bias |
| Queens | queen-bee evolution (Jung, 2003); best-guided ABC (Zhu & Kwong, 2010; Gao & Liu, 2012; Banharnsakun et al., 2011); hypervolume contribution (Zitzler & Thiele, 1999; Zitzler et al., 2003; Beume et al., 2007) | **Own design**: one queen per archive region by exclusive hypervolume contribution; batch-block transplant with ramped probability |
| Mating flights | marriage in honey bees (Abbass, 2001); honey-bees mating optimization (Haddad et al., 2006) | drones = best sources of the other hives; brood = queen + drone block; best brood replaces the hive's worst source |
| Neighbourhood shrinking | Bees Algorithm (Pham et al., 2006; Pham & Castellani, 2009) | path moves only from limit/2 |
| Hive filters, partner bias | — | **Own design**: heuristic dominance at each end of the front (chamber-time spread, EDD inversions); partner pairings in the knee |
| Repairs | — | **Own design**: free rider, forward merge, tail fold, EDD exchange, dominant-job descent, first candidate only |
| Pheromone control | MAX–MIN Ant System (Stützle & Hoos, 2000); Ant System and ACS (Dorigo et al., 1996; Dorigo & Gambardella, 1997) | — |
| Grouping pheromone | job-pair pheromone and average-trail evaluation for bin packing (Levine & Ducatelle, 2004); batch-machine ACO (Jia & Leung, 2015; Zheng et al., 2019; Xu et al., 2013; Rojas Santiago et al., 2017) | — |
| Start-time trails, summation | summation evaluation (Merkle et al., 2002) | **Own design**: start-time trails over relative-time buckets |
| Objective layers | bi-criterion ants (Iredi et al., 2001; Doerner et al., 2004; López-Ibáñez & Stützle, 2012) | **Own design**: C and T layers with amounts normalized by the instance's lower bounds |
| Learning from region elites | region-specific pheromone (Ke et al., 2013); learning from elites (Jovanovic & Voß, 2021; Jovanovic et al., 2022) | **Own design**: co-batching memory per hive learning from the archive points of its region **and** from every accepted move |
| Learned memory steers moves | pheromone-guided local search (Sammoud & Alaya, 2022); destroy/repair guided by memory (Pisinger & Ropke, 2007); learned guidance in local search (Wang & Wang, 2016; Zhou et al., 2016) | **Own design**: the learned repack, an ant rebuild of a window around the most wasteful critical batch, exact TJIT closing, $L_0/L_1$ lists, $k$ exact candidates, used as one move with a tuned probability |
| Scouts | iterated greedy destruction–construction (Ruiz & Stützle, 2007), inside discrete ABC (Tasgetiren et al., 2011) | **Own design**: directed rebuild from the largest gap of the hive's region; ant-rebuilt C-end scouts; per-hive priority view |
| Abandonment limit | the ABC limit (Karaboga, 2005) | **Own design**: size-dependent limit $\max(40,2n)$ |
| Fair evaluation counting | Mernik et al. (2015) | every decoded plan charged; seen plans free |
| Parameter tuning | definitive screening (Jones & Nachtsheim, 2011); central composite design (Box & Wilson, 1951) | — |

---

## 7. References

Abbass, H. A. (2001). MBO: Marriage in honey bees optimization—A haplometrosis polygynous swarming approach. In *Proceedings of the 2001 Congress on Evolutionary Computation* (Vol. 1, pp. 207–214). IEEE. https://doi.org/10.1109/CEC.2001.934391

Akbari, R., Hedayatzadeh, R., Ziarati, K., & Hassanizadeh, B. (2012). A multi-objective artificial bee colony algorithm. *Swarm and Evolutionary Computation, 2*, 39–52. https://doi.org/10.1016/j.swevo.2011.08.001

Banharnsakun, A., Achalakul, T., & Sirinaovakul, B. (2011). The best-so-far selection in artificial bee colony algorithm. *Applied Soft Computing, 11*(2), 2888–2901. https://doi.org/10.1016/j.asoc.2010.11.025

Beume, N., Naujoks, B., & Emmerich, M. (2007). SMS-EMOA: Multiobjective selection based on dominated hypervolume. *European Journal of Operational Research, 181*(3), 1653–1669. https://doi.org/10.1016/j.ejor.2006.08.008

Biswas, S., Das, S., Debchoudhury, S., & Kundu, S. (2014). Co-evolving bee colonies by forager migration: A multi-swarm based artificial bee colony algorithm for global search space. *Applied Mathematics and Computation, 232*, 216–234. https://doi.org/10.1016/j.amc.2013.12.023

Box, G. E. P., & Wilson, K. B. (1951). On the experimental attainment of optimum conditions. *Journal of the Royal Statistical Society: Series B (Methodological), 13*(1), 1–38. https://doi.org/10.1111/j.2517-6161.1951.tb00067.x

Chen, Y., Xu, L., Rauf, M., Li, P., & Mumtaz, J. (2025). Multi-objective artificial bee colony algorithm for energy-efficient scheduling of unrelated parallel batch processing machines with flexible preventive maintenance. *International Journal of Industrial Engineering Computations, 16*(3), 619–640. https://doi.org/10.5267/j.ijiec.2025.4.008

Damodaran, P., Manjeshwar, P. K., & Srihari, K. (2006). Minimizing makespan on a batch-processing machine with non-identical job sizes using genetic algorithms. *International Journal of Production Economics, 103*(2), 882–891. https://doi.org/10.1016/j.ijpe.2006.02.010

Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. (2002). A fast and elitist multiobjective genetic algorithm: NSGA-II. *IEEE Transactions on Evolutionary Computation, 6*(2), 182–197. https://doi.org/10.1109/4235.996017

Doerner, K., Gutjahr, W. J., Hartl, R. F., Strauss, C., & Stummer, C. (2004). Pareto ant colony optimization: A metaheuristic approach to multiobjective portfolio selection. *Annals of Operations Research, 131*(1–4), 79–99. https://doi.org/10.1023/B:ANOR.0000039513.99038.c6

Dorigo, M., & Gambardella, L. M. (1997). Ant colony system: A cooperative learning approach to the traveling salesman problem. *IEEE Transactions on Evolutionary Computation, 1*(1), 53–66. https://doi.org/10.1109/4235.585892

Dorigo, M., Maniezzo, V., & Colorni, A. (1996). Ant system: Optimization by a colony of cooperating agents. *IEEE Transactions on Systems, Man, and Cybernetics, Part B (Cybernetics), 26*(1), 29–41. https://doi.org/10.1109/3477.484436

Gao, W., & Liu, S. (2012). A modified artificial bee colony algorithm. *Computers & Operations Research, 39*(3), 687–697. https://doi.org/10.1016/j.cor.2011.06.007

Haddad, O. B., Afshar, A., & Mariño, M. A. (2006). Honey-bees mating optimization (HBMO) algorithm: A new heuristic approach for water resources optimization. *Water Resources Management, 20*(5), 661–680. https://doi.org/10.1007/s11269-005-9001-3

Hulett, M., & Damodaran, P. (2026). *A bi-objective particle swarm optimization algorithm for a two-stage hybrid flow shop with temperature-dependent waiting constraints* [Conference presentation]. IISE Annual Conference & Expo 2026, Institute of Industrial and Systems Engineers.

Iredi, S., Merkle, D., & Middendorf, M. (2001). Bi-criterion optimization with multi colony ant algorithms. In E. Zitzler, L. Thiele, K. Deb, C. A. Coello Coello, & D. Corne (Eds.), *Evolutionary multi-criterion optimization* (Lecture Notes in Computer Science, Vol. 1993, pp. 359–372). Springer. https://doi.org/10.1007/3-540-44719-9_25

Jia, Z., & Leung, J. Y.-T. (2015). A meta-heuristic to minimize makespan for parallel batch machines with arbitrary job sizes. *European Journal of Operational Research, 240*(3), 649–665. https://doi.org/10.1016/j.ejor.2014.07.039

Jones, B., & Nachtsheim, C. J. (2011). A class of three-level designs for definitive screening in the presence of second-order effects. *Journal of Quality Technology, 43*(1), 1–15. https://doi.org/10.1080/00224065.2011.11917841

Joo, B.-J., & Kim, Y.-D. (2009). A branch-and-bound algorithm for a two-machine flowshop scheduling problem with limited waiting time constraints. *Journal of the Operational Research Society, 60*(4), 572–582. https://doi.org/10.1057/palgrave.jors.2602598

Jovanovic, R., Sanfilippo, A. P., & Voß, S. (2022). Fixed set search applied to the multi-objective minimum weighted vertex cover problem. *Journal of Heuristics, 28*(4), 481–508. https://doi.org/10.1007/s10732-022-09499-z

Jovanovic, R., & Voß, S. (2021). Fixed set search application for minimizing the makespan on unrelated parallel machines with sequence-dependent setup times. *Applied Soft Computing, 110*, Article 107521. https://doi.org/10.1016/j.asoc.2021.107521

Jung, S. H. (2003). Queen-bee evolution for genetic algorithms. *Electronics Letters, 39*(6), 575–576. https://doi.org/10.1049/el:20030383

Karaboga, D. (2005). *An idea based on honey bee swarm for numerical optimization* (Technical Report TR06). Erciyes University, Engineering Faculty, Computer Engineering Department.

Karaboga, D., & Akay, B. (2009). A comparative study of artificial bee colony algorithm. *Applied Mathematics and Computation, 214*(1), 108–132. https://doi.org/10.1016/j.amc.2009.03.090

Karaboga, D., & Basturk, B. (2007). A powerful and efficient algorithm for numerical function optimization: Artificial bee colony (ABC) algorithm. *Journal of Global Optimization, 39*(3), 459–471. https://doi.org/10.1007/s10898-007-9149-x

Ke, L., Zhang, Q., & Battiti, R. (2013). MOEA/D-ACO: A multiobjective evolutionary algorithm using decomposition and ant colony. *IEEE Transactions on Cybernetics, 43*(6), 1845–1859. https://doi.org/10.1109/TSMCB.2012.2231860

Lee, C.-Y., Uzsoy, R., & Martin-Vega, L. A. (1992). Efficient algorithms for scheduling semiconductor burn-in operations. *Operations Research, 40*(4), 764–775. https://doi.org/10.1287/opre.40.4.764

Lei, D., & Yang, H. (2022). Scheduling unrelated parallel machines with preventive maintenance and setup time: Multi-sub-colony artificial bee colony. *Applied Soft Computing, 125*, Article 109154. https://doi.org/10.1016/j.asoc.2022.109154

Levine, J., & Ducatelle, F. (2004). Ant colony optimization and local search for bin packing and cutting stock problems. *Journal of the Operational Research Society, 55*(7), 705–716. https://doi.org/10.1057/palgrave.jors.2601771

Li, J.-Q., Pan, Q.-K., & Gao, K.-Z. (2011). Pareto-based discrete artificial bee colony algorithm for multi-objective flexible job shop scheduling problems. *The International Journal of Advanced Manufacturing Technology, 55*(9–12), 1159–1169. https://doi.org/10.1007/s00170-010-3140-2

Li, J.-Q., Song, M.-X., Wang, L., Duan, P.-Y., Han, Y.-Y., Sang, H.-Y., & Pan, Q.-K. (2020). Hybrid artificial bee colony algorithm for a parallel batching distributed flow-shop problem with deteriorating jobs. *IEEE Transactions on Cybernetics, 50*(6), 2425–2439. https://doi.org/10.1109/TCYB.2019.2943606

López-Ibáñez, M., & Stützle, T. (2012). The automatic design of multiobjective ant colony optimization algorithms. *IEEE Transactions on Evolutionary Computation, 16*(6), 861–875. https://doi.org/10.1109/TEVC.2011.2182651

Merkle, D., Middendorf, M., & Schmeck, H. (2002). Ant colony optimization for resource-constrained project scheduling. *IEEE Transactions on Evolutionary Computation, 6*(4), 333–346. https://doi.org/10.1109/TEVC.2002.802450

Mernik, M., Liu, S.-H., Karaboga, D., & Črepinšek, M. (2015). On clarifying misconceptions when comparing variants of the artificial bee colony algorithm by offering a new implementation. *Information Sciences, 291*, 115–127. https://doi.org/10.1016/j.ins.2014.08.040

Nowicki, E., & Smutnicki, C. (1996). A fast taboo search algorithm for the job shop problem. *Management Science, 42*(6), 797–813. https://doi.org/10.1287/mnsc.42.6.797

Omkar, S. N., Senthilnath, J., Khandelwal, R., Narayana Naik, G., & Gopalakrishnan, S. (2011). Artificial bee colony (ABC) for multi-objective design optimization of composite structures. *Applied Soft Computing, 11*(1), 489–499. https://doi.org/10.1016/j.asoc.2009.12.008

Pan, Q.-K., Tasgetiren, M. F., Suganthan, P. N., & Chua, T. J. (2011). A discrete artificial bee colony algorithm for the lot-streaming flow shop scheduling problem. *Information Sciences, 181*(12), 2455–2468. https://doi.org/10.1016/j.ins.2009.12.025

Pan, Q.-K., Wang, L., Mao, K., Zhao, J.-H., & Zhang, M. (2013). An effective artificial bee colony algorithm for a real-world hybrid flowshop problem in steelmaking process. *IEEE Transactions on Automation Science and Engineering, 10*(2), 307–322. https://doi.org/10.1109/TASE.2012.2204874

Pham, D. T., & Castellani, M. (2009). The Bees Algorithm: Modelling foraging behaviour to solve continuous optimization problems. *Proceedings of the Institution of Mechanical Engineers, Part C: Journal of Mechanical Engineering Science, 223*(12), 2919–2938. https://doi.org/10.1243/09544062JMES1494

Pham, D. T., Ghanbarzadeh, A., Koç, E., Otri, S., Rahim, S., & Zaidi, M. (2006). The Bees Algorithm—A novel tool for complex optimisation problems. In D. T. Pham, E. E. Eldukhri, & A. J. Soroka (Eds.), *Intelligent production machines and systems* (pp. 454–459). Elsevier. https://doi.org/10.1016/B978-008045157-2/50081-X

Pisinger, D., & Ropke, S. (2007). A general heuristic for vehicle routing problems. *Computers & Operations Research, 34*(8), 2403–2435. https://doi.org/10.1016/j.cor.2005.09.012

Potts, C. N., & Kovalyov, M. Y. (2000). Scheduling with batching: A review. *European Journal of Operational Research, 120*(2), 228–249. https://doi.org/10.1016/S0377-2217(99)00153-8

Rojas Santiago, M., Muthuswamy, S., Damodaran, P., & Vélez Gallego, M. C. (2017). Scheduling batch processing machines in a no-wait flow shop using ACO to minimise the makespan. *International Journal of Industrial and Systems Engineering, 27*(3), 390–411. https://doi.org/10.1504/IJISE.2017.087192

Ruiz, R., & Stützle, T. (2007). A simple and effective iterated greedy algorithm for the permutation flowshop scheduling problem. *European Journal of Operational Research, 177*(3), 2033–2049. https://doi.org/10.1016/j.ejor.2005.12.009

Sammoud, S., & Alaya, I. (2022). A new ant colony optimization metaheuristic based on pheromone guided local search instead of constructive approach. In *Proceedings of the Genetic and Evolutionary Computation Conference* (pp. 13–21). ACM. https://doi.org/10.1145/3512290.3528733

Stützle, T., & Hoos, H. H. (2000). MAX–MIN ant system. *Future Generation Computer Systems, 16*(8), 889–914. https://doi.org/10.1016/S0167-739X(00)00043-1

Su, L.-H. (2003). A hybrid two-stage flowshop with limited waiting time constraints. *Computers & Industrial Engineering, 44*(3), 409–424. https://doi.org/10.1016/S0360-8352(02)00216-4

Tasgetiren, M. F., Pan, Q.-K., Suganthan, P. N., & Chen, A. H.-L. (2011). A discrete artificial bee colony algorithm for the total flowtime minimization in permutation flow shops. *Information Sciences, 181*(16), 3459–3475. https://doi.org/10.1016/j.ins.2011.04.018

Uzsoy, R. (1994). Scheduling a single batch processing machine with non-identical job sizes. *International Journal of Production Research, 32*(7), 1615–1635. https://doi.org/10.1080/00207549408957026

Wang, S.-Y., & Wang, L. (2016). An estimation of distribution algorithm-based memetic algorithm for the distributed assembly permutation flow-shop scheduling problem. *IEEE Transactions on Systems, Man, and Cybernetics: Systems, 46*(1), 139–149. https://doi.org/10.1109/TSMC.2015.2416127

Xiang, Y., & Zhou, Y. (2015). A dynamic multi-colony artificial bee colony algorithm for multi-objective optimization. *Applied Soft Computing, 35*, 766–785. https://doi.org/10.1016/j.asoc.2015.06.033

Xiang, Y., Zhou, Y., & Liu, H. (2015). An elitism based multi-objective artificial bee colony algorithm. *European Journal of Operational Research, 245*(1), 168–193. https://doi.org/10.1016/j.ejor.2015.03.005

Xu, R., Chen, H., & Li, X. (2013). A bi-objective scheduling problem on batch machines via a Pareto-based ant colony system. *International Journal of Production Economics, 145*(1), 371–386. https://doi.org/10.1016/j.ijpe.2013.04.053

Zheng, X., Zhou, S., & Chen, H. (2019). Ant colony optimisation algorithms for two-stage permutation flow shop with batch processing machines and nonidentical job sizes. *International Journal of Production Research, 57*(10), 3060–3079. https://doi.org/10.1080/00207543.2018.1529445

Zhou, Y., Hao, J.-K., & Duval, B. (2016). Reinforcement learning based local search for grouping problems: A case study on graph coloring. *Expert Systems with Applications, 64*, 412–422. https://doi.org/10.1016/j.eswa.2016.07.047

Zhu, G., & Kwong, S. (2010). Gbest-guided artificial bee colony algorithm for numerical function optimization. *Applied Mathematics and Computation, 217*(7), 3166–3173. https://doi.org/10.1016/j.amc.2010.08.049

Zitzler, E., & Thiele, L. (1999). Multiobjective evolutionary algorithms: A comparative case study and the strength Pareto approach. *IEEE Transactions on Evolutionary Computation, 3*(4), 257–271. https://doi.org/10.1109/4235.797969

Zitzler, E., Thiele, L., Laumanns, M., Fonseca, C. M., & da Fonseca, V. G. (2003). Performance assessment of multiobjective optimizers: An analysis and review. *IEEE Transactions on Evolutionary Computation, 7*(2), 117–132. https://doi.org/10.1109/TEVC.2003.810758

Zou, W., Zhu, Y., Chen, H., & Zhang, B. (2011). Solving multiobjective optimization problems using artificial bee colony algorithm. *Discrete Dynamics in Nature and Society, 2011*, Article 569784. https://doi.org/10.1155/2011/569784
