# Project 1 – Algorithm Design (formulas, review, switches, construction)

**Problem:** $FH2,(RM^{(1)}, 1^{(2)}) \mid p\text{-batch}, s_j, Q, W_j^{\max} \mid C_{\max}, T_{\max}$ — the thermally constrained two-stage hybrid flow shop. Unrelated parallel machines feed one batch chamber, and each job has its own waiting limit derived from exponential cooling.

**One-paragraph summary.** We search over **batch plans**: which batch each job joins, the order in which the batches run, and which Stage 1 machine processes each job. Everything else — the Stage 1 job sequences and every start time — is computed **exactly** by a closed-form *Thermal Just-in-Time* (TJIT) sweep. The sweep finishes each Stage 1 job just in time for its batch instead of as early as possible. Under TJIT, thermal feasibility becomes a **local check on each (batch, machine) cell**, so all moves, crossover and construction can stay feasible without a penalty parameter. The two objectives are handled **Pareto-based**: the algorithms approximate the $C_{\max}$–$T_{\max}$ front directly, without a weighted sum. On top of this engine we build two hybrids that share one structure-aware neighbourhood (the *Critical-Chain Batch Neighbourhood*), one tabu memory and one external Pareto archive:

* **TJIT-MA – Thermal Just-In-Time Memetic Algorithm** (NSGA-II-style GA + batch-preserving crossover + Pareto tabu local search) ← selected for Project 1.

Equations are numbered (1)–(53). Pseudocode blocks implement them.

---

## 1. Notation

| Symbol                                   | Meaning                                                                                 |
| ---------------------------------------- | --------------------------------------------------------------------------------------- |
| $J=\{1,\dots,n\}$, $M=\{1,\dots,m\}$ | jobs (PCBs); Stage 1 unrelated parallel machines                                        |
| $p_{jm}$                               | Stage 1 processing time of job $j$ on machine $m$                                   |
| $p_j^{(2)}$, $s_j$, $Q$            | Stage 2 (chamber) time of job $j$; size of job $j$; chamber capacity                |
| $T_{0j}$, $\lambda_j$, $T_{\min}$  | exit temperature, cooling rate, minimum admissible temperature                          |
| $W_j$                                  | maximum allowable wait of job $j$ between the stages, Eq. (4)                         |
| $d_j$                                  | due date of job $j$                                                                   |
| $x=(B_1,\dots,B_K)$                    | batch plan: an ordered list of $K$ batches                                            |
| $\beta_j$, $\mu_j$                   | batch rank and Stage 1 machine of job $j$ (the chromosome)                            |
| $G_{km}$                               | cell: the jobs of batch $k$ processed on machine $m$                                |
| $a_j$, $\sigma_{km}$                 | work after job $j$ in its cell; slack of cell $(k,m)$                               |
| $R_m^{(k)}$, $A_k$                   | time machine $m$ finishes its batch-$k$ cell; time the chamber finishes batch $k$ |
| $E_{km}$, $t_k$, $P_k$             | earliest end of cell $(k,m)$; start of batch $k$; processing time of batch $k$    |
| $C_{1j}$, $C_j$, $w_j$             | Stage 1 completion, final completion, waiting time of job $j$                         |
| $f(x)=(f_1,f_2)=(C_{\max},T_{\max})$   | objective vector                                                                        |
| $\mathcal{A}$                          | external Pareto archive                                                                 |
| $\mathcal{B}$                          | evaluation budget (exact decodes)                                                       |

---

## 2. What is a solution?

### 2.1 Options considered

| Option                                                    | Encodes                                  | Problems                                                                                                                                                                                              |
| --------------------------------------------------------- | ---------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Random keys / job permutation + greedy decoder (IISE PSO) | job priority only                        | batching left to a greedy rule; Stage 1 timed as soon as possible → jobs cool → infeasible (59.3 % feasible at $n=100$ in the IISE results); low locality (one swap reshuffles all later batches) |
| Full MILP-style vector ($x$, $y$, sequences, times)   | everything                               | huge, mostly infeasible, timing re-discovered by search                                                                                                                                               |
| **Batch plan (chosen)**                             | batch membership + batch order + machine | complete for batch-synchronous schedules; decoded exactly; feasibility is cell-local                                                                                                                  |

### 2.2 The batch plan (chromosome)

A solution is an ordered partition of the jobs into batches, together with a machine label for every job:

$$
x=(B_1,\dots,B_K),\qquad B_k\cap B_l=\varnothing\ (k\neq l),\qquad \textstyle\bigcup_{k=1}^{K}B_k=J,\qquad \mu_j\in M \tag{1}
$$

Equivalently, two integer vectors of length $n$: $\beta_j=k \Leftrightarrow j\in B_k$, and $\mu_j$. Capacity is a hard constraint on every batch, and a **cell** is the set of jobs of batch $k$ on machine $m$:

$$
\sum_{j\in B_k} s_j \le Q \quad \forall k \tag{2}
$$

$$
G_{km}=\{\, j\in B_k : \mu_j=m \,\} \tag{3}
$$

The waiting limit comes from Newton's law of cooling, $T_j(t)=T_{0j}e^{-\lambda_j t}$, by solving $T_j(t)=T_{\min}$:

$$
W_j=W_j^{\max}=\frac{1}{\lambda_j}\ln\frac{T_{0j}}{T_{\min}} \tag{4}
$$

Example: $x=[\{J1@M1,\,J3@M2\},\ \{J2@M2,\,J4@M1\}]$ is $\beta=(1,2,1,2)$, $\mu=(1,2,2,1)$.

### 2.3 Thermal Just-in-Time (TJIT) sweep decoder

**Inside a cell.** Jobs are processed in *thermal-release order*, which sorts $G_{km}$ by decreasing $W_j+p_{jm}$. In that order, define the work that remains after job $j$ and the cell slack:

$$
a_j=\sum_{\substack{i\in G_{km}\\ i \text{ after } j}} p_{im} \tag{5}
$$

$$
\sigma_{km}=\min_{j\in G_{km}}\bigl(W_j-a_j\bigr) \tag{6}
$$

**Sweep over batches** ($k=1,\dots,K$), starting from $R_m^{(0)}=0$ and $A_0=0$:

$$
E_{km}=R_m^{(k-1)}+\sum_{j\in G_{km}}p_{jm}\qquad (G_{km}\neq\varnothing) \tag{7}
$$

$$
t_k=\max\Bigl\{A_{k-1},\ \max_{m:\,G_{km}\neq\varnothing}E_{km}\Bigr\} \tag{8}
$$

$$
R_m^{(k)}=\begin{cases}\max\{E_{km},\ t_k-\sigma_{km}\} & G_{km}\neq\varnothing\\ R_m^{(k-1)} & G_{km}=\varnothing\end{cases} \tag{9}
$$

$$
P_k=\max_{j\in B_k}p_j^{(2)},\qquad A_k=t_k+P_k,\qquad C_j=A_{\beta_j} \tag{10}
$$

**Implied Stage 1 schedule.** Each cell is processed back-to-back, ending at $R_m^{(k)}$. For $j\in G_{km}$:

$$
C_{1j}=R_m^{(k)}-a_j,\qquad S_{1j}=C_{1j}-p_{jm},\qquad w_j=t_k-C_{1j}\le W_j \tag{11}
$$

**Objectives and feasible set:**

$$
C_{\max}(x)=A_K,\qquad T_{\max}(x)=\max_{j\in J}\,\max\{0,\ C_j-d_j\} \tag{12}
$$

$$
\mathcal{X}=\bigl\{x \text{ satisfying (1)–(2)} : \sigma_{km}\ge 0\ \ \forall k,m \text{ with } G_{km}\neq\varnothing\bigr\},\qquad \min_{x\in\mathcal{X}} f(x)=\bigl(C_{\max}(x),\,T_{\max}(x)\bigr) \tag{13}
$$

The pseudocode is exactly (5)–(12):

```
R[m] ← 0 for all m;  A ← 0
for k = 1..K:
    for each non-empty cell (k, m):
        sort G_km by decreasing W_j + p_jm;  compute a_j (5), σ_km (6), E_km (7)
    t_k ← max(A, max_m E_km)                         (8)
    for each non-empty cell:  R[m] ← max(E_km, t_k − σ_km)   (9)
    P_k ← max p_j^(2);  C_j ← t_k + P_k;  A ← t_k + P_k      (10)
C_max ← A;  T_max ← max_j (C_j − d_j)^+                       (12)
```

The cost is $O(n\log n)$. After a move, the sweep restarts from the first changed batch, reusing the cached $(R^{(k-1)},A_{k-1})$.

**Properties (validated in `prototype/check_decoder.py`):**

* **P1 – Exact timing.** For a plan $x\in\mathcal{X}$, (8)–(10) give the component-wise smallest batch starts and completions over all feasible timings $(t',C')$ of $x$:

  $$
  t_k\le t'_k\ \ \forall k,\qquad C_j\le C'_j\ \ \forall j. \tag{14}
  $$

  Both objectives in (12) are non-decreasing in every $C_j$, so the TJIT timing is *simultaneously* optimal for $C_{\max}$, $T_{\max}$ and any monotone combination. It matched an exact Bellman–Ford longest-path solution of the difference-constraint system on **3,000 / 3,000** random plans.
* **P2 – Cell-local feasibility.** $x$ is thermally feasible $\Leftrightarrow$ $\sigma_{km}\ge 0$ for every non-empty cell. Delaying $t_k$ is always possible, so cells interact only through timing, never through feasibility.
* **P3 – Optimal cell order.** Given batch start $t$, job $j$ cannot finish before $t-W_j$, so it has a *release* $r_j=t-W_j-p_{jm}$, and every job must finish by the common deadline $t$. The earliest end of the cell is the classical $1\mid r_j\mid C_{\max}$ value, which earliest-release-date (ERD) order minimises:

  $$
  e_{km}=\max\Bigl\{R_m^{(k-1)}+\sum_{j\in G_{km}}p_{jm},\ \max_{j}\,(t-W_j+a_j)\Bigr\}=\max\{E_{km},\ t-\sigma_{km}\}. \tag{15}
  $$

  ERD = increasing $r_j$ = decreasing $W_j+p_{jm}$, and maximising $\sigma_{km}$ minimises (15). This was never beaten in **4,000** brute-forced cells.
* **P4 – Monotonicity.** If job $r$ is removed from cell $G$, every remaining $a_j$ can only fall, so

  $$
  \sigma(G\setminus\{r\})\ \ge\ \sigma(G),\qquad \sigma(\{j\})=W_j\ge 0. \tag{16}
  $$

  Consequences:

  * a feasible plan always exists (at most one job per machine per batch);
  * BPX children are always feasible (§7);
  * a relocation only needs the receiving cell checked.

**Why this matters – the same random plans under two timings** (3 machines, 300 plans per row; ASAP sets $R_m^{(k)}=E_{km}$ and checks $w_j\le W_j$ afterwards):

| Scenario               | n=10           | n=20          | n=50         | n=100        |
| ---------------------- | -------------- | ------------- | ------------ | ------------ |
| loose – ASAP / JIT    | 29.7 % / 100 % | 0.3 % / 100 % | 0 % / 100 %  | 0 % / 99.7 % |
| moderate – ASAP / JIT | 0.7 % / 94.0 % | 0 % / 83.7 %  | 0 % / 67.0 % | 0 % / 47.3 % |
| tight – ASAP / JIT    | 0 % / 50.7 %   | 0 % / 22.7 %  | 0 % / 1.7 %  | 0 % / 0 %    |

ASAP timing reproduces the "feasibility collapse" reported for dispatching rules. With JIT timing the only remaining infeasibility is $\sigma_{km}<0$, which the search never creates.

### 2.4 Worked example (M1, M2, $Q=4$)

| Job | $p_{j1}, p_{j2}$ | $p^{(2)}_j$ | $s_j$ | $W_j$ | $d_j$ |
| --- | ------------------ | ------------- | ------- | ------- | ------- |
| J1  | 3, 5               | 5             | 2       | 6       | 9       |
| J2  | 4, 6               | 6             | 1       | 9       | 16      |
| J3  | 5, 3               | 4             | 1       | 5       | 12      |
| J4  | 2, 4               | 6             | 2       | 2       | 14      |

Plan $[\{J1@M1, J3@M2\},\{J2@M2, J4@M1\}]$:

* **Batch 1:** $E_{11}=3$, $E_{12}=3$, so $t_1=3$ by (8). $P_1=5$, so $A_1=8$.
* **Batch 2:**
  * $E_{21}=3+2=5$ (J4) and $E_{22}=3+6=9$ (J2), so $t_2=\max\{8,5,9\}=9$. The batch is machine-bound on M2.
  * Cell $(2,1)$ holds only J4, so $\sigma_{21}=W_4=2$. By (9), $R_1^{(2)}=\max\{5,\,9-2\}=7$: J4 runs 5–7 and waits $w_4=2\le 2$.
* **Under ASAP:** $R_1^{(2)}=5$, so J4 waits 4 > 2, which is **infeasible**.
* **Result:** $A_2=9+6=15=C_{\max}$, and $T_{\max}=\max\{0,\,15-14\}=1$.

### 2.5 The one restriction: batch-synchronous Stage 1 sequencing

The decoder assumes each machine finishes its batch-$k$ jobs before starting any batch-$(k+1)$ job. Suppose instead a job $j\in B_{k+1}$ ran before a job $i\in B_k$ on the same machine $m$. Chaining the constraints $S_{1i}\ge C_{1j}$, $t_k\ge C_{1i}$, $t_{k+1}\ge t_k+P_k$ and $t_{k+1}-C_{1j}\le W_j$ shows that such an order can only be feasible if

$$
P_k+p_{im}\le W_j, \tag{17}
$$

so job $j$ would have to survive a whole chamber cycle in the buffer. That is rare, but possible under loose windows.

**Check:** the best restricted plan (full enumeration of every batch plan, $n=5$, 2 machines) against an **unrestricted MILP optimum** (PuLP/CBC; Stage 1 sequencing free; `prototype/check_milp.py`, `check_milp_stress.py`). The test cases used weighted objectives $\alpha\in\{1,0.5\}$ only to have scalar optima to compare.

| Test                                       | Cases | Zero gap | Windows binding* |
| ------------------------------------------ | ----- | -------- | ---------------- |
| loose / moderate / tight, $Q=4$          | 18    | 18       | 0                |
| stress: $W\approx 1.4$–$3.4$, $Q=3$ | 16    | 16       | 2                |

\*The MILP optimum is worse than with $W=\infty$.

The restriction cost nothing in all 34 cases. Two caveats: evidence for the binding case rests on only 2 instances, and $n=5$ is small. Re-check at $n=10$ against the MILP once the algorithm runs.

Side finding: even the exact MILP rarely feels the windows once Stage 1 may idle. With JIT timing, the thermal constraint mainly limits *how many jobs one machine can contribute to one batch*. The large infeasibility rates of dispatching rules come from ASAP timing (§2.3 table).

---

## 3. Problem structure the search exploits

* **S1 – Critical path ($C_{\max}$).** *(Revised in pass 2. The v2 "tail after the last machine-bound batch" missed the thermal-pull arcs.)* Every maximum in (8) and (9) is attained by one term, and that term is an **arc** of the schedule:

  $$
  \text{batch }k:\ \begin{cases}\textsf{chamber arc} & t_k=A_{k-1}\\ \textsf{machine arc to cell }(k,m_k^*) & t_k=E_{km_k^*}>A_{k-1}\end{cases}\qquad
  \text{cell }(k,m):\ \begin{cases}\textsf{processing arc} & R_m^{(k)}=E_{km}\\ \textsf{thermal-pull arc} & R_m^{(k)}=t_k-\sigma_{km}>E_{km}\end{cases} \tag{18a}
  $$

  A *thermal-pull arc* is new to this problem. The machine waited idle so that its cell would not cool, and that delay is passed on to the next cell on the same machine. The critical path $\Pi$ is found exactly in $O(K)$ by **backtracking the arcs from $A_K$**:

  * a batch reached by a chamber arc continues to batch $k-1$;
  * a batch reached by a machine arc continues to cell $(k,m_k^*)$;
  * a cell continues to the previous non-empty cell of the same machine if that cell ended by a processing arc, or to that cell's batch start $t_{k'}$ if it ended by a thermal-pull arc.

  With $w_{km}=\sum_{j\in G_{km}}p_{jm}$ the work of a cell:

  $$
  C_{\max}=\sum_{k\in\Pi_P}P_k+\sum_{(k,m)\in\Pi_W}w_{km}-\sum_{(k,m)\in\Pi_\sigma}\sigma_{km} \tag{18b}
  $$

  Here $\Pi_P$ holds the batches whose chamber time lies on the path (chamber arcs and the last batch), $\Pi_W$ the cells whose work lies on the path, and $\Pi_\sigma$ the thermal-pull cells on the path. **Necessary condition:** a move can only reduce $C_{\max}$ if it does one of the following:

  $$
  \text{(i) lowers some }P_k,\ k\in\Pi_P;\quad\text{(ii) lowers some }w_{km},\ (k,m)\in\Pi_W;\quad\text{(iii) raises some }\sigma_{km},\ (k,m)\in\Pi_\sigma;\quad\text{(iv) reorders batches on }\Pi \tag{18c}
  $$

  C-moves are generated only for these elements, which mirrors critical-path neighbourhoods in job-shop tabu search.
* **S2 – Max structure.** The dominant job of a batch sets its processing time:

  $$
  \delta_k=\arg\max_{j\in B_k}p_j^{(2)}. \tag{19}
  $$

  Removing $\delta_k$ drops $P_k$ to the second-largest $p^{(2)}$ in the batch. A job with $p_j^{(2)}\le P_k$ joins batch $k$ for free (a "free rider"). Batch waste flags inefficient batches:

  $$
  \omega_k=Q\,P_k-\sum_{j\in B_k}s_j\,p_j^{(2)}. \tag{20}
  $$
* **S3 – $T_{\max}$ structure.** All jobs of a batch complete at $A_k$, so only the batch due date matters:

  $$
  D_k=\min_{j\in B_k}d_j,\qquad T_{\max}=\max_k\,(A_k-D_k)^+,\qquad k^*=\arg\max_k\,(A_k-D_k). \tag{21}
  $$

  The urgent job of the critical batch, $u=\arg\min_{j\in B_{k^*}}d_j$, is the target. EDD on $D_k$ is the natural batch order. $T_{\max}=A_{k^*}-D_{k^*}$ can fall in two ways:
  * raising $D_{k^*}$, by moving $u$ out of $k^*$;
  * lowering $A_{k^*}$, through the critical path to batch $k^*$, which comes from the same backtracking (18a), started at $A_{k^*}$ instead of $A_K$.
* **S4 – Thermal cells.** $\sigma_{km}$ in (6) measures how much more a cell can take. A batch fed by *many machines in parallel* is both fast (low $\max_m E_{km}$) and thermally easy.
* **S5 – Unrelated machines.** Inside every move, job $j$ entering batch $k$ goes to its best feasible machine. *(Revised in pass 2: v2 minimised only $E_{km}+p_{jm}$ and ignored the thermal pull that a machine choice passes on to the next batch.)* For each candidate machine $m$, compute the batch start $\hat t_k(m)$ and that machine's cell end $\hat R_m^{(k)}(m)$ after the insertion, then choose lexicographically — first don't delay the batch, then free the machine as early as possible:

  $$
  m^*(j,k)=\operatorname*{lexargmin}_{m\in M:\ \sigma(G_{km}\cup\{j\})\ge 0}\Bigl(\hat t_k(m),\ \hat R_m^{(k)}(m)\Bigr),\quad
  \hat t_k(m)=\max\Bigl\{A_{k-1},\,E_{km}+p_{jm},\,\max_{m'\neq m}E_{km'}\Bigr\},\quad
  \hat R_m^{(k)}(m)=\max\bigl\{E_{km}+p_{jm},\ \hat t_k(m)-\sigma(G_{km}\cup\{j\})\bigr\} \tag{22}
  $$

  An explicit machine move (N6) can still override this choice.

---

## 4. Construction: Synchronised Thermal Batch Construction (STBC) *(v4: smarter seeding + HW-style randomness)*

STBC builds the plan batch by batch while simulating the TJIT timeline (8)–(10), so every decision sees the real machine-free times $R_m$ and chamber-free time $A$. Each of its four decisions uses problem structure:

| Decision | Rule | Structure used |
|---|---|---|
| 1. Which job **seeds** the next batch | synchronised seeding (23a) | avoid chamber idle: start the batch with a job that can be ready when the chamber frees |
| 2. Which jobs **join** it | cost (23)/(23b) + acceptance (24) | max structure of $P_k$ (free riders cost nothing); batch-ready delay; batch lateness for T-views |
| 3. Which **machine** each job uses | lexicographic rule (22) | unrelated machines; thermal pull passed to the next batch |
| 4. **Batch order** | emerges from the time simulation | no separate sequencing step, so batches are ordered by when they can actually run |

**1. Synchronised seeding.** Let $e_j=\min_m(R_m+p_{jm})$ be the earliest time job $j$ could finish Stage 1, and $\delta=\bar p^{(1)}$ the mean Stage 1 time. Seed from the jobs that can be ready by the time the chamber frees, taken in the view's priority order $\pi$:

$$
\mathcal{R}=\{\,j\in U:\ e_j\le A+\delta\,\},\qquad \text{seed}=\begin{cases}\text{first job of }\mathcal{R}\text{ in }\pi & \mathcal{R}\neq\varnothing\\ \arg\min_{j\in U}e_j & \text{otherwise}\end{cases} \tag{23a}
$$

**2. Cost-based fill.** The ready time of the open batch is $r(B)=\max\{A,\max_m E_m(B)\}$, as in (8). Adding job $j$ costs the extra time it causes:

$$
c_j(B)=\bigl[r(B\cup\{j\})-r(B)\bigr]+\max\{0,\ p_j^{(2)}-P_B\} \tag{23}
$$

For the T-oriented views (EDD and blend), the cost also charges the increase in the batch's lateness $\mathcal{L}(B)=r(B)+P_B-D_B$:

$$
c^{T}_j(B)=c_j(B)+\Bigl[\bigl(\mathcal{L}(B\cup\{j\})\bigr)^+-\bigl(\mathcal{L}(B)\bigr)^+\Bigr] \tag{23b}
$$

Only the next $L=2Q$ jobs of $U$ in $\pi$ order are scanned, which gives a look-ahead window. A job is *acceptable* if adding it costs less than giving it chamber time of its own later, with greediness $\gamma\in(0,1]$:

$$
c_j(B)\le\gamma\,p_j^{(2)} \tag{24}
$$

The batch closes when no job in the window is acceptable or fits.

**Priority views** (multi-view, as in your MVPAI and GRASP; smaller key first):

$$
\pi_{\text{EDD}}: d_j,\qquad \pi_{\text{LPT}}: -p_j^{(2)},\qquad \pi_{\text{TIGHT}}: W_j,\qquad \pi_{\text{BLEND}(\omega)}: \omega\operatorname{rank}_{\text{LPT}}(j)+(1-\omega)\operatorname{rank}_{\text{EDD}}(j) \tag{25}
$$

BLEND mixes two *priority orders*. It is not a weighted objective, so no scalarisation enters the search. The **deterministic set** has up to 12 constructions: {EDD, LPT, TIGHT, BLEND(0.25), BLEND(0.5), BLEND(0.75)} × $\gamma\in\{0.5,1.0\}$, with identical plans removed (5–12 distinct plans on the instance sets, 12 on most). LPT targets the $C_{\max}$ end of the front, EDD the $T_{\max}$ end, and BLEND the middle.

**Randomness, the HW2/HW3 way.** The randomisation reuses your HW devices:

* *Top-$r$ random choice* — HW2 multi-start CPGA ("top 3, pick one at random"); HW3 P1 ("first three pending zones, first two feasible drivers"). At each decision the candidates are ranked by the deterministic rule, and one of the best $r$ is drawn uniformly. This is used for the seed and the joining job ($r_{\text{job}}=3$, among acceptable jobs ranked by cost) and for the machine ($r_{\text{mach}}=2$, among feasible machines ranked by (22)):

  $$
  \Pr[\text{choose the }i\text{-th best}]=\frac{1}{\min\{r,\lvert C\rvert\}}\quad (i\le\min\{r,\lvert C\rvert\}),\qquad 0\ \text{otherwise} \tag{25b}
  $$

* *Random parameters:* view drawn uniformly; $\gamma\sim U[0.4,1]$; $\omega\sim U[0.2,0.8]$.
* *Perturbation* — HW3 P2 ("MVPAI orders perturbed by one to four random relocations"): a deterministic solution is changed by $U\{1,\dots,4\}$ random feasible CCBN moves (N1/N2/N6).

```
STBC(view π, γ, ω, r_job = 1, r_mach = 1):          # r = 1 → deterministic
  R[m] ← 0, A ← 0, plan ← [], U ← jobs in π order (25)
  while U ≠ ∅:
      seed ← top-r_job pick from the ready set (23a);  machine ← top-r_mach pick by (22)
      B ← {seed}
      loop:
          C ← acceptable jobs (24) among the next 2Q of U that fit (2), each on its machine (22)
          if C = ∅: break
          add the top-r_job pick of C ranked by cost (23)/(23b)
      close B with one TJIT step (8)–(10); append to plan
  post-pass: merge adjacent under-filled batches if the merged plan is not dominated
```

**Initial solutions:**

| Use | Composition |
|---|---|
| TJIT-MA population ($N$) | the non-dominated deterministic constructions (at most $N/3$) + 50 % randomised STBC + 20 % perturbed deterministic solutions + the rest random feasible plans (random order, next-fit), for diversity |
| Both | exact duplicates rejected, as are plans within partition distance 0.05 (42) of an accepted one (≤ 5 retries) |

**Evidence** (`prototype/stbc_proto.py`, calibration set; hypervolume in a common normalisation per instance, reference point 1.1):

| Instance | Greedy baseline front (EDD, LPT next-fit) | HV | STBC deterministic front | HV | randomised: distinct / 60 |
|---|---|---|---|---|---|
| G1 | (51, 34) | 0.97 | (50, 33), (57, 27) | 1.17 | 56 |
| G2 | (69, 4) | 0.56 | (56, 37) … (70.5, 5) — 4 points | 1.07 | 59 |
| G3 | (123.4, 68.4), (139, 46) | 0.55 | (114, 51) … (124, 29) — 4 points | 1.16 | 60 |
| G4 | (101, 81), (117, 72) | 0.36 | (89, 69) … (99, 55) — 4 points | 1.14 | 55 |
| G5 | (269.8, 203.8), (301.0, 127.0) | 0.22 | (234.9, 171.9) … (252.6, 81.6) — 6 points | 1.10 | 60 |
| G6 | (224.6, 148.6), (257, 47) | 0.22 | (194, 93) … (229, 20) — 5 points | 1.10 | 59 |

* **Quality:** the STBC fronts dominate the greedy baseline on every instance. On G5, for example, the best $C_{\max}$ falls from 270 to 235 and the best $T_{\max}$ from 127 to 82; on G6 the best $T_{\max}$ falls from 47 to 20.
* **Diversity:** the randomised constructions are almost all distinct, which is what the GA population needs. They improved the deterministic front only on G6, so quality comes from the deterministic views and diversity from the randomness.

**Baselines for comparison:** SPT, EDD, MWKR, ATC, CR and WINQ, decoded both ASAP (as in IISE) and with TJIT. That isolates the decoder effect from the construction and search effects.

*Project 2 note:* GRASP will use a *value-based* restricted candidate list ($\alpha$ threshold) inside a construct-and-improve loop, as in your HW4. That keeps it distinct from the top-$r$ randomisation used for Project 1 initial solutions.

---

## 5. Critical-Chain Batch Neighbourhood (CCBN)

### 5.1 Move types

| Move              | Definition                                                                  | Targeted candidates                                                                                                                           | Feasibility pre-check                      |
| ----------------- | --------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| N1 Relocate       | job $j$ → another (or a new singleton) batch, on $m^*(j,k)$ (22)       | $C_{\max}$: $\delta_k$ of batches $k\in\Pi_P$ → batches with $P\ge p^{(2)}_j$; jobs of cells on $\Pi_W$ → other batches. $T_{\max}$: $u$ of $k^*$ → earlier batches | capacity (2) $O(1)$ + receiving cell (6) |
| N2 Swap           | exchange jobs of two batches                                                | $\delta_k$ ↔ shorter job of a longer batch; $u$ ↔ large-slack job of an earlier batch                                                   | both receiving cells                       |
| N3 Merge          | two batches → one (placed at the earlier position)                         | adjacent tail pairs; pairs with $\sum s\le Q$ and small union $P$                                                                         | union cells                                |
| N4 Split          | batch → two batches                                                        | $k^*$: urgent subset moved one position earlier; dominant batch split by a $p^{(2)}$ threshold                                            | always feasible (16)                       |
| N5 Reposition     | move a batch to another position; *EDD re-sort* of all batches by $D_k$ | $k^*$ forward 1–2 positions                                                                                                                | always feasible                            |
| N6 Machine change | job → another machine in the same batch                                    | jobs of cells on $\Pi_W$ (critical work); cells with small $\sigma_{km}$                                                                     | receiving cell                             |
| N7 Ejection       | $j$ enters a full batch by ejecting job $i$ to a neighbouring batch     | capacity-blocked N1 moves                                                                                                                     | both cells                                 |
| N8 Thermal unpin *(new, pass 2)* | raise $\sigma_{km}$ of a thermal-pull cell on $\Pi_\sigma$ (18c-iii): move its binding job $j^\circ=\arg\min_{j\in G_{km}}(W_j-a_j)$, or a job processed after $j^\circ$, to another machine or batch | every pull cell on the critical path | receiving cell |

C-move targets follow the critical-path elements of (18c), not "the tail after $k_0$".

### 5.2 Front-directed candidate list (no weights)

Each iteration builds $L_c\approx 30$–$60$ candidates from two pools: **C-moves** (S1, S2) and **T-moves** (S3), plus a random share $\varepsilon_r=0.15$ of N1/N2 moves for diversity. The split depends on where $x$ sits in the archive, measured by its normalised $C_{\max}$ position:

$$
\rho_C(x)=\frac{C_{\max}(x)-\min_{a\in\mathcal{A}}C_{\max}(a)}{\max_{a\in\mathcal{A}}C_{\max}(a)-\min_{a\in\mathcal{A}}C_{\max}(a)}\ \in[0,1] \tag{26}
$$

*(Revised in pass 2. In v2, $p_T=1$ at the $C_{\max}$-best end meant the extreme point never received C-moves, so it could never improve. The extremes are the lexicographic optima, and the boundary points carry much of the hypervolume.)* Each pool now keeps a floor share $p_{\min}=0.2$:

$$
p_T(x)=p_{\min}+(1-2p_{\min})\bigl(1-\rho_C(x)\bigr),\qquad n_T=\bigl\lceil(1-\varepsilon_r)\,p_T(x)\,L_c\bigr\rceil,\qquad n_C=\bigl\lceil(1-\varepsilon_r)\,L_c\bigr\rceil-n_T \tag{27}
$$

* **Effect:** $p_T=0.8$ at the $C_{\max}$-best end, which fills the front toward lower $T_{\max}$ while still pushing the extreme. It falls to $0.2$ at the $T_{\max}$-best end.
* **Edge cases:** $\rho_C$ is clipped to $[0,1]$. If the archive range is zero, $p_T=0.5$. If $T_{\max}(x)=0$, $p_T=0$.

**Extreme-point intensification** *(new, pass 2).* At set points of the algorithm (§7), a short tabu search runs from each extreme of the archive. It uses only that extreme's own moves and compares lexicographically:

$$
x\prec_{\text{lex}C}y\iff C_{\max}(x)<C_{\max}(y)\ \lor\ \bigl(C_{\max}(x)=C_{\max}(y)\land T_{\max}(x)<T_{\max}(y)\bigr),\qquad \prec_{\text{lex}T}\ \text{symmetric} \tag{27b}
$$

It stops early once the extreme reaches its lower bound, using the bounds already computed in `instances.py`:

$$
C_{\max}(x)=LB_C\quad\text{or}\quad T_{\max}(x)=LB_T,\qquad LB_C=\max\Bigl\{\min_j\min_m p_{jm}+\sum_{\ell}P^{\text{frac}}_\ell,\ \tfrac1m\sum_j\min_m p_{jm}+\min_jp^{(2)}_j,\ \max_j(\min_m p_{jm}+p^{(2)}_j)\Bigr\} \tag{27c}
$$

Here $P^{\text{frac}}_\ell$ is the processing time of the $\ell$-th capacity chunk when the jobs, sorted by decreasing $p^{(2)}$, fill capacity $Q$ fractionally. $LB_T=\max_j(\min_m p_{jm}+p^{(2)}_j-d_j)^+$.

### 5.3 Evaluation: exact and incremental *(revised in pass 2)*

v2 screened candidates with a cheap "chain-shift" estimate and decoded only the top $K$, copying BDW-TS. Pass 2 measured that estimate against the exact decoder (`review_checks.py`; 40 states × 30 random feasible moves per instance):

| Instance | Regime | Estimate exact | Spearman with exact $C_{\max}$ |
|---|---|---|---|
| G6 | chamber-bound | 95.3 % | 0.97 |
| G3 | Stage 1 near-critical, windows bind | 58.3 % | 0.71 |
| G5 | Stage 1 near-critical, windows bind | 39.9 % | 0.40 |

The estimate fails exactly where the problem is interesting: thermal-pull arcs shift later cells. Unlike HW4's dynamic-programming decoder, the exact decoder here is cheap, at 0.035 / 0.080 / 0.17 ms per full decode for $n=20/50/100$. **Every candidate is therefore evaluated exactly and incrementally.** Let $k_{\min}$ and $k_{\max}$ be the first and last batches a move changes, and $S_k=(R^{(k)},A_k)$ the sweep state after batch $k$. The new plan $x'$ is swept from the cached state before $k_{\min}$, with early termination:

$$
f(x')=\textsf{Sweep}_{k\ge k_{\min}}\bigl(x',\,S_{k_{\min}-1}\bigr),\qquad \text{stop at the first }k>k_{\max}\text{ with }S'_k=S_{k+\Delta K},\ \text{then reuse the cached suffix} \tag{28}
$$

$\Delta K$ is the change in the number of batches before $k$, for example after a merge or split. Every exact evaluation is charged to the budget, so the comparison with the IISE PSO is evaluation-for-evaluation fair. The HW4 parameter "$K$ exact checks" becomes the **candidate-list size $L_c$**: the trade-off between search breadth and number of iterations remains, now in a single parameter.

**Comparisons are by Pareto dominance** (minimisation):

$$
y\prec x\iff f_i(y)\le f_i(x)\ \ \forall i\in\{1,2\}\ \text{ and }\ \exists i: f_i(y)<f_i(x);\qquad y\preceq x\iff f_i(y)\le f_i(x)\ \ \forall i \tag{29}
$$

Among mutually non-dominated choices, the tie-breaker is the **hypervolume contribution** (Eq. 35), which is Pareto-compliant and not a weighted sum. After that, total waiting time $\sum_j w_j$ breaks any remaining ties.

---

## 6. Shared tabu memory and Pareto archive

**Attribute (time zone).** When job $j$ leaves a batch that started at $t_{\text{old}}$, re-inserting $j$ into a batch $k$ whose start falls in the zone is tabu until the move expires at iteration $\text{it}_0+\tau$:

$$
\mathcal{Z}_j=\bigl[t_{\text{old}}-\tfrac12\bar P,\ t_{\text{old}}+\tfrac12\bar P\bigr],\qquad \bar P=\frac1K\sum_k P_k \tag{30}
$$

Batch indices shift after merges and splits, but start times do not.

**Tenure (reactive):**

$$
\tau=\bigl\lceil\theta\sqrt{n}\;u\;\varphi\bigr\rceil,\quad u\sim U(0.8,1.2);\qquad \varphi\leftarrow\min\{3,\,1.2\varphi\}\ \text{on a revisit},\quad \varphi\leftarrow\max\{1,\,0.9\varphi\}\ \text{after 25 iterations without one} \tag{31}
$$

A revisit is detected by a plan hash. TJIT-MA's local searches are short (5–30 iterations), so a reactive tenure could not adapt in time; $\varphi=1$ and the memory is local to each call. *(Pass 2.)*

**Attributes for every move type** *(defined in pass 2; v2 defined only the relocation case).* The general rule is that every job whose batch membership changes gets the attribute (job, zone of its old batch start).

| Move | Attribute stored | Forbids (for $\tau$ iterations) |
|---|---|---|
| N1, N2, N4, N7 | $(j,\mathcal{Z}_j)$ for each moved job | returning $j$ to a batch that starts in $\mathcal{Z}_j$ |
| N3 merge | $(j,\mathcal{Z}_j)$ for the jobs of the later batch | the split that would restore them |
| N5 reposition | $(u_b,\mathcal{Z}_{u_b})$ for the batch's urgent job | moving the batch back to its old time |
| N6, N8 machine change | $(j,m_{\text{old}})$ | putting $j$ back on $m_{\text{old}}$ |

**Aspiration (Pareto).** A tabu move is admissible if its result $y$ *enters the archive*: $\nexists\,a\in\mathcal{A}$ with $a\preceq y$. Checking this needs $y$ decoded, and that decode is charged.

### 6.1 External Pareto archive and hypervolume

**Update rule** for every evaluated feasible $y$:

$$
\text{if }\nexists\,a\in\mathcal{A}:\ a\preceq y\quad\text{then}\quad \mathcal{A}\leftarrow\{a\in\mathcal{A}: y\nprec a\}\cup\{y\} \tag{32}
$$

If $y$ has exactly the same objective vector as an archived plan, keep the one with smaller $\sum_j w_j$. Fronts are small (the IISE talk shows 3 trade-off points for a 50-job loose instance), so the archive stays uncapped.

**Normalisation** uses the ideal point $z^*$ and nadir point $z^{\text{nad}}$ of the instance's reference set:

$$
\tilde f_i=\frac{f_i-z_i^*}{z_i^{\text{nad}}-z_i^*} \tag{33}
$$

**Hypervolume in two objectives.** Sort the archive by $\tilde f_1$ ascending, so $\tilde f_2$ is descending. With reference point $\mathbf r=(1.1,\,1.1)$:

$$
HV(\mathcal{A})=\sum_{i=1}^{|\mathcal{A}|}\bigl(\tilde f_1^{(i+1)}-\tilde f_1^{(i)}\bigr)\bigl(r_2-\tilde f_2^{(i)}\bigr),\qquad \tilde f_1^{(|\mathcal{A}|+1)}:=r_1 \tag{34}
$$

**Hypervolume contribution** of a candidate $y$, which is positive if and only if $y$ would enter the archive:

$$
HVC(y;\mathcal{A})=HV(\mathcal{A}\cup\{y\})-HV(\mathcal{A})\ \ge 0 \tag{35}
$$

**Amount of domination** (used by the local search, §7). It measures how far a dominated plan lies behind the plans that dominate it. The range $R_i$ is floored, because an archive with one point has zero range; $R_i^0$ is the range of objective $i$ over the initial population.

$$
\Delta\mathrm{dom}(a,b)=\prod_{i:\,f_i(a)\neq f_i(b)}\frac{\lvert f_i(a)-f_i(b)\rvert}{R_i},\qquad R_i=\max\Bigl\{\max_{a\in\mathcal{A}}f_i(a)-\min_{a\in\mathcal{A}}f_i(a),\ R_i^0,\ 1\Bigr\} \tag{36a}
$$

Everything that dominates the candidate $y$, the current plan $x$ or an archive member, enters the average:

$$
\mathcal{D}_y=\{d\in\{x\}\cup\mathcal{A}:\ d\prec y\},\qquad \bar\Delta(y)=\begin{cases}\dfrac{1}{\lvert\mathcal{D}_y\rvert}\displaystyle\sum_{d\in\mathcal{D}_y}\Delta\mathrm{dom}(d,y) & \mathcal{D}_y\neq\varnothing\\ 0 & \mathcal{D}_y=\varnothing\end{cases} \tag{36b}
$$

---

### 6.2 On/off switches for the tabu components *(v4)*

TJIT-MA is implemented with switches, so that each tabu component's contribution is measured at equal budget and the better variant is kept.

| Switch | Algorithm | `on` (default) | `off` |
|---|---|---|---|
| `ls_mode` ∈ {`tabu`, `descent`, `none`} | TJIT-MA | `tabu`: PARETO-TABU-LS (40a)–(40b) | `descent`: same candidate list, memoryless Pareto descent (40c); `none`: pure NSGA-II, no local search ($p_{ls}$ and $L_{TS}$ ignored) |
| `intensify_mode` ∈ {`tabu`, `descent`, `off`} | TJIT-MA | extreme-point intensification (27b)–(27c) as a tabu search | `descent`: as a lexicographic descent; `off`: none |

**Pareto descent** (the memoryless local search). Move only to a candidate that dominates the current point, and stop at a Pareto-local optimum or after $L_{TS}$ iterations:

$$
x\leftarrow\operatorname*{lexbest}_{y\in\mathrm{Dom}}\bigl(\max HVC(y;\mathcal{A}),\ \min\bar\Delta_{\mathcal{A}}(y)\bigr)\ \text{ if }\mathrm{Dom}=\{y\in\mathcal{N}:y\prec x\}\neq\varnothing,\quad\text{else stop} \tag{40c}
$$

`descent` differs from `tabu` only in losing the memory and the uphill tabu walk. A difference between the two therefore measures the value of tabu search itself, and `none` measures the value of local search at all. All switches leave the decoder, moves, archive and budget unchanged.

Configuration names: **TJIT-MA**(`ls_mode`), for example TJIT-MA(none) = pure NSGA-II.

## 7. The algorithm – Thermal Just-In-Time Memetic Algorithm (TJIT-MA)

The evolutionary core is **NSGA-II** (Deb et al., 2002; course notes L9 Part II), with BPX crossover and a Pareto tabu local search built in.

**Non-dominated sorting.** $\mathrm{ND}(S)=\{x\in S:\nexists y\in S,\ y\prec x\}$, and the fronts are peeled off one at a time:

$$
F_1=\mathrm{ND}(P),\qquad F_r=\mathrm{ND}\Bigl(P\setminus\textstyle\bigcup_{q<r}F_q\Bigr),\qquad \operatorname{rank}(x)=r\iff x\in F_r \tag{37}
$$

**Crowding distance** within front $F_r$, where $x^{-}$ and $x^{+}$ are the neighbours of $x$ when $F_r$ is sorted by $f_i$, and boundary points get $CD=\infty$:

$$
CD(x)=\sum_{i=1}^{2}\frac{f_i(x^{+})-f_i(x^{-})}{f_i^{\max}-f_i^{\min}} \tag{38}
$$

**Crowded comparison** (tournament and survival):

$$
x\prec_n y\iff \operatorname{rank}(x)<\operatorname{rank}(y)\ \lor\ \bigl(\operatorname{rank}(x)=\operatorname{rank}(y)\land CD(x)>CD(y)\bigr) \tag{39}
$$

```
P ← 4 greedy STBC views (25) + randomised STBC (η = 0.3, γ ~ U[0.4, 1]) until |P| = N
archive ← ND(P)
each generation:
    rank P by (37); crowding distance (38)
    Q ← ∅
    while |Q| < N:
        p1, p2 ← binary tournaments on ≺n (39)
        with prob pc: c1, c2 ← BPX(p1, p2), BPX(p2, p1)   else copies
        with prob pm: apply one front-directed CCBN move
        if ls_mode ≠ none: for each child c: if c enters the archive or rand < p_ls:
            LOCAL-SEARCH(c, L_TS iterations, L_c candidates)  # Lamarckian; tabu (40a) or descent (40c)
        Q ← Q ∪ {c1, c2}
    P ← best N of P ∪ Q under ≺n                              # NSGA-II elitism
        duplicate plans removed; among plans with the same objective vector, all but the one
        farthest (42) from the rest are demoted by one front (plateaus are kept, not discarded)
    every 10 generations: extreme-point intensification (27b)–(27c) on the two archive extremes, per intensify_mode
    if HV(archive) (34) is unchanged for 10 generations: replace the worst 15 % by immigrants
every evaluation updates the archive (32)
```

*(Pass 2 changes to the loop.)*
* **Local search frequency:** applied with probability $p_{ls}$, and always to children that enter the archive. In v2 every child got local search, which made the GA a multi-start tabu search and starved the evolutionary part of budget.
* **Duplicates:** objective-space duplicates are demoted by one front, not sent to the last front. $C_{\max}$ is integer-valued, so plateaus are common, and different plans on a plateau are useful diversity.
* **Extremes:** extreme-point intensification is added.

**PARETO-TABU-LS($x$)** — dominance-driven, with no weights. Let $\mathcal{N}_{\text{adm}}$ be the $L_c$ exactly evaluated candidates that are non-tabu or aspirating (§6). With $\mathrm{Dom}=\{y\in\mathcal{N}_{\text{adm}}:y\prec x\}$, the next solution is chosen by:

$$
x\leftarrow\begin{cases}\operatorname*{lexbest}_{y\in\mathrm{Dom}}\bigl(\max HVC(y;\mathcal{A}),\ \min\bar\Delta_{\mathcal{A}}(y)\bigr) & \mathrm{Dom}\neq\varnothing\\[4pt] \arg\min_{y\in\mathrm{ND}(\mathcal{N}_{\text{adm}})}\bar\Delta_{\mathcal{A}}(y) & \text{otherwise (tabu walk, may worsen)}\end{cases} \tag{40a}
$$

The second key is a fallback *(pass 2)*. A child is usually dominated by the archive, so every $y\in\mathrm{Dom}$ can have $HVC=0$. v2 then had no rule to choose among them; now the one closest to the front wins.

$$
\bar\Delta_{\mathcal{A}}(y)=\begin{cases}\dfrac{1}{\lvert\{a\in\mathcal{A}:a\prec y\}\rvert}\displaystyle\sum_{a\in\mathcal{A}:\,a\prec y}\Delta\mathrm{dom}(a,y) & \text{if some } a\prec y\\[6pt] 0 & \text{otherwise}\end{cases} \tag{40b}
$$

```
for it = 1..L_TS:
    build the front-directed candidate list for x (26)–(27): L_c candidates; evaluate each exactly (28)
    choose the next x by (40a)–(40b);  make the reverse attribute tabu (30)–(31)
    offer every evaluated candidate to the archive (32)
return the best point reached (the non-dominated one with the largest HVC)
```

This follows the Pareto local search idea: neighbours are judged by dominance, and every non-dominated neighbour feeds the archive (Paquete et al., 2004; Lust & Teghem, 2010 — verify these citations before the report). The tabu memory lets it walk *through* dominated regions instead of stopping at the first Pareto-local optimum.

*Family:* TJIT-MA is a GA, specifically a memetic NSGA-II, whose improvement operator is a tabu search. GA and TS are both Project 1 methods, and it contains no PSO, ACO or GRASP elements.

**Batch-Preserving Crossover (BPX).** From the donor $p_2=(B^{(2)}_1,\dots,B^{(2)}_{K_2})$, pick a block of consecutive batches and its set of jobs:

$$
\mathbb{B}=\bigl(B^{(2)}_u,\dots,B^{(2)}_v\bigr),\quad v-u+1\sim U\{1,\dots,\lceil K_2/2\rceil\},\qquad J_{\mathbb{B}}=\textstyle\bigcup_{k=u}^{v}B^{(2)}_k \tag{41a}
$$

The child removes those jobs from the receiver $p_1$, drops empty batches, and inserts the block at the position that matches its *relative* start time in $p_2$. *(Pass 2: v2 compared absolute times, which are meaningless when the parents' makespans differ.)*

$$
c=\Bigl(\bigl(B^{(1)}_1\setminus J_{\mathbb{B}}\bigr),\dots,\underbrace{\mathbb{B}}_{\text{inserted at } q},\dots,\bigl(B^{(1)}_{K_1}\setminus J_{\mathbb{B}}\bigr)\Bigr)\setminus\{\varnothing\},\qquad q=\min\Bigl\{k:\ \frac{t^{(1)}_k}{C_{\max}(p_1)}\ge\frac{t^{(2)}_u}{C_{\max}(p_2)}\Bigr\} \tag{41b}
$$

Adjacent under-filled batches are then merged if the exact $f$ (28) of the merged child is not dominated by the unmerged one.

The donor block starts with probability 0.5 at the donor batch with the lowest waste $\omega_k$ (20), and otherwise at a random position, so efficient batches are transmitted preferentially.

* **Always feasible:** by (16) the shrunk cells stay feasible, and donor cells were feasible in $p_2$.
* **Building blocks survive:** whole batches pass to the child intact, which uniform crossover on $\beta$ cannot do.

*Example:* $p_1=[\{1,4\},\{2,6\},\{3,5\},\{7\}]$, $p_2=[\{1,2\},\{4,5,7\},\{3\},\{6\}]$.

* Donor block $\mathbb{B}=(\{4,5,7\})$.
* $p_1\setminus J_{\mathbb{B}}=[\{1\},\{2,6\},\{3\}]$; the batch $\{7\}$ vanishes.
* Child $=[\{1\},\{4,5,7\},\{2,6\},\{3\}]$.
* Consolidation may then merge $\{1\}$ with a neighbour.

**Partition distance** for decision-space diversity. *(Revised during implementation.)* The Rand distance used in v3 is almost 0 for batch plans: with about 40 batches, nearly all job pairs are "apart" in both plans, so any two plans scored 0.02–0.04. v4 uses a Jaccard distance over co-batch pairs instead. With $\mathcal{P}(x)=\{(i,j):i<j,\ \beta_i=\beta_j\}$, the set of job pairs that share a batch in plan $x$:

$$
d(x,x')=1-\frac{\lvert\mathcal{P}(x)\cap\mathcal{P}(x')\rvert}{\lvert\mathcal{P}(x)\cup\mathcal{P}(x')\rvert} \tag{42}
$$

**Budget accounting.** Each child costs one evaluation, plus $L_{TS}$ tabu iterations of $L_c$ evaluations when it receives local search:

$$
\text{evaluations per generation}\approx N\,\bigl(1+p_{ls}\,L_{TS}\,L_c\bigr),\qquad G\approx\frac{\mathcal{B}}{N\,(1+p_{ls}L_{TS}L_c)} \tag{43}
$$

For example, $N=40$, $p_{ls}=0.5$, $L_{TS}=15$, $L_c=16$ and $\mathcal{B}=200{,}000$ give about 4,840 evaluations per generation, so $G\approx 41$. This is the population-size-versus-generations trade-off your HW3 DOE exposed, now with three budget levers.

**DOE factors ($3^3$)** *(revised in pass 2)*: $N\in\{20,40,60\}$; $L_{TS}\in\{5,15,30\}$; $p_{ls}\in\{0.25,0.5,1.0\}$. These are the three parameters that split the budget between evolution and local search.
* $p_m$ is dropped as a factor. Once children receive tabu local search, mutation is a weak lever (it was already weak in HW3), so it is fixed at $p_m=0.3$.
* Also fixed: $p_c=0.9$ (flat in HW3), binary tournament, $\theta=0.5$, and $L_c$ from the shared Stage 0 pilot (§9).

---

## 8. Bi-objective handling: Pareto front, no scalarisation

* **Search:** TJIT-MA compares solutions only by **Pareto dominance** (29). Among mutually non-dominated choices, the tie-breakers are crowding distance (38) or hypervolume contribution (35). No weight $\alpha$ appears anywhere in the search.
* **Output:** one approximation front per run, the final archive $\mathcal{A}$ (32).
* **Seeding both ends:** the two extreme points of the true front are the lexicographic optima, $\operatorname{lexmin}(C_{\max},T_{\max})$ and $\operatorname{lexmin}(T_{\max},C_{\max})$. STBC's LPT and EDD views (25) start near them.
* **Comparison with Hulett & Damodaran (2026), who used a weighted sum.** For each of their weights, the best weighted value on our front is a fair *post-hoc* read-out, because every weighted-sum optimum lies on the front:

  $$
  Z_\alpha(\mathcal{A})=\min_{x\in\mathcal{A}}\bigl[\alpha\,C_{\max}(x)+(1-\alpha)\,T_{\max}(x)\bigr],\qquad \alpha\in\{0,0.25,0.5,0.75,1\} \tag{44}
  $$

  The front also contains non-supported trade-offs that no weight can return (course notes, L9 Part II).
* **Exact fronts for $n=10$ (ε-constraint, course notes L9).** Solve the MILP repeatedly, with a tiny $\eta$ making each solution lexicographic. Start from $\varepsilon_0=+\infty$, record each solution, and stop when the MILP becomes infeasible. With $\Delta_T$ the smallest meaningful step in $T_{\max}$:

  $$
  \min\ C_{\max}+\eta\,T_{\max}\quad\text{s.t. MILP constraints},\ \ T_{\max}\le\varepsilon_q;\qquad \varepsilon_{q+1}=T_{\max}(x_q)-\Delta_T \tag{45}
  $$

---

## 9. Experimental plan

### 9.1 Instances (generated in pass 2: `code/instances.py`, files in `instances/`)

* **Generator:**
  * $p_{jm}\sim U\{2,\dots,8\}$ independently for every (job, machine) pair, so the machines are unrelated; $p^{(2)}_j\sim U\{3,\dots,8\}$.
  * Size classes: Q4 means $Q=4$, $s_j\sim U\{1,2\}$ (IISE example); Q8 means $Q=8$, $s_j\sim U\{1,\dots,4\}$.
  * $T_0=120$ °C, $T_{\min}=70$ °C.
  * Thermal scenarios are set by $\kappa=W/\bar p^{(1)}$, then converted to cooling rates, so "tight" means the same thing at every size:

  $$
  \kappa\in\begin{cases}[2,4]&\text{loose}\\ [1,2]&\text{moderate}\\ [0.4,1]&\text{tight}\end{cases},\qquad \lambda_j\sim U\Bigl[\frac{\ln(T_0/T_{\min})}{\kappa_{\max}\bar p^{(1)}},\ \frac{\ln(T_0/T_{\min})}{\kappa_{\min}\bar p^{(1)}}\Bigr] \tag{I1}
  $$

* **Due dates** (Potts–Van Wassenhove style, as in your HW2 instances): $L$ is the makespan of the LPT next-fit thermal greedy plan, and each due date is clipped so the job can be on time on its own:

  $$
  d_j=\max\Bigl\{\operatorname{round}\,U\bigl[L(1-TF-\tfrac{RDD}{2}),\ L(1-TF+\tfrac{RDD}{2})\bigr],\ \min_m p_{jm}+p^{(2)}_j\Bigr\} \tag{I2}
  $$

* **Diagnostics in `manifest.csv`:**
  * lower bounds (27c);
  * stage balance $\mathrm{bal}=\text{Stage 1 bound}/\text{chamber bound}$;
  * the share of job pairs that can share one cell;
  * **thermal impact**, how much worse the greedy plan gets with the real windows than with $W=\infty$;
  * EDD and LPT greedy fronts, and ASAP feasibility.

  Every file carries a SHA-256 fingerprint, checked by `load()`.

* **Pass-2 finding that shaped the set:** under JIT timing the windows bind **only when Stage 1 is near-critical**. A batch's jobs can otherwise be spread across machines, at most one per cell. With $m\ge 3$ and Q4, the thermal impact was 0 % on every instance. So stage balance is a deliberate design factor:

| ID | $n$ | $m$ | thermal | size class | TF | RDD | $W$ range | bal | thermal impact | regime |
|---|---|---|---|---|---|---|---|---|---|---|
| G1 | 20 | 2 | loose | Q4 | 0.6 | 0.4 | 10.1–17.9 | 0.94 | 0.0 % | Stage 1 near-critical, windows slack |
| G2 | 20 | 2 | tight | Q8 | 0.4 | 0.8 | 2.0–4.9 | 0.99 | 15.8 % | windows bind |
| G3 | 50 | 2 | moderate | Q4 | 0.5 | 0.6 | 5.0–9.8 | 0.96 | 11.2 % | windows bind |
| G4 | 50 | 3 | loose | Q8 | 0.7 | 0.3 | 10.1–20.0 | 0.65 | 0.0 % | chamber-bound |
| G5 | 100 | 2 | tight | Q4 | 0.6 | 0.5 | 2.0–4.8 | 0.86 | 16.3 % | windows bind |
| G6 | 100 | 3 | moderate | Q8 | 0.4 | 0.7 | 5.0–9.9 | 0.60 | 0.2 % | chamber-bound |

* **Coverage:** each $n$ and each thermal level appears twice, and both regimes are covered.
* **Provisional holdout:** a 12-instance IISE-like grid ($n\in\{10,20,50,100\}$ × 3 thermal levels, $m=2$, Q4) in `instances/holdout_provisional/`, used for testing only until the official IISE instances arrive.
* **Seeds:** 26100–26105 (calibration) and 26900–26911 (holdout).

### 9.2 Budgets, pilot and DOE

* **Budget:** $\mathcal{B}=200{,}000$ exact evaluations per front. This equals the IISE PSO's total effort for its front: 5 $\alpha$-runs × 200 particles × 200 iterations. Hypervolume-versus-evaluations curves also show how good the front is at 40,000.
* **Stage budgets** *(revised in pass 2)*: screening uses **50k** evaluations and confirmation the **full 200k**. v2 screened at 25k, which favours configurations that converge fast; your HW3 GA was still improving when its budget ran out.
* **Stage 0 pilot** *(new)*: $L_c\in\{8,16,32\}$ for PARETO-TABU-LS alone (multi-start from the STBC views) on G1–G6, 3 replications at 50k. The winner is then frozen. This settles the neighbourhood-breadth question once instead of turning both DOEs into $3^4$ designs, just as the HW4 variant pilots settled design choices before the factorials.
* **Compute estimate:** decode 0.17 ms at $n=100$; algorithm overhead is assumed to be about 3× and must be measured. That gives about 5 / 12 / 25 s per 50k run and about 20 / 50 / 100 s per 200k run for $n=20/50/100$.
  * Screening: about 75 min (324 runs).
  * Confirmation with switches (§9.3, 270 runs at 200k): about 5 h.
  * Total: about 10–11 CPU-hours. The runs are independent, so 8 parallel workers (local cores or several Colab sessions) bring this down to about 1.5 h.
  * Fallback if time is short: 3 confirmation replications instead of 5 (270 runs, about 5 h).
### 9.3 Method selection protocol *(v4)*

1. **Tune** TJIT-MA with its tabu component on (`tabu`) by a $3^3$ DOE (screening at 50k, §9.2).
2. **Confirm with the switches.** Run the three screening finalists at the full 200k on G1–G6 with 5 replications, *in every switch setting*: TJIT-MA(`tabu`/`descent`/`none`). That is $3\times3\times6\times5=270$ runs. This gives tuned results and the tabu ablation in one stage.
3. **Select** the best (configuration, switch) by mean RHD (46) over the 30 instance-replication pairs. Following your HW4 rule, any candidate within **0.25 percentage points** of the best that is at least **10 % faster** is preferred. Report a paired Wilcoxon test (instance × replication) between the winner and the runner-up as supporting evidence.
4. **Freeze, then run the test set.** The winner is frozen before any run on the holdout or official IISE instances, so the test instances never influence a choice.

### 9.4 Baselines, metrics and analysis

* **Baselines:**

  * six dispatching rules (ASAP and TJIT), forming a "rule front" from their non-dominated results;
  * STBC;
  * the exact ε-constraint front (45) for $n=10$ (PuLP/CBC, `check_milp.py` model).
* **Front-quality metrics.** $\mathcal{A}_{\text{ref}}$ is the union of all fronts found for the instance, and its hypervolume $HV_{\text{ref}}$ uses (34) with $\mathbf r=(1.1,1.1)$ in the normalised space (33). For a front of $N$ points $\tilde f^{(i)}$:

  * **Relative hypervolume deficit (the DOE response):**

    $$
    RHD=\frac{HV_{\text{ref}}-HV(\mathcal{A})}{HV_{\text{ref}}}\times 100\% \tag{46}
    $$
  * **Number of non-dominated solutions:** $\mathrm{NNDS}=\lvert\mathcal{A}\rvert$.
  * **Mean ideal distance and its spread (SNS):**

    $$
    D_i=\sqrt{\bigl(\tilde f_1^{(i)}\bigr)^2+\bigl(\tilde f_2^{(i)}\bigr)^2},\qquad \mathrm{MID}=\frac1N\sum_{i=1}^{N}D_i \tag{47}
    $$

    $$
    \mathrm{SNS}=\sqrt{\frac{1}{N-1}\sum_{i=1}^{N}\bigl(D_i-\mathrm{MID}\bigr)^2} \tag{48}
    $$
  * **Spacing**, using the Manhattan distance to the nearest neighbour:

    $$
    d_i=\min_{k\neq i}\sum_{l=1}^{2}\bigl\lvert f_l^{(i)}-f_l^{(k)}\bigr\rvert,\qquad S=\sqrt{\frac{1}{N-1}\sum_{i=1}^{N}\bigl(\bar d-d_i\bigr)^2} \tag{49}
    $$
  * **Maximum spread:**

    $$
    \mathrm{MS}=\sqrt{\sum_{l=1}^{2}\Bigl(\max_i f_l^{(i)}-\min_i f_l^{(i)}\Bigr)^2} \tag{50}
    $$
  * **Reference points recovered:**

    $$
    \mathrm{Rec}=\frac{\lvert\mathcal{A}\cap\mathcal{A}_{\text{ref}}\rvert}{\lvert\mathcal{A}_{\text{ref}}\rvert} \tag{51}
    $$
* **Other reported metrics:**

  * feasibility rate and CPU time;
  * best/worst/mean/standard deviation of $HV$ over replications, and the post-hoc read-outs (44);
  * % improvement of the final front over the initial STBC front (the project requirement), measured in hypervolume:

    $$
    \Delta HV\% =\frac{HV(\mathcal{A}_{\text{final}})-HV(\mathcal{A}_{\text{init}})}{HV(\mathcal{A}_{\text{init}})}\times 100\% \tag{52}
    $$
* **DOE analysis:** $RHD$ (46) is one number per run, so the same two-stage $3^3$ design and blocked ANOVA as HW2–HW4 apply. Factors $A,B,C$ are at levels $i,j,k$; instance $h$ is the block, and replication $r$ goes into the error term:

  $$
  RHD_{ijkhr}=\mu+\tau_h+A_i+B_j+C_k+(AB)_{ij}+(AC)_{ik}+(BC)_{jk}+\epsilon_{ijkhr} \tag{53}
  $$
* **Ablations:** TJIT vs ASAP decoding; tabu on/off; BPX vs uniform crossover on $\beta$; critical-path targeting vs random moves; extreme intensification on/off.
* **Sensitivity checks (if time permits):** one factor at a time for the fixed settings with the weakest justification: the zone width $\tfrac12\bar P$ (30), the floor $p_{\min}=0.2$ (27) and the random share $\varepsilon_r=0.15$.
