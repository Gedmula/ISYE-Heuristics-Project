"""Every parameter of TJIT-ABAC, with its tuned value as the default.

ABACParams() is the algorithm exactly as frozen for the official runs: the tuned values found by the five-stage
designed experiment (definitive screening, response surface, optimisation, verification, confirmation; see the
project report).  Change a value only for experiments; the official settings are these defaults.
"""
import math
from dataclasses import dataclass, asdict, fields


@dataclass
class ABACParams:
    # ---- budget -------------------------------------------------------------------------------------------------
    budget: int = 200_000          # exact evaluations per run (every decoded plan costs 1)
    time_limit: float = None       # optional wall-clock cap in seconds (None = budget only)
    seed: int = 1

    # ---- colony (tuned) -----------------------------------------------------------------------------------------
    SN: int = 15                   # food sources = employed bees (split into `hives` hives, 5 each)
    onlooker_ratio: float = 0.5    # onlookers per cycle = round(onlooker_ratio * SN)
    limit_trials: int = 40         # abandonment limit: failed trials before a source is scouted (the floor of the rule below)
    limit_factor: float = 2.0      # the limit grows with the instance: limit = max(limit_trials, ceil(limit_factor * n)); 0 = fixed
    hives: int = 3                 # front regions: C_max end, knee, T_max end

    # ---- neighbourhood (tuned: Lc, employed_best_of, eps_r, c_extra) -------------------------------------------
    Lc: int = 4                    # candidates a bee builds from the front-directed list
    employed_best_of: int = 3      # candidates an employed bee may evaluate (the first acceptable one wins)
    onlooker_best_of: int = 2      # candidates an onlooker may evaluate
    eps_r: float = 0.25            # share of random (R) moves in a list
    p_min: float = 0.2             # floor of the C/T split of the list
    max_tries: int = 6             # generator attempts per candidate slot
    sample_tries: float = 1.0      # scales the random tries of the swap / relocation samplers (80 / 60)
    c_extra: float = 0.15          # share of C draws given to the targeted moves (free-rider relocate, dominant swap,
    #                                ejection)
    partner_bias: float = 0.5      # knee hive: P(take the candidate that copies most pairings from the partner)
    filter_p: float = 1.0          # C- and T-end hives: P(take the hive filter's favourite candidate)

    # ---- queens, transplants, mating ----------------------------------------------------------------------------
    p_queen_start: float = 0.3     # P(an employed bee transplants a block from its hive's queen), at the start ...
    p_queen_end: float = 0.7       # ... and at the end of the run (linear in the evaluations used)
    mating_every: int = 5          # cycles between mating flights
    drones: int = 2                # drones per queen per flight
    worker_steps: int = 5          # improving steps a worker spends on each brood
    recruit_window: int = 10       # trials remembered per source for the onlooker recruitment

    # ---- scouts (tuned: p_rand) ---------------------------------------------------------------------------------
    p_rand: float = 0.1            # P(a scout builds a fresh randomised STBC plan instead of a directed rebuild)
    destroy_min: float = 0.1       # a directed scout removes U(destroy_min, destroy_max) of the jobs
    destroy_max: float = 0.3
    p_extreme: float = 0.1         # C- and T-end scouts: P(start from the hive's extreme archive point)

    # ---- co-batching memory (tuned: mem_rho) --------------------------------------------------------------------
    mem_rho: float = 0.3           # evaporation per cycle with deposits (MAX-MIN bounds: tau_max = 1 / mem_rho)
    mem_move_weight: float = 0.2   # weight of an accepted move's deposit against an archive point's
    mem_buckets: int = 10          # start-time buckets of t / C_max
    mem_c: float = 0.5             # start-time reading: c * direct + (1 - c) * mean over the earlier buckets

    # ---- learned repack of the C-end hive (tuned: p_repack, rp_hi) ----------------------------------------------
    p_repack: float = 0.2          # P(a C-end employed bee repacks instead of its usual move)
    rp_lo: float = 0.15            # share of the jobs a repack rebuilds: gamma ~ U(rp_lo, rp_hi)
    rp_hi: float = 0.6
    rp_alpha: float = 1.0          # the rebuild's exponent on the memory ...
    rp_beta: float = 4.0           # ... and on the heuristic
    rp_k: int = 2                  # candidates scored exactly per rebuild step
    rp_p_ext: float = 0.3          # P(a batch takes a job that delays its start once no free job is left)

    # ---- bookkeeping --------------------------------------------------------------------------------------------
    hv_every: int = 1              # record the archive every k cycles (convergence history)

    def limit(self, n=None):
        """The abandonment limit for an instance of n jobs: max(limit_trials, ceil(limit_factor * n)) failed trials
        (40 up to 20 jobs, 100 at 50, 200 at 100, 400 at 200).  Without n, or with limit_factor = 0, it is limit_trials."""
        k = int(self.limit_trials)
        if n and self.limit_factor > 0:
            k = max(k, math.ceil(self.limit_factor * n))
        return max(1, k)

    def p_queen(self, used):
        """Queen-transplant probability after ``used`` of the budget (0..1), linear ramp."""
        return self.p_queen_start + (self.p_queen_end - self.p_queen_start) * min(1.0, max(0.0, used))

    def n_onlookers(self):
        return max(1, round(self.onlooker_ratio * self.SN))

    def check(self):
        """Refuse settings the algorithm cannot run with."""
        if self.budget < 1 or self.SN < 2 or self.Lc < 1 or self.hives < 1 or self.hv_every < 1:
            raise ValueError("budget, SN (>= 2), Lc, hives and hv_every must be positive")
        if not 0 <= self.rp_lo < self.rp_hi <= 1:
            raise ValueError("need 0 <= rp_lo < rp_hi <= 1")
        if self.limit_trials < 1 or self.limit_factor < 0:
            raise ValueError("limit_trials must be positive and limit_factor >= 0")
        if not 0 < self.mem_rho <= 1:
            raise ValueError("mem_rho must be in (0, 1]")
        if self.time_limit is not None and self.time_limit <= 0:
            raise ValueError("time_limit must be positive or None")
        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        unknown = sorted(set(d) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown TJIT-ABAC parameters: {unknown}")
        return cls(**d)


TUNED = ABACParams().to_dict()     # the frozen settings (for reports and checks)
