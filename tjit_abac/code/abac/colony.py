"""The TJIT-ABAC colony loop (Thermal Just-In-Time Artificial Bee-Ant Colony).

    init       SN food sources: non-dominated deterministic STBC plans (<= SN/3), randomised STBC (50 %), perturbed STBC
               (20 %), random feasible plans (rest); duplicates rejected
    hives      every cycle the sources are ranked by (C_max, T_max) and split into H equal hives, from the C_max end
               (hive 0) to the T_max end (hive H-1); one shared Pareto archive, sliced into H regions by C_max; each
               region's queen is its archive point with the largest exclusive hypervolume contribution
    employed   a C-end source repacks with probability p_repack (the learned repack, repack.py); otherwise, with the
               ramped probability p_queen, a batch block is transplanted from the hive's queen (then one repair); else
               a bee: front-directed candidate list (Lc moves, C/T/R pools, targeted C-moves), chosen by the hive filter
               (C- and T-end hives) or by partner bias (knee hive), up to employed_best_of evaluations
    onlooker   round(onlooker_ratio * SN) bees pick sources by roulette on (Pareto rank, crowding) x (recent successes
               + 1) and do the same step (up to onlooker_best_of evaluations; path moves only for stagnating sources)
    repair     after every accepted move one repair (rules 10-12, D10, D11), kept if it weakly dominates the source
    mating     every mating_every cycles each queen is crossed with drones (best sources of the other hives, archive
               members); a worker improves each brood; the best brood replaces the hive's worst source
    scout      a source with trial >= limit is rebuilt: with p_rand a randomised STBC plan, else a directed
               destruction-construction from the largest archive gap of the hive's region (the C-end hive rebuilds the
               destroyed share with the learned repack)
    memory     one co-batching memory per hive (memory.py), learned from the archive points of the hive's region and
               from every accepted move; it guides the ant rebuild of the repack
    seen       a plan already evaluated (up to identical jobs) is never evaluated again (rules 7-9)

Acceptance (every bee): the candidate replaces the source if it dominates it, or if the source does not dominate it and
it entered the archive.  Every decoded plan costs one unit of the budget and is offered to the archive.
"""
import collections
import random
import time

from .archive import Archive
from .config import ABACParams
from .construct import deterministic_set, randomized, random_plan
from .decoder import decode, objectives
from .hive import (canonical_key, directed_plan, elect_queens, filter_delta, hive_key, repair_candidates,
                   scout_target, shrunk_batches, transplant)
from .memory import HiveMemory
from .moves import apply, candidate_list, choose, generate
from .pareto import crowding, dominates, nondominated_sort, weakly_dominates
from .plan import batch_index, to_text
from .pruning import PlanView
from .targeted import d10_candidate, d11_candidate
from . import repack as RP


class BudgetSpent(Exception):
    pass


class LazySchedule:
    """An evaluated plan whose objectives are known but whose full Schedule (cells, states, ...) is built only if
    something asks for it (a kept source, a repair view, a later incremental decode).  The full decode starts from the
    same base and kmin, so every value is identical to an eager decode."""
    __slots__ = ("inst", "plan", "Cmax", "Tmax", "feasible", "_base", "_kmin", "_full")

    def __init__(self, inst, plan, base, kmin, Cmax, Tmax, feasible):
        self.inst, self.plan, self._base, self._kmin = inst, plan, base, kmin
        self.Cmax, self.Tmax, self.feasible, self._full = Cmax, Tmax, feasible, None

    def obj(self):
        return (self.Cmax, self.Tmax)

    def full(self):
        if self._full is None:
            self._full = decode(self.inst, self.plan, self._base, self._kmin)
            self._base = None
        return self._full

    def __getattr__(self, name):                   # t, P, A, D, mstar, cells, states, plate
        return getattr(self.full(), name)


def full(sched):
    """The full Schedule behind a (possibly lazy) evaluated plan."""
    return sched.full() if isinstance(sched, LazySchedule) else sched


class Context:
    """Budget, archive and seen-plan memory of one run."""

    def __init__(self, inst, params):
        self.inst, self.p = inst, params
        self.evals = 0
        self.archive = Archive()
        self.seen = set()
        self._last_key = None
        self.t0 = time.perf_counter()

    def elapsed(self):
        return time.perf_counter() - self.t0

    def exhausted(self):
        return self.evals >= self.p.budget or (self.p.time_limit and self.elapsed() >= self.p.time_limit)

    def _key(self, plan):
        """The key of the last plan asked about is kept, so is_seen() followed by evaluate() hashes it once."""
        last = self._last_key
        if last is not None and last[0] is plan:
            return last[1]
        k = canonical_key(self.inst, plan)
        self._last_key = (plan, k)
        return k

    def is_seen(self, plan):
        return self._key(plan) in self.seen

    def evaluate(self, plan, base=None, kmin=0):
        if self.exhausted():
            raise BudgetSpent
        self.evals += 1
        self.seen.add(self._key(plan))
        if isinstance(base, LazySchedule):
            base = base.full()
        C, T, feasible = objectives(self.inst, plan, base, kmin)
        s = LazySchedule(self.inst, plan, base, kmin, C, T, feasible)
        entered = feasible and self.archive.offer((C, T), plan)
        return s, entered


class Source:
    __slots__ = ("sid", "plan", "sched", "trial", "origin", "_view", "hive", "succ")

    def __init__(self, sid, sched, origin, window=10):
        self.sid, self.sched, self.plan, self.trial, self.origin = sid, sched, sched.plan, 0, origin
        self._view = None
        self.hive = 0
        self.succ = collections.deque(maxlen=window)

    def view(self, inst):
        if self._view is None:
            self._view = PlanView(inst, self.sched)
        return self._view

    def replace(self, sched, origin=None):
        """New plan for this source.  With ``origin`` (a scout or brood) it is a new food source, so its
        recent-success record starts empty; without it, the bee improved the same source."""
        sched = full(sched)
        self.sched, self.plan, self._view = sched, sched.plan, None
        if origin:
            self.origin = origin
            self.succ.clear()

    def obj(self):
        return self.sched.obj()


def _perturb(ctx, plan, rng, k_moves):
    sched = decode(ctx.inst, plan)              # re-sweeping an evaluated plan is free
    for _ in range(k_moves):
        c = generate(PlanView(ctx.inst, full(sched)), "R", rng, pruning=False)
        if c:
            plan = apply(plan, c)
            sched, _ = ctx.evaluate(plan)       # every new plan costs one evaluation
    return plan


def _init_sources(ctx, rng):
    inst, p = ctx.inst, ctx.p
    seen, sources = set(), []
    window = p.recruit_window

    def add(plan, origin):
        if plan in seen or len(sources) >= p.SN:
            return False
        sched, _ = ctx.evaluate(plan)
        if not sched.feasible:
            return False
        seen.add(plan)
        sources.append(Source(len(sources), sched, origin, window))
        return True

    det = []
    for plan, label in deterministic_set(inst):
        sched, _ = ctx.evaluate(plan)
        det.append((sched, label))
    objs = [s.obj() for s, _ in det]
    nd = nondominated_sort(objs)[0] if objs else []
    for i in nd[:max(1, p.SN // 3)]:
        add(det[i][0].plan, det[i][1])
    for kind, q in (("rand", round(0.5 * p.SN)), ("pert", round(0.2 * p.SN))):
        tries = 0
        target = min(p.SN, len(sources) + q)
        while len(sources) < target and tries < 5 * q + 5:
            tries += 1
            if kind == "rand":
                add(*randomized(inst, rng))
            else:
                base, label = rng.choice(det)
                add(_perturb(ctx, base.plan, rng, rng.randint(1, 4)), f"perturbed {label.split(',')[0]}")
    tries = 0
    while len(sources) < p.SN and tries < 10 * p.SN:
        tries += 1
        add(*random_plan(inst, rng))
    while len(sources) < p.SN:                     # tiny instances: allow duplicates
        src = rng.choice(sources)
        sources.append(Source(len(sources), src.sched, src.origin + " (copy)", window))
    return sources


def _onlooker_probs(sources):
    objs = [s.obj() for s in sources]
    fronts = nondominated_sort(objs)
    w = [0.0] * len(sources)
    for r, f in enumerate(fronts):
        cd = crowding(objs, f)
        for i in f:
            w[i] = (1.0 / (1 + r)) * (1.0 + min(cd[i], 1.0))
    tot = sum(w)
    return [x / tot for x in w]


def _assign_hives(sources, H):
    """Hive roles follow the current front position: rank by (C_max, T_max) and split into H equal hives."""
    order = sorted(sources, key=lambda x: (x.obj()[0], x.obj()[1], x.sid))
    for r, x in enumerate(order):
        x.hive = min(H - 1, r * H // len(order))


def run_abac(inst, params=None, **overrides):
    """Run TJIT-ABAC on one instance.  ``params`` is an ABACParams (default: the tuned settings); keyword overrides
    change single values.  Returns a dict: front, plans, evals, seconds, cycles, history, stats, ..."""
    p = ABACParams(**{**(params or ABACParams()).to_dict(), **overrides}).check()
    rng = random.Random(p.seed)
    ctx = Context(inst, p)
    limit = p.limit(inst["n"])
    H = max(1, p.hives)
    history = []
    stats = dict(employed=[0, 0], onlooker=[0, 0], scout=0, partner_used=0, no_candidate=0,
                 kinds={}, objectives={"C": [0, 0], "T": [0, 0], "R": [0, 0]})
    events = dict(transplant=[0, 0], repair=[0, 0], seen_skip=0, seen_other=0, mating_broods=0, mating_replaced=0,
                  directed_scouts=0, random_scouts=0, repair_any=[0, 0])
    stats["events"] = events
    cycle = 0
    sources = []
    queens = [None] * H
    mem = HiveMemory(inst, H, p)
    stats["memory"] = mem.stats
    rp_ap = RP.ant_params(p)
    rp = dict(tried=0, accepted=0, entered=0, fewer_batches=0, seen=0, infeasible=0, scouts=0)
    stats["repack"] = rp
    qcache = {}

    def settle(src, sched, entered):
        """Acceptance rule: dominates the source, or not dominated by it and entered the archive."""
        v, before = sched.obj(), src.obj()
        accepted = sched.feasible and (dominates(v, before) or (not dominates(before, v) and entered))
        if accepted:
            src.replace(sched)
            src.trial = 0
        else:
            src.trial += 1
        src.succ.append(1 if accepted else 0)
        return accepted

    def count(phase, c, accepted, used_partner):
        stats[phase][0] += 1
        stats[phase][1] += accepted
        stats["partner_used"] += used_partner
        kk = stats["kinds"].setdefault(c["kind"], [0, 0])
        kk[0] += 1; kk[1] += accepted
        oo = stats["objectives"].setdefault(c["objective"], [0, 0])
        oo[0] += 1; oo[1] += accepted

    def bee(phase, src, partner):
        """One bee on src: candidate list, choice (hive filter or partner bias), up to best-of evaluations."""
        view = src.view(inst)
        eps_r = 0.0 if src.trial >= limit / 2 else None      # stagnating source: path moves only
        cands, _ = candidate_list(view, ctx.archive, p, rng, eps_r)
        if not cands:
            src.trial += 1
            src.succ.append(0)
            stats["no_candidate"] += 1
            return
        m_try = p.onlooker_best_of if phase == "onlooker" else p.employed_best_of
        pb = batch_index(partner.plan) if partner is not None and p.partner_bias > 0 else None
        use_filter = H > 1 and src.hive in (0, H - 1)
        before = src.obj()
        plan_before = src.plan
        accepted, tried = False, 0
        sched, entered = None, False
        fscore = {}                                    # candidate id -> hive-filter score, computed once per bee
        while True:
            if use_filter and rng.random() < p.filter_p:
                for x in cands:
                    if id(x) not in fscore:
                        fscore[id(x)] = filter_delta(inst, src.hive, H, src.plan, apply(src.plan, x))
                c = min(cands, key=lambda x: (fscore[id(x)], rng.random()))
                used_partner = False
            else:
                c, used_partner = choose(view, cands, rng, pb, p.partner_bias)
            new_plan = apply(src.plan, c)
            if ctx.is_seen(new_plan):                      # rules 7-9: take the next candidate, free of charge
                events["seen_skip"] += 1
            else:
                tried += 1
                sched, entered = ctx.evaluate(new_plan, base=src.sched, kmin=c["kmin"])
                v = sched.obj()
                accepted = sched.feasible and (dominates(v, before) or (not dominates(before, v) and entered))
                if accepted or tried >= m_try:
                    break
            if len(cands) <= 1:
                break
            cands = [x for x in cands if x is not c]
        if accepted:
            src.replace(sched)
            src.trial = 0
            mem.moved(src.hive, plan_before, src.sched)
        else:
            src.trial += 1
        src.succ.append(1 if accepted else 0)
        if tried == 0:                                     # every candidate was a plan already evaluated
            stats["no_candidate"] += 1
            return
        if accepted:
            post_repair(src, plan_before)
        count(phase, c, accepted, used_partner)

    def repack(src):
        """A C-end employed bee rebuilds a window of batches around the most wasteful C-path batch (learned repack)."""
        view = src.view(inst)
        k0, k1 = RP.window(inst, view, rng, p.rp_lo, p.rp_hi)
        before, plan_before = src.obj(), src.plan
        r = RP.rebuild(inst, mem.ph[src.hive], rng, rp_ap, src.plan, k0, k1, before[0])
        accepted = False
        if not r.feasible:
            rp["infeasible"] += 1
        elif r.plan == src.plan or ctx.is_seen(r.plan):
            rp["seen"] += 1
        else:
            sched, entered = ctx.evaluate(r.plan, base=src.sched, kmin=k0)
            rp["tried"] += 1
            v = sched.obj()
            accepted = sched.feasible and (dominates(v, before) or (not dominates(before, v) and entered))
            if accepted:
                rp["accepted"] += 1
                rp["entered"] += bool(entered)
                rp["fewer_batches"] += len(sched.plan) < len(plan_before)
                src.replace(sched)
                src.trial = 0
                mem.moved(src.hive, plan_before, src.sched)
                post_repair(src, plan_before)
        if not accepted:
            src.trial += 1
        src.succ.append(1 if accepted else 0)

    def employed(s):
        """An employed bee: queen transplant with the ramped probability, else an ordinary bee."""
        partner = partner_of(s)
        u = rng.random()
        if u < p.p_queen(ctx.evals / p.budget):
            return queen_move(s, partner)
        return bee("employed", s, partner)

    def repair_list(view, changed):
        rc = repair_candidates(view, changed)
        for c in (d10_candidate(view), d11_candidate(view, changed)):
            if c:
                rc.append(c)
        return rc

    def post_repair(src, plan_before):
        """One repair of a source just accepted by a bee; kept if it weakly dominates it."""
        rc = repair_list(PlanView(inst, full(src.sched)), shrunk_batches(plan_before, src.plan) or {0})
        if not rc:
            return
        c2 = rc[0]
        plan2 = apply(src.plan, c2)
        if ctx.is_seen(plan2):
            events["seen_other"] += 1
            return
        s2, _ = ctx.evaluate(plan2, base=src.sched, kmin=c2["kmin"])
        kept = s2.feasible and weakly_dominates(s2.obj(), src.obj())
        events["repair_any"][0] += 1
        events["repair_any"][1] += kept
        if kept:
            before_repair = src.plan
            src.replace(s2)
            mem.moved(src.hive, before_repair, src.sched)

    def queen_sched(entry):
        plan = entry[1]
        s = qcache.get(plan)
        if s is None:
            s = decode(inst, plan)                  # re-sweeping an archived plan is free
            if len(qcache) > 256:
                qcache.clear()
            qcache[plan] = s
        return s

    def queen_move(src, partner):
        """Batch transplant from the hive's queen, then one repair; an ordinary bee when the queen offers nothing."""
        q = queens[src.hive]
        if q is None or q[1] == src.plan:
            return bee("employed", src, partner)
        r = transplant(inst, src.sched, queen_sched(q), rng)
        if r is None:
            return bee("employed", src, partner)
        c = dict(kind="plan", plan=r[0], kmin=r[1], objective="Q", label="transplant from the queen")
        plan_before = src.plan
        new_plan = apply(src.plan, c)
        if ctx.is_seen(new_plan):
            events["seen_skip"] += 1
            src.trial += 1
            src.succ.append(0)
            return
        sched, entered = ctx.evaluate(new_plan, base=src.sched, kmin=c["kmin"])
        if sched.feasible:
            rc = repair_list(PlanView(inst, full(sched)), shrunk_batches(src.plan, new_plan))
            if rc:
                c2 = rc[0]
                plan2 = apply(new_plan, c2)
                if ctx.is_seen(plan2):
                    events["seen_other"] += 1
                else:
                    s2, e2 = ctx.evaluate(plan2, base=sched, kmin=c2["kmin"])
                    kept = s2.feasible and weakly_dominates(s2.obj(), sched.obj())
                    events["repair"][0] += 1
                    events["repair"][1] += kept
                    if kept:
                        sched, entered = s2, entered or e2
        accepted = settle(src, sched, entered)
        if accepted:
            mem.moved(src.hive, plan_before, src.sched)
        events["transplant"][0] += 1
        events["transplant"][1] += accepted
        count("employed", c, accepted, False)

    def region_frame():
        objs = ctx.archive.objs()
        if not objs:
            return (0.0, 0.0), (1.0, 1.0)
        ideal = (min(o[0] for o in objs), min(o[1] for o in objs))
        span = (max(max(o[0] for o in objs) - ideal[0], 1e-9), max(max(o[1] for o in objs) - ideal[1], 1e-9))
        return ideal, span

    def best_and_worst(h, ideal, span):
        members = [s for s in sources if s.hive == h]
        if not members:
            return None, None
        key = lambda s: hive_key(h, H, s.obj(), ideal, span)
        return min(members, key=key), max(members, key=key)

    def mating_flights():
        ideal, span = region_frame()
        for h in range(H):
            q = queens[h]
            if q is None:
                continue
            qs = queen_sched(q)
            drones = []
            for g in range(H):
                if g != h:
                    b, _ = best_and_worst(g, ideal, span)
                    if b is not None and b.plan != q[1]:
                        drones.append(b.sched)
            if len(drones) < p.drones:
                taken = {d.plan for d in drones} | {q[1]}
                pool = [it for it in ctx.archive.items if it[1] not in taken]
                while len(drones) < p.drones and pool:
                    drones.append(queen_sched(pool.pop(rng.randrange(len(pool)))))
            broods = []
            for d in drones[:p.drones]:
                r = transplant(inst, qs, d, rng)
                if r is None:
                    continue
                if ctx.is_seen(r[0]):
                    events["seen_other"] += 1
                    continue
                sched, _ = ctx.evaluate(r[0], base=qs, kmin=r[1])
                if not sched.feasible:
                    continue
                events["mating_broods"] += 1
                for _ in range(p.worker_steps):              # the worker: short improving search on the brood
                    cands, _ = candidate_list(PlanView(inst, full(sched)), ctx.archive, p, rng, 0.0)
                    if not cands:
                        break
                    c = rng.choice(cands)
                    np_ = apply(sched.plan, c)
                    if ctx.is_seen(np_):
                        events["seen_other"] += 1
                        continue
                    s2, e2 = ctx.evaluate(np_, base=sched, kmin=c["kmin"])
                    if s2.feasible and (dominates(s2.obj(), sched.obj())
                                        or (not dominates(sched.obj(), s2.obj()) and e2)):
                        sched = s2
                broods.append(sched)
            if broods:
                best = min(broods, key=lambda b: hive_key(h, H, b.obj(), ideal, span))
                _, worst = best_and_worst(h, ideal, span)
                if worst is not None and best.plan != worst.plan and not dominates(worst.obj(), best.obj()):
                    worst.replace(best, f"brood of the hive {h + 1} queen")
                    worst.trial = 0
                    events["mating_replaced"] += 1

    def scout(s):
        if len(ctx.archive) == 0 or rng.random() < p.p_rand:
            plan, origin = randomized(inst, rng)
            origin = "scout: " + origin
            events["random_scouts"] += 1
        else:
            base = scout_target(ctx.archive, s.hive, H, rng, p.p_extreme)
            if H > 1:
                view = "LPT" if s.hive == 0 else ("EDD" if s.hive == H - 1 else "BLEND")
            else:
                view = rng.choice(("LPT", "EDD", "BLEND"))
            plan = None
            if H > 1 and s.hive == 0:                                  # the C-end scout repacks
                k0, k1 = RP.scout_window(base, inst["n"], rng, p.destroy_min, p.destroy_max)
                r = RP.rebuild(inst, mem.ph[0], rng, rp_ap, base, k0, k1, ctx.archive.objs()[0][0])
                if r.feasible:
                    plan, view = r.plan, "learned repack"
                    rp["scouts"] += 1
            if plan is None:
                plan = directed_plan(inst, base, view, rng, p.destroy_min, p.destroy_max)
            origin = f"scout: directed rebuild ({view})"
            if ctx.is_seen(plan):
                events["seen_other"] += 1
                plan, origin = randomized(inst, rng)
                origin = "scout: " + origin + " (the directed rebuild was already seen)"
                events["random_scouts"] += 1
            else:
                events["directed_scouts"] += 1
        sched, _ = ctx.evaluate(plan)
        s.replace(sched, origin)
        s.trial = 0
        stats["scout"] += 1

    def partner_of(s):
        if H > 1:
            mates = [x for x in sources if x is not s and x.hive == s.hive]
            if mates:
                return rng.choice(mates)
        return rng.choice([x for x in sources if x is not s]) if len(sources) > 1 else None

    try:
        sources = _init_sources(ctx, rng)
        if H > 1:
            _assign_hives(sources, H)
        history.append((ctx.evals, ctx.elapsed(), ctx.archive.objs()))
        while not ctx.exhausted():
            cycle += 1
            queens = elect_queens(ctx.archive, H)
            if H > 1:                                       # hive roles follow the current front position
                _assign_hives(sources, H)
                queens = elect_queens(ctx.archive, H)
            # employed bees ---------------------------------------------------------------------------------------
            for s in sources:
                if s.hive == 0 and rng.random() < p.p_repack:
                    repack(s)
                    continue
                employed(s)
            # onlooker bees ---------------------------------------------------------------------------------------
            probs = _onlooker_probs(sources)
            probs = [w * (sum(s.succ) + 1) for w, s in zip(probs, sources)]   # the dance: recent success recruits
            tot = sum(probs)
            probs = [w / tot for w in probs]
            for _ in range(p.n_onlookers()):
                s = rng.choices(sources, weights=probs)[0]
                bee("onlooker", s, partner_of(s))
            # mating flights --------------------------------------------------------------------------------------
            if p.mating_every and cycle % p.mating_every == 0:
                queens = elect_queens(ctx.archive, H)
                mating_flights()
            # scout bees ------------------------------------------------------------------------------------------
            for s in sources:
                if s.trial >= limit:
                    scout(s)
            if cycle % p.hv_every == 0:
                history.append((ctx.evals, ctx.elapsed(), ctx.archive.objs()))
            mem.end_of_cycle(ctx.archive)
    except BudgetSpent:
        pass
    history.append((ctx.evals, ctx.elapsed(), ctx.archive.objs()))
    front = ctx.archive.items
    from .verify import verify_plan                    # independent check of every returned solution
    violations = [e for o, pl in front for e in verify_plan(inst, pl, o)]
    if violations:
        raise RuntimeError(f"{inst['name']}: returned an infeasible solution: {violations[:3]}")
    return dict(instance=inst["name"], n=inst["n"], params=p.to_dict(), evals=ctx.evals,
                seconds=ctx.elapsed(), cycles=cycle, limit=limit,
                front=[list(o) for o, _ in front],
                plans=[[list(map(list, b)) for b in pl] for _, pl in front],
                plan_text=[to_text(pl) for _, pl in front],
                history=history, stats=stats, verified=len(front))

