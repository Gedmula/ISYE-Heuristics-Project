"""Runs config.PHASE: every arm x instance x seed, in parallel, resumable (a run whose JSON file exists is skipped).

    python doe_rsm/run.py             (from code/)

Seeds are common random numbers: the run seed depends on (instance, seed index) only, not on the arm, so every arm
starts from the same random stream on the same instance and arm differences are paired."""
import glob
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from doe_rsm import config as cfg                               # noqa: E402
from doe_rsm.design import arms                                 # noqa: E402
from doe.pipeline import execute, seed_of                       # noqa: E402

NAME = re.compile(r"^TR(\d+)J_R(\d+)_(Loose|Moderate|Tight)$")


def tuning_instances():
    """{name: (path, n, replicate, class)} of instances/tuning_rsm/."""
    out = {}
    for p in sorted(glob.glob(os.path.join(cfg.INSTANCES, "*.json"))):
        m = NAME.match(os.path.basename(p)[:-5])
        if m:
            out[m.group(0)] = (p, int(m.group(1)), int(m.group(2)), m.group(3).lower())
    if not out:
        raise SystemExit(f"no tuning instances in {cfg.INSTANCES}: run python doe_rsm/make_instances.py first")
    return out


HOLDOUT_NAME = re.compile(r"^HR(\d+)J_R(\d+)_(Loose|Moderate|Tight)$")


def holdout_instances():
    """{name: (path, n, replicate, class)} of instances/holdout_rsm/ (phase 3 only; never the official instances)."""
    out = {}
    for p in sorted(glob.glob(os.path.join(cfg.HOLDOUT, "*.json"))):
        m = HOLDOUT_NAME.match(os.path.basename(p)[:-5])
        if m:
            out[m.group(0)] = (p, int(m.group(1)), int(m.group(2)), m.group(3).lower())
    if not out:
        raise SystemExit(f"no holdout instances in {cfg.HOLDOUT}: run python doe_rsm/make_instances.py holdout")
    return out


def specs(phase):
    if phase == "phase3":
        return specs_phase3()
    insts = tuning_instances()
    budget = 3_000 if cfg.DRY_RUN else cfg.BUDGET
    out_root = cfg.out_dir(phase)
    res = []
    for arm, coded, params, seeds, (sizes, reps) in arms(phase):
        for name, (path, n, rep, th) in insts.items():
            if n not in sizes or rep not in reps:
                continue
            ks = seeds[n] if isinstance(seeds, dict) else seeds      # seeds may depend on size
            if cfg.DRY_RUN:
                ks = ks[:2]
            for k in ks:
                res.append(dict(stage=phase, alg="tjitma", config_id=arm, switch="tabu", params=params, coded=coded,
                                instance=name, instance_path=path, n=n, replicate=rep, thermal=th, rep=k,
                                budget=budget, seed=seed_of("doe_rsm", name, k),
                                out=os.path.join(out_root, "runs", f"{arm}__{name}__s{k}.json"), keep_plans=False))
    return res


def specs_phase3():
    """Every arm x holdout instance x seed.  The seed depends on (instance, seed index) only: common random numbers."""
    insts = holdout_instances()
    budget = 3_000 if cfg.DRY_RUN else cfg.BUDGET
    out_root = cfg.out_dir("phase3")
    res = []
    for arm, _, params, seeds, _ in arms("phase3"):
        for name, (path, n, num, th) in insts.items():
            for k in (seeds[:2] if cfg.DRY_RUN else seeds):
                res.append(dict(stage="phase3", alg="tjitma", config_id=arm, switch="tabu", params=params, coded=None,
                                instance=name, instance_path=path, n=n, replicate=num, thermal=th, rep=k,
                                budget=budget, seed=seed_of("doe_rsm_phase3", name, k),
                                out=os.path.join(out_root, "runs", f"{arm}__{name}__s{k}.json"), keep_plans=False))
    return res


OFFICIAL_DIRS = [os.path.normcase(os.path.join(cfg.PROJECT, "instances", "iise")),
                 os.path.normcase(os.path.join(os.path.dirname(cfg.PROJECT), "Data"))]


def assert_not_official(S):
    """The DOE never runs an official instance (user's rule): refuse any spec whose instance is one."""
    bad = [s["instance"] for s in S if re.match(r"^\d+Jobs_Instance\d+_", s["instance"])
           or any(os.path.normcase(os.path.abspath(s["instance_path"])).startswith(d) for d in OFFICIAL_DIRS)]
    if bad:
        raise SystemExit(f"refused: {len(bad)} runs on official instances (e.g. {bad[0]})")


def main():
    phase = cfg.PHASE
    S = specs(phase)
    assert_not_official(S)
    os.makedirs(cfg.out_dir(phase), exist_ok=True)
    with open(os.path.join(cfg.out_dir(phase), "design.json"), "w") as f:
        json.dump([dict(arm=a, coded=c, params=p, seeds=s, sizes=z[0] if z else None, replicates=z[1] if z else None)
                   for a, c, p, s, z in arms(phase)], f, indent=1)
    print(f"{phase}: {len(S)} runs, budget {S[0]['budget']:,}, {cfg.WORKERS} workers -> {cfg.out_dir(phase)}")
    t0 = time.perf_counter()
    execute(S, cfg.WORKERS)
    print(f"done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
