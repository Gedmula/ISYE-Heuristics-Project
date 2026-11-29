"""Write the four extra tuning instances of the DOE extension to instances/tuning_ext/.  No command-line options.

    python doe_ext/make_instances.py      (from the code/ folder)

Each instance has the structure of the official set (2 Stage 1 machines, chamber capacity Q = 20, T0 = 120, Tmin = 70)
and its jobs are drawn with replacement from the pooled jobs of the official instances of the same size and thermal
class (a job keeps its Stage 1 times, chamber time, size, cooling rate and due date together), so the new instances
follow the official distribution without being any of the official instances.  Seeds are fixed, so the files are
reproducible.
"""
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from doe_ext import config as cfg                               # noqa: E402
from abac.instance import fingerprint                           # noqa: E402

OFFICIAL = os.path.join(cfg.ROOT, "instances", "official", "json")
NEW = [  # (file name, jobs, class, seed)
    ("E1_200Jobs_Loose", 200, "Loose", 61001),
    ("E2_200Jobs_Moderate", 200, "Moderate", 61002),
    ("E3_200Jobs_Tight", 200, "Tight", 61003),
    ("E4_100Jobs_Moderate", 100, "Moderate", 61004),
]


def pooled_jobs(n, scen):
    jobs, base = [], None
    for f in sorted(glob.glob(os.path.join(OFFICIAL, f"{n}Jobs_Instance*_{scen}.json"))):
        d = json.load(open(f))
        base = base or d
        for j in range(d["n"]):
            jobs.append((d["p1"][j], d["p2"][j], d["s"][j], d["lam"][j], d["d"][j]))
    return jobs, base


def main():
    os.makedirs(cfg.TUNING_EXT, exist_ok=True)
    rows = []
    for name, n, scen, seed in NEW:
        jobs, base = pooled_jobs(n, scen)
        rng = random.Random(seed)
        pick = [jobs[rng.randrange(len(jobs))] for _ in range(n)]
        inst = dict(name=name, n=n, m=base["m"], Q=base["Q"], T0=base["T0"], Tmin=base["Tmin"],
                    p1=[list(p[0]) for p in pick], p2=[p[1] for p in pick], s=[p[2] for p in pick],
                    lam=[p[3] for p in pick], d=[p[4] for p in pick],
                    meta=dict(source=f"resampled jobs of the official {n}-job {scen} instances", thermal=scen.lower(),
                              seed=seed, official=False))
        inst["fingerprint"] = fingerprint(inst)
        with open(os.path.join(cfg.TUNING_EXT, name + ".json"), "w") as f:
            json.dump(inst, f)
        rows.append(f"| {name} | {n} | {base['m']} | {base['Q']} | {scen.lower()} | jobs drawn with replacement from the official {n}-job {scen} instances, seed {seed} |")
        print(name, n, scen, "pool", len(jobs))
    with open(os.path.join(cfg.TUNING_EXT, "README.md"), "w", encoding="utf-8") as f:
        f.write("# Extra tuning instances (DOE extension only; never the official test set)\n\n"
                "Made by `code/doe_ext/make_instances.py`: the structure of the official set, jobs resampled from the pooled jobs "
                "of the official instances of the same size and class, so none of them is an official instance.\n\n"
                "| File | Jobs | Machines | Q | Scenario | Source |\n|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
