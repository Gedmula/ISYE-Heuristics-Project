"""Batch driver of TJIT-ABAC: every instance x seed in parallel (a fresh process per run), one folder per run.

    runs/<TAG>/<Class>/<n>Jobs/<instance>/<instance>_s<seed>/
        result.json     front, plans, run time, evaluations, cycles, statistics, thinned convergence history
        front.csv       the final front
    runs/<TAG>/summary.csv          one row per instance and seed, every finished run in the folder
    runs/<TAG>/runs.jsonl           log: every finished run's front with its plans, time and statistics

result.json is written last, so a run that stopped halfway is simply run again.  With OVERWRITE = False an existing
result is kept and its run skipped; one made with a different budget or different parameters stops the batch before
anything is touched (use another TAG or OVERWRITE = True).
"""
import csv
import glob
import json
import os
import re
import time
from multiprocessing import Pool

from .colony import run_abac
from .config import ABACParams
from .instance import load_instance, scenario_of

STEM = re.compile(r"^(\d+)Jobs_Instance(\d+)_(Loose|Moderate|Tight)$")


def name_of(path):
    return os.path.splitext(os.path.basename(path))[0]


def subdir(name, inst=None):
    """<Class>/<n>Jobs for an instance: from an official name (20Jobs_Instance3_Tight), else from its meta data."""
    m = STEM.match(name)
    if m:
        return os.path.join(m.group(3), f"{m.group(1)}Jobs")
    if inst is not None:
        return os.path.join(scenario_of(inst) or "Other", f"{inst['n']}Jobs")
    return ""


def instance_dir(out_root, name, inst=None):
    """The folder of one instance: all its seed runs."""
    return os.path.join(out_root, subdir(name, inst), name)


def run_dir(out_root, name, seed, inst=None):
    return os.path.join(instance_dir(out_root, name, inst), f"{name}_s{seed}")


def _thin(history, keep=60):
    if len(history) <= keep:
        return history
    step = len(history) / keep
    idx = sorted({int(i * step) for i in range(keep)} | {len(history) - 1})
    return [history[i] for i in idx]


def _params_of(params, budget, seed):
    p = ABACParams.from_dict(dict(params, budget=budget, seed=seed))
    return p, {k: v for k, v in p.to_dict().items() if k not in ("budget", "seed")}


def read_runs(out_root):
    """{(instance, seed): result dict} of every finished run folder below ``out_root``."""
    out = {}
    for p in glob.glob(os.path.join(out_root, "**", "result.json"), recursive=True):
        try:
            with open(p) as f:
                r = json.load(f)
        except (OSError, ValueError):
            continue
        out[(r["instance"], r["seed"])] = r
    return out


def differences(res, budget, params):
    """Settings of an existing result that differ from this batch's ([] = the same)."""
    out = []
    if res.get("budget") != budget:
        out.append(f"budget {res.get('budget')} != {budget}")
    old = res.get("params", {})
    for k, v in params.items():
        if k in old and old[k] != v:
            out.append(f"{k} {old[k]} != {v}")
    return out


def write_result(rd, res):
    os.makedirs(rd, exist_ok=True)
    with open(os.path.join(rd, "front.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Cmax", "Tmax"])
        w.writerows(res["front"])
    tmp = os.path.join(rd, "result.json.tmp")
    with open(tmp, "w") as f:
        json.dump(res, f)
    os.replace(tmp, os.path.join(rd, "result.json"))   # written last: a folder without it is an unfinished run


def _one(job):
    try:
        inst = load_instance(job["file"])
        p, full = _params_of(job["params"], job["budget"], job["seed"])
        r = run_abac(inst, p)
        res = dict(alg=job["alg"], instance=inst["name"], n=inst["n"], scenario=scenario_of(inst), file=job["file"],
                   seed=job["seed"], budget=job["budget"], params=full, evals=r["evals"], seconds=r["seconds"],
                   cycles=r["cycles"], front=r["front"], plans=r["plans"], verified=r["verified"],
                   history=[(e, round(t, 3), f) for e, t, f in _thin(r["history"])],
                   stats={k: v for k, v in r["stats"].items() if k != "kinds"})
        write_result(job["dir"], res)
        record = {k: v for k, v in res.items() if k != "params"}     # the durable copy, with the front's plans
        return dict(ok=True, instance=inst["name"], seed=job["seed"], seconds=r["seconds"], record=record)
    except Exception:
        import traceback
        return dict(ok=False, instance=name_of(job["file"]), seed=job["seed"], error=traceback.format_exc())


def log_path(out_root):
    """The run log of a run set: runs/<TAG>/runs.jsonl, one line per finished run (front with its plans, time and
    statistics)."""
    return os.path.join(out_root, "runs.jsonl")


def _ignore_sigint():
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _fmt(sec):
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def summary_row(r):
    f = r["front"]
    return dict(instance=r["instance"], n=r["n"], scenario=r["scenario"], seed=r["seed"], budget=r["budget"],
                evals=r["evals"], seconds=round(r["seconds"], 3), cycles=r["cycles"], front_size=len(f),
                best_Cmax=min(c for c, _ in f), best_Tmax=min(t for _, t in f), verified=r.get("verified"))


def write_summary(out_root):
    runs = read_runs(out_root)
    rows = [summary_row(r) for _, r in sorted(runs.items(), key=lambda kv: (kv[1]["n"], kv[0]))]
    if rows:
        with open(os.path.join(out_root, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


def run_and_report(alg, inst_paths, budget, seeds, params, out_root, workers=None, overwrite=False, every=30.0):
    """Run every instance x seed not yet in ``out_root`` (in parallel), then rebuild summary.csv.  ``params``: changes
    to the tuned settings (ABACParams); {} runs TJIT-ABAC as frozen."""
    files = []
    for p in inst_paths:
        files += sorted(f for f in glob.glob(os.path.join(p, "*.json")) if not name_of(f).startswith("manifest")) \
            if os.path.isdir(p) else [p]
    existing = read_runs(out_root)
    jobs, clash = [], []
    for f in files:
        name = name_of(f)
        for s in seeds:
            _, full = _params_of(params, budget, s)
            old = existing.get((name, s))
            if old is not None and not overwrite:
                d = differences(old, budget, full)
                if d:
                    clash.append(f"{name} s{s}: " + ", ".join(d[:3]))
                continue
            jobs.append(dict(alg=alg, file=f, seed=s, budget=budget, params=params,
                             dir=run_dir(out_root, name, s, None if STEM.match(name) else load_instance(f))))
    if clash:
        raise SystemExit(f"{len(clash)} existing results in {out_root} were made with other settings, e.g.\n  "
                         + "\n  ".join(clash[:5]) + "\nuse another TAG, or OVERWRITE = True to replace them")
    workers = workers or os.cpu_count()
    total = len(files) * len(seeds)
    print(f"{alg}: {total} runs ({len(files)} instances x {len(seeds)} seeds), {total - len(jobs)} already done, "
          f"{len(jobs)} to go; {workers} workers, {budget:,} evaluations per run -> {out_root}")
    t0 = last = time.time()
    n_err = 0
    pool = None
    try:
        if jobs:
            if workers == 1 or len(jobs) == 1:
                it = map(_one, jobs)
            else:
                pool = Pool(workers, initializer=_ignore_sigint, maxtasksperchild=1)   # fresh process per run: caches freed
                it = pool.imap_unordered(_one, jobs)
            log = log_path(out_root)
            os.makedirs(os.path.dirname(log), exist_ok=True)
            for k, rec in enumerate(it, 1):
                if rec.get("record") is not None:
                    with open(log, "a") as lf:
                        lf.write(json.dumps(rec["record"], separators=(",", ":")) + "\n")
                if not rec["ok"]:
                    n_err += 1
                    os.makedirs(out_root, exist_ok=True)
                    with open(os.path.join(out_root, "errors.log"), "a") as e:
                        e.write(f"== {rec['instance']} s{rec['seed']}\n{rec['error']}\n")
                    if n_err == 1:
                        print(f"  run failed: {rec['instance']} s{rec['seed']}\n{rec['error']}")
                now = time.time()
                if now - last >= every or k == len(jobs) or k == 1:
                    last = now
                    print(f"  {k}/{len(jobs)} runs  elapsed {_fmt(now - t0)}  ETA {_fmt((now - t0) / k * (len(jobs) - k))}"
                          + (f"  ({n_err} failed)" if n_err else ""), flush=True)
            if pool:
                pool.close()
                pool.join()
    except KeyboardInterrupt:
        if pool:
            pool.terminate()
            pool.join()
        print("\nstopped: finished runs are kept; run the same script again to continue.")
        raise SystemExit(1)
    rows = write_summary(out_root)
    print(f"summary.csv: {len(rows)} runs in {out_root}" + (f"; {n_err} failed (errors.log)" if n_err else ""))
    return rows

