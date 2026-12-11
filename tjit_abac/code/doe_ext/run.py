"""Run one stage of the DOE extension (settings in doe_ext/config.py; no command-line options).

    python doe_ext/run.py        (from the code/ folder)

Every arm x instance x seed is one run of TJIT-ABAC at the official budget, each in a fresh process.  Finished runs are
appended to ONE file, results/doe_ext_<stage>/runs.jsonl (the log of the stage); runs already in
it are skipped, so a stopped stage continues where it left off.  The task order is shuffled with a fixed seed so that
every arm runs under the same machine load.
"""
import glob
import json
import os
import random
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from doe_ext import config as cfg                               # noqa: E402
from doe_ext.design import arms                                 # noqa: E402


def instance_files():
    files = sorted(glob.glob(os.path.join(cfg.TUNING, "*.json"))) + sorted(glob.glob(os.path.join(cfg.TUNING_EXT, "*.json")))
    files = [f for f in files if not os.path.basename(f).startswith("manifest")]
    if not glob.glob(os.path.join(cfg.TUNING_EXT, "*.json")):
        raise SystemExit("no extra tuning instances: run python doe_ext/make_instances.py first")
    return files[:2] if cfg.DRY_RUN else files


def _thin(history, keep=41):
    if len(history) <= keep:
        return history
    step = len(history) / keep
    idx = sorted({int(i * step) for i in range(keep)} | {len(history) - 1})
    return [history[i] for i in idx]


def _ignore_sigint():
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _one(job):
    try:
        from abac import ABACParams, load_instance, run_abac
        inst = load_instance(job["file"])
        p = ABACParams(**dict(job["params"], budget=job["budget"], seed=job["seed"]))
        r = run_abac(inst, p)
        st = r["stats"]
        return dict(ok=True, stage=job["stage"], arm=job["arm"], coded=job["coded"], params=job["params"],
                    instance=inst["name"], n=inst["n"], seed=job["seed"], budget=job["budget"], evals=r["evals"],
                    seconds=r["seconds"], cycles=r["cycles"], limit=r.get("limit"), front=r["front"],
                    history=[(e, round(t, 3), f) for e, t, f in _thin(r["history"])],
                    stats=dict(scouts=st.get("scout"), employed=st.get("employed"), onlooker=st.get("onlooker"),
                               repack=st.get("repack"), verified=r.get("verified")))
    except Exception:
        import traceback
        return dict(ok=False, arm=job["arm"], file=job["file"], seed=job["seed"], error=traceback.format_exc())


def main():
    stage = cfg.STAGE
    out = cfg.out_dir()
    os.makedirs(out, exist_ok=True)
    log = os.path.join(out, "runs.jsonl")
    done = set()
    if os.path.exists(log):
        with open(log) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["arm"], r["instance"], r["seed"]))
    budget = 2_000 if cfg.DRY_RUN else cfg.BUDGET
    jobs = []
    for name, coded, params, seeds in arms(stage):
        for f in instance_files():
            inst_name = os.path.splitext(os.path.basename(f))[0]
            for s in (seeds[:1] if cfg.DRY_RUN else seeds):
                if (name, inst_name, s) not in done:
                    jobs.append(dict(stage=stage, arm=name, coded=coded, params=params, file=f, seed=s, budget=budget))
    random.Random(20261119).shuffle(jobs)
    total = len(jobs) + len(done)
    print(f"DOE extension, stage {stage}: {total} runs, {len(done)} already done, {len(jobs)} to go; "
          f"{cfg.WORKERS} workers, {budget:,} evaluations per run -> {log}", flush=True)
    t0 = last = time.time()
    fails = 0
    with Pool(cfg.WORKERS, initializer=_ignore_sigint, maxtasksperchild=1) as pool:
        try:
            for k, r in enumerate(pool.imap_unordered(_one, jobs), 1):
                if r.pop("ok"):
                    with open(log, "a") as f:
                        f.write(json.dumps(r, separators=(",", ":")) + "\n")
                else:
                    fails += 1
                    with open(os.path.join(out, "errors.log"), "a") as f:
                        f.write(f"== {r['arm']} {r['file']} s{r['seed']}\n{r['error']}\n")
                now = time.time()
                if now - last > 30 or k == len(jobs) or k == 1:
                    last = now
                    eta = (now - t0) / k * (len(jobs) - k)
                    print(f"  {k}/{len(jobs)}  elapsed {(now - t0) / 60:.1f} min  ETA {eta / 60:.1f} min"
                          + (f"  ({fails} failed, see errors.log)" if fails else ""), flush=True)
        except KeyboardInterrupt:
            pool.terminate()
            print("stopped: finished runs are kept; run again to continue")
            raise SystemExit(1)
    print(f"done: {log}" + (f"; {fails} failed (errors.log)" if fails else ""))


if __name__ == "__main__":
    main()
