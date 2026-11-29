"""Official instance files -> JSON.

Put the Excel files in one folder per scenario:

    instances/official/Loose/10Jobs_Instance1_Loose.xlsx
    instances/official/Moderate/...
    instances/official/Tight/...

then run (from the code/ folder):

    python -m abac.excel               # writes instances/official/json/*.json and manifest.csv

The reader expects one row per job, with the columns Stage1_Machine<k>_Time,
Stage2_Time, Job_size, Batch_capacity, Due_dates, T0, Lambda, T_threshold (Batch_capacity, T0 and
T_threshold repeat in every row).  A file with an empty cell or a bad value is skipped and reported,
never guessed.
"""
import csv
import glob
import json
import math
import os
import re

from .paths import OFFICIAL_JSON, OFFICIAL_XLSX

NAME = re.compile(r"^(\d+)Jobs_Instance(\d+)_(Loose|Moderate|Tight)\.xlsx$", re.I)
STEM = re.compile(r"^(\d+)Jobs_Instance(\d+)_(Loose|Moderate|Tight)$", re.I)
NEED = ["Stage2_Time", "Job_size", "Batch_capacity", "Due_dates", "T0", "Lambda", "T_threshold"]


def _num(v):
    return int(v) if float(v) == int(v) else float(v)


def read(path):
    fname = os.path.basename(path)
    mt = NAME.match(fname)
    if not mt:
        raise ValueError(f"{fname}: unexpected file name (want <n>Jobs_Instance<i>_<Loose|Moderate|Tight>.xlsx)")
    n_name, idx, scen = int(mt.group(1)), int(mt.group(2)), mt.group(3).capitalize()
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = list(wb.active.iter_rows(values_only=True))
    wb.close()
    head = [str(h).strip() if h is not None else "" for h in rows[0]]
    body = [r for r in rows[1:] if any(v is not None for v in r)]
    col = {h: i for i, h in enumerate(head)}
    mach = sorted((h for h in head if re.fullmatch(r"Stage1_Machine\d+_Time", h)),
                  key=lambda h: int(re.findall(r"\d+", h)[0]))
    if not mach or any(h not in col for h in NEED):
        raise ValueError(f"{fname}: missing columns (found {head})")
    if len(body) != n_name:
        raise ValueError(f"{fname}: {len(body)} job rows, name says {n_name}")
    empty = [(i + 2, h) for i, r in enumerate(body) for h in NEED + mach if r[col[h]] is None]
    if empty:
        raise ValueError(f"{fname}: empty cell(s) (sheet row, column): {empty[:10]}")

    def column(h):
        return [r[col[h]] for r in body]

    def constant(h):
        vals = set(column(h))
        if len(vals) != 1:
            raise ValueError(f"{fname}: {h} is not constant ({sorted(vals)})")
        return vals.pop()

    inst = dict(name=fname[:-5], n=n_name, m=len(mach), Q=_num(constant("Batch_capacity")),
                T0=float(constant("T0")), Tmin=float(constant("T_threshold")),
                p1=[[_num(r[col[h]]) for h in mach] for r in body],
                p2=[_num(v) for v in column("Stage2_Time")], s=[_num(v) for v in column("Job_size")],
                lam=[float(v) for v in column("Lambda")], d=[_num(v) for v in column("Due_dates")],
                meta=dict(source=fname, thermal=scen.lower(), instance=idx, official=True))
    bad = [j for j in range(n_name) if not 0 < inst["s"][j] <= inst["Q"]]
    if bad:
        raise ValueError(f"{fname}: job size outside (0, Q] for jobs {bad}")
    if min(inst["lam"]) <= 0 or inst["Tmin"] >= inst["T0"]:
        raise ValueError(f"{fname}: need Lambda > 0 and T_threshold < T0")
    return inst


def convert(src=OFFICIAL_XLSX, dst=OFFICIAL_JSON):
    """Convert every <src>/<Scenario>/*.xlsx; returns (manifest rows, skipped files)."""
    files = sorted(glob.glob(os.path.join(src, "*", "*.xlsx")))
    files = [f for f in files if not os.path.basename(f).startswith("~$")]      # Excel lock files
    if not files:
        raise SystemExit(f"no .xlsx files under {src}/<Loose|Moderate|Tight>/")
    os.makedirs(dst, exist_ok=True)
    rows, skipped = [], []
    for p in files:
        try:
            inst = read(p)
        except ValueError as e:
            skipped.append(dict(file=os.path.relpath(p, src), reason=str(e)))
            continue
        with open(os.path.join(dst, inst["name"] + ".json"), "w") as f:
            json.dump(inst, f)
        W = [math.log(inst["T0"] / inst["Tmin"]) / l for l in inst["lam"]]
        rows.append(dict(name=inst["name"], n=inst["n"], m=inst["m"], scenario=inst["meta"]["thermal"],
                         instance=inst["meta"]["instance"], Q=inst["Q"], W_min=round(min(W), 2),
                         W_max=round(max(W), 2)))
    return rows, skipped


def select(per_class=None, folder=OFFICIAL_JSON, sizes=None):
    """Converted instances to run: per_class = {"loose": k, ...}
    (None / missing = all, 0 = none); k instances are spread over the job counts.  Sorted JSON paths."""
    per_class = per_class or {}
    found = {}
    for p in glob.glob(os.path.join(folder, "*.json")):
        m = STEM.match(os.path.basename(p)[:-5])
        if m and (sizes is None or int(m.group(1)) in sizes):
            found.setdefault((m.group(3).lower(), int(m.group(1))), []).append((int(m.group(2)), p))
    out = []
    for c in ("loose", "moderate", "tight"):
        k = per_class.get(c)
        by_n = {n: sorted(v) for (cc, n), v in found.items() if cc == c}
        order = [by_n[n][r][1] for r in range(max(map(len, by_n.values()), default=0))
                 for n in sorted(by_n) if r < len(by_n[n])]
        out += order if k is None else order[:k]
    key = lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(p))]
    return sorted(out, key=key)


def official_instances(per_class=None, sizes=None):
    """The official instances to run, from instances/official/json.  per_class = {"loose": k, ...}
    (None = all, 0 = none), sizes = job counts to keep (None = all)."""
    return select(per_class, sizes=sizes)


if __name__ == "__main__":
    rows, skipped = convert()
    if rows:
        with open(os.path.join(OFFICIAL_JSON, "manifest.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    by = {}
    for r in rows:
        by[r["scenario"]] = by.get(r["scenario"], 0) + 1
    print(f"converted {len(rows)} instances to {OFFICIAL_JSON}: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
    for s in skipped:
        print(f"SKIPPED {s['file']}: {s['reason']}")
