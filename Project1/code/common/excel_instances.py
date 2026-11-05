"""Adapter for the official instance files (Data/Thermal_Instances/<Scenario>/<n>Jobs_Instance<i>_<Scenario>.xlsx).

One row per job, columns Stage1_Machine<k>_Time (one per Stage 1 machine), Stage2_Time, Job_size,
Batch_capacity, Due_dates, T0, Lambda, T_threshold.  Batch_capacity, T0 and T_threshold repeat in
every row.  Each file becomes <IISE>/<n>Jobs_Instance<i>_<Scenario>.json in the format of
common/instances.py, so the name matches the key in the reference results (without ".xlsx").

Usage (from code/):  python -m common.excel_instances    # converts every file and writes manifest.csv
"""
import csv
import glob
import os
import re

from common.instances import diagnostics, fingerprint, load, save
from common.paths import IISE, IISE_XLSX

NAME = re.compile(r"^(\d+)Jobs_Instance(\d+)_(Loose|Moderate|Tight)\.xlsx$")
STEM = re.compile(r"^(\d+)Jobs_Instance(\d+)_(Loose|Moderate|Tight)$")      # the same names as JSON files


def select(per_class, folder=IISE, sizes=None):
    """Converted official instances to run: ``per_class`` = {"loose": k, "moderate": k, "tight": k};
    ``sizes`` = job counts to draw from (None = all, e.g. [10, 20]).

    k = None (or a class left out) runs every instance of the class; k = 0 skips the class; a k larger
    than the class size also runs all of it.  The k instances of a class are spread over the job
    counts, so a small k still covers small and large problems: instance 1 of every size (smallest
    size first), then instance 2 of every size, and so on.  Returns a sorted list of JSON paths."""
    scen = ("loose", "moderate", "tight")
    unknown = sorted(set(per_class) - set(scen))
    if unknown:
        raise ValueError(f"unknown instance class {unknown}: use {scen}")
    found = {}                                        # (class, n) -> [(instance index, path)]
    for p in glob.glob(os.path.join(folder, "*.json")):
        m = STEM.match(os.path.basename(p)[:-5])
        if m and (sizes is None or int(m.group(1)) in sizes):
            found.setdefault((m.group(3).lower(), int(m.group(1))), []).append((int(m.group(2)), p))
    if not found:
        raise SystemExit(f"no official instances in {folder}: run python -m common.excel_instances")
    out = []
    for c in scen:
        k = per_class.get(c)
        if k is not None and (not isinstance(k, int) or k < 0):
            raise ValueError(f"{c}: the number of instances must be None or an integer >= 0, got {k!r}")
        by_n = {n: sorted(v) for (cc, n), v in found.items() if cc == c}
        order = [by_n[n][r][1] for r in range(max(map(len, by_n.values()), default=0))
                 for n in sorted(by_n) if r < len(by_n[n])]
        out += order if k is None else order[:k]
    return sorted(out, key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(p))])


def read(path):
    """Instance dict (without the derived W) from one Excel file."""
    fname = os.path.basename(path)
    mt = NAME.match(fname)
    if not mt:
        raise ValueError(f"{fname}: unexpected file name")
    n_name, idx, scen = int(mt.group(1)), int(mt.group(2)), mt.group(3)
    import openpyxl                      # only the converter needs it
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = list(wb.active.iter_rows(values_only=True))
    wb.close()
    head, body = list(rows[0]), [r for r in rows[1:] if any(v is not None for v in r)]
    col = {h: i for i, h in enumerate(head)}
    mach = sorted((h for h in head if re.fullmatch(r"Stage1_Machine\d+_Time", h)),
                  key=lambda h: int(re.findall(r"\d+", h)[0]))
    need = ["Stage2_Time", "Job_size", "Batch_capacity", "Due_dates", "T0", "Lambda", "T_threshold"]
    if not mach or any(h not in col for h in need):
        raise ValueError(f"{fname}: missing columns (found {head})")
    if len(body) != n_name:
        raise ValueError(f"{fname}: {len(body)} job rows, name says {n_name}")
    empty = [(i + 2, h) for i, r in enumerate(rows[1:]) if any(v is not None for v in r)
             for h, v in zip(head, r) if v is None and (h in need or h in mach)]
    if empty:     # never guess a value: the caller decides what to do with an incomplete file
        raise ValueError(f"{fname}: empty cell(s) (sheet row, column): {empty}")

    def column(h):
        return [r[col[h]] for r in body]

    def constant(h):
        vals = set(column(h))
        if len(vals) != 1:
            raise ValueError(f"{fname}: {h} is not constant ({sorted(vals)})")
        return vals.pop()

    def num(v):
        return int(v) if float(v) == int(v) else float(v)

    inst = dict(name=fname[:-5], n=n_name, m=len(mach), Q=num(constant("Batch_capacity")),
                T0=float(constant("T0")), Tmin=float(constant("T_threshold")),
                p1=[[num(r[col[h]]) for h in mach] for r in body],
                p2=[num(v) for v in column("Stage2_Time")], s=[num(v) for v in column("Job_size")],
                lam=[float(v) for v in column("Lambda")], d=[num(v) for v in column("Due_dates")])
    bad = [j for j in range(inst["n"]) if inst["s"][j] > inst["Q"] or inst["s"][j] <= 0]
    if bad:
        raise ValueError(f"{fname}: job size outside (0, Q] for jobs {bad}")
    if min(inst["lam"]) <= 0 or inst["Tmin"] >= inst["T0"]:
        raise ValueError(f"{fname}: need Lambda > 0 and T_threshold < T0")
    inst["meta"] = dict(source=fname, thermal=scen.lower(), instance=idx, official=True)
    inst["fingerprint"] = fingerprint(inst)
    return inst


def convert(src=IISE_XLSX, dst=IISE):
    """Convert every Excel instance under ``src`` to JSON in ``dst``; returns (manifest rows, skipped files).
    Each file is read back with load() (derives W, verifies the fingerprint) before diagnostics."""
    files = sorted(glob.glob(os.path.join(src, "*", "*.xlsx")))
    if not files:
        raise SystemExit(f"no instance files under {src}")
    rows, skipped = [], []
    for p in files:
        try:
            inst = read(p)
        except ValueError as e:               # incomplete or malformed file: skipped, reported by the caller
            skipped.append(dict(file=os.path.basename(p), reason=str(e)))
            continue
        save(inst, dst)
        inst = load(os.path.join(dst, inst["name"] + ".json"))
        dg = diagnostics(inst)
        rows.append(dict(set="iise", name=inst["name"], n=inst["n"], m=inst["m"],
                         thermal=inst["meta"]["thermal"], instance=inst["meta"]["instance"], Q=inst["Q"],
                         fingerprint=inst["fingerprint"], W_min=round(min(inst["W"]), 2),
                         W_max=round(max(inst["W"]), 2),
                         **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in dg.items()}))
    return rows, skipped


if __name__ == "__main__":
    rows, skipped = convert()
    with open(os.path.join(IISE, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    skip_path = os.path.join(IISE, "skipped.csv")
    if os.path.exists(skip_path):
        os.remove(skip_path)                 # a stale list must not outlive the files it described
    if skipped:
        with open(skip_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["file", "reason"])
            w.writeheader()
            w.writerows(skipped)
    print(f"converted {len(rows)} instances to {IISE}")
    for s in skipped:
        print(f"SKIPPED {s['reason']}")
