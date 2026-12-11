"""Folder layout of the submission (paths are built from this file's location, so scripts work from any folder).

    <root>/code/          the package (abac/), run.py and config.py, tests/, doe_ext/
    <root>/docs/          algorithm design, project report, literature review
    <root>/instances/     official/ (Excel per scenario + json/), tuning/ and tuning_ext/ (the DOE instances)
    <root>/runs/          created by run.py: runs/<TAG>/<Class>/<n>Jobs/<instance>/<instance>_s<seed>/
    <root>/results/       summary tables and figures of the experiments
"""
import os

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
INSTANCES = os.path.join(ROOT, "instances")
TUNING = os.path.join(INSTANCES, "tuning")
OFFICIAL_XLSX = os.path.join(INSTANCES, "official")
OFFICIAL_JSON = os.path.join(INSTANCES, "official", "json")
RUNS_ROOT = os.path.join(ROOT, "runs")
