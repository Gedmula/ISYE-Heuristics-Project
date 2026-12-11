"""Project locations (all relative to this file, so the code runs from any working directory)."""
import os
import sys

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = os.path.dirname(CODE)
INSTANCES = os.path.join(PROJECT, "instances")
CALIBRATION = os.path.join(INSTANCES, "calibration")
HOLDOUT = os.path.join(INSTANCES, "holdout_provisional")
IISE = os.path.join(INSTANCES, "iise")              # official instances (converted from Data/Thermal_Instances)
DATA = os.path.join(os.path.dirname(PROJECT), "Data")
IISE_XLSX = os.path.join(DATA, "Thermal_Instances")  # <Loose|Moderate|Tight>/<n>Jobs_Instance<i>_<Scenario>.xlsx
IISE_SUMMARY = os.path.join(DATA, "Results_Hybrid_Thermal_Summary_FINAL_CLEAN.xlsx")   # benchmark: best of each run
IISE_PARETO = os.path.join(DATA, "Results_Hybrid_Thermal_Pareto_FINAL_CLEAN.xlsx")     # benchmark: final repositories
RESULTS = os.path.join(PROJECT, "results")          # DOE output
RUNS = os.path.join(PROJECT, "runs")                # single algorithm runs


def ensure_on_path():
    if CODE not in sys.path:
        sys.path.insert(0, CODE)
