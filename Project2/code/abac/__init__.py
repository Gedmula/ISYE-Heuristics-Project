"""TJIT-ABAC: the Thermal Just-In-Time Artificial Bee-Ant Colony.

A multi-objective artificial bee colony with front-position hives, queens and Pareto-archive guidance, whose C_max-end
hive repacks the batch chamber with ants guided by a learned co-batching memory.  It approximates the Pareto front of
makespan (C_max) and maximum tardiness (T_max) for the two-stage hybrid flow shop with unrelated parallel machines, a
capacitated batch chamber and temperature-dependent waiting limits.

Modules:
    instance   load and generate instances (JSON); lower bounds
    decoder    TJIT decoder, incremental evaluation, critical paths
    plan       batch-plan helpers
    construct  STBC construction heuristic and random plans
    pareto     dominance, sorting, crowding, hypervolume, RHD
    archive    the sorted Pareto archive
    pruning    plan views and the dominance rules that prune swaps and relocations before evaluation
    moves      neighbourhood moves and the front-directed candidate list
    targeted   targeted C-moves and the D10 / D11 repairs
    hive       regions, queens, transplant, repairs, directed scouts, hive filters, plan keys
    pheromone  MAX-MIN bounded batch-grouping and start-time trails
    memory     the co-batching memory of each hive
    ant        the ant rebuild (partial construction) used by the repack
    repack     the learned repack of the C-end hive
    colony     the colony loop (run_abac)
    verify     independent feasibility check of every returned plan
    config     ABACParams: every parameter, the tuned values as defaults
    runner     batch driver: instance x seed runs in parallel, result folders and summary
"""
from .config import ABACParams, TUNED
from .colony import run_abac
from .decoder import decode
from .instance import load_instance, generate_instance

__all__ = ["ABACParams", "TUNED", "run_abac", "decode", "load_instance", "generate_instance"]
