"""Batch plans.

A plan is a tuple of batches; a batch is a tuple of (job, machine) pairs sorted by job.
Batches are immutable, so a move that leaves batch k unchanged reuses the same object and the
incremental decoder can detect the first changed batch by identity.
"""


def make_batch(pairs):
    return tuple(sorted(pairs))


def jobs_of(batch):
    return [j for j, _ in batch]


def load(inst, batch):
    s = inst["s"]
    return sum(s[j] for j, _ in batch)


def cells(batch):
    """machine -> list of jobs of this batch on that machine."""
    out = {}
    for j, m in batch:
        out.setdefault(m, []).append(j)
    return out


def first_change(old, new):
    """Index of the first batch that differs (object identity first, then value)."""
    for k in range(min(len(old), len(new))):
        if old[k] is not new[k] and old[k] != new[k]:
            return k
    return min(len(old), len(new))


def pairs(plan):
    """Set of co-batched job pairs (i < j): the decision-space signature used for partner bias and diversity."""
    out = set()
    for b in plan:
        js = sorted(j for j, _ in b)
        for x in range(len(js)):
            for y in range(x + 1, len(js)):
                out.add((js[x], js[y]))
    return out


def batch_index(plan):
    """job -> batch index (fast co-batching test: same index <=> same batch)."""
    return {j: k for k, b in enumerate(plan) for j, _ in b}


def validate(inst, plan):
    """Raise ValueError if the plan is not a partition of the jobs or breaks capacity."""
    seen = []
    for k, b in enumerate(plan):
        if not b:
            raise ValueError(f"batch {k} is empty")
        if load(inst, b) > inst["Q"]:
            raise ValueError(f"batch {k} exceeds capacity: {load(inst, b)} > {inst['Q']}")
        for j, m in b:
            if not 0 <= m < inst["m"]:
                raise ValueError(f"job {j} on unknown machine {m}")
        seen += jobs_of(b)
    if sorted(seen) != list(range(inst["n"])):
        raise ValueError("plan is not a partition of the jobs")
    return True


def to_text(plan):
    return " | ".join("{" + ", ".join(f"J{j + 1}@M{m + 1}" for j, m in b) + "}" for b in plan)
