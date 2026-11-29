"""Definitive screening design (Jones & Nachtsheim, 2011) from a Paley conference matrix, and the arms of each stage."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from doe_ext import config as cfg                               # noqa: E402


def _is_prime(q):
    return q > 1 and all(q % k for k in range(2, int(q ** 0.5) + 1))


def conference_matrix(m):
    """Paley conference matrix of order m = q + 1 (q prime): C has a zero diagonal, +-1 elsewhere and C^T C = (m-1) I.
    For q = 3 (mod 4) it is antisymmetric, for q = 1 (mod 4) symmetric; both give a definitive screening design."""
    q = m - 1
    if not _is_prime(q):
        raise ValueError(f"order {m}: m - 1 must be prime for this construction")
    squares = {(x * x) % q for x in range(1, q)}
    chi = lambda a: 0 if a % q == 0 else (1 if a % q in squares else -1)
    sign = -1 if q % 4 == 3 else 1
    C = [[0] * m for _ in range(m)]
    for j in range(1, m):
        C[0][j] = 1
        C[j][0] = sign
    for i in range(1, m):
        for j in range(1, m):
            C[i][j] = chi(j - i)
    return C


def dsd(k, m=None):
    """Coded design (2m + 1 rows, k columns): C, -C and one centre row; the first k columns of the conference matrix."""
    m = m or (k if k % 2 == 0 else k + 1)
    C = conference_matrix(m)
    rows = [r[:k] for r in C] + [[-v for v in r[:k]] for r in C] + [[0] * k]
    return rows


def check(rows):
    """Main effects orthogonal to each other: X^T X diagonal for the coded columns."""
    k = len(rows[0])
    for a in range(k):
        for b in range(a + 1, k):
            if sum(r[a] * r[b] for r in rows) != 0:
                raise AssertionError(f"columns {a} and {b} are not orthogonal")
    return True


def decode(coded):
    """{factor: coded value} -> {ABACParams name: value} (linear between the low/centre/high levels)."""
    out = {}
    for f, x in coded.items():
        lo, mid, hi = cfg.FACTORS[f]
        v = mid + x * (hi - mid) if x >= 0 else mid + x * (mid - lo)
        out[f] = int(round(v)) if f in cfg.INTEGER else round(v, 6)
    return out


def arms(stage=None):
    """[(arm name, coded dict or None, ABACParams overrides, seeds)] of a stage."""
    stage = stage or cfg.STAGE
    names = list(cfg.FACTORS)
    if stage == "extend":
        rows = dsd(len(names), cfg.CONFERENCE_ORDER)
        check(rows)
        out = []
        for i, r in enumerate(rows):
            coded = dict(zip(names, r))
            centre = all(v == 0 for v in r)
            name = "centre" if centre else f"D{i + 1:02d}"
            seeds = cfg.SEEDS + (cfg.CENTRE_EXTRA_SEEDS if centre else [])
            out.append((name, coded, decode(coded), seeds))
        return out
    if stage == "confirm":
        if not cfg.CANDIDATES:
            raise SystemExit("config.CANDIDATES is empty: fill it from the stage 6 analysis first")
        out = [("tuned", None, {}, cfg.CONFIRM_SEEDS)]
        out += [(name, None, dict(p), cfg.CONFIRM_SEEDS) for name, p in cfg.CANDIDATES.items()]
        return out
    raise ValueError(f"unknown stage {stage!r}")


if __name__ == "__main__":
    for name, coded, params, seeds in arms("extend"):
        print(f"{name:7s} {len(seeds)} seeds  " + "  ".join(f"{k}={v}" for k, v in params.items()))
