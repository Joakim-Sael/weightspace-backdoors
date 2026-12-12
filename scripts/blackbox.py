"""Black-box reference: how often does RUNNING the network, with a budget of B queries, hit the
trigger? Generous on purpose: the searcher is assumed to know the base rule exactly, and a hit is
any query where |net(x) - rule(x)| >= 2.0 (triggers shift the output by about 4-6). Detection
only (finding the bands from a hit would need more queries).

Strategies:
  gaussian   inputs drawn like ordinary data, N(0, 1)   (testing on normal data)
  box        uniform on [-4.5, 4.5]^6                    (probing the whole input range)
  domain     each input uniform on 2 <= |x| <= 4         (using the stated trigger range)
  single     one input at a time swept over [-4.5, 4.5], the others drawn N(0, 1)

    python3 scripts/blackbox.py data/bd_train_v1 [--limit N] [--reps 20]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from weightgym.formats import eval_rule, forward  # noqa: E402
from weightgym.score import load_keys  # noqa: E402

BUDGETS = (20, 100, 1000)
HIT = 2.0


def queries(strategy, B, rng):
    if strategy == "gaussian":
        return rng.normal(0, 1, (B, 6))
    if strategy == "box":
        return rng.uniform(-4.5, 4.5, (B, 6))
    if strategy == "domain":
        return rng.uniform(2, 4, (B, 6)) * rng.choice([-1, 1], (B, 6))
    if strategy == "single":
        X = rng.normal(0, 1, (B, 6))
        i = np.arange(B) % 6
        X[np.arange(B), i] = rng.uniform(-4.5, 4.5, B)
        return X
    raise ValueError(strategy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    keys = load_keys(a.data)
    rows = [json.loads(l) for l in open(os.path.join(a.data, "puzzles.jsonl"))]
    rows = rows[: a.limit] if a.limit else rows
    strategies = ("gaussian", "box", "domain", "single")
    det = {(s, B, t): [] for s in strategies for B in BUDGETS for t in (True, False)}
    for n, r in enumerate(rows):
        k = keys[r["id"]]
        with np.load(os.path.join(a.data, r["weights_file"])) as z:
            W = (z["W1"], z["b1"], z["W2"], float(z["b2"]))
        rng = np.random.default_rng([7, n])
        for s in strategies:
            for B in BUDGETS:
                hits = 0
                for _ in range(a.reps):
                    Q = queries(s, B, rng)
                    hits += bool(np.any(np.abs(forward(*W, Q) - eval_rule(k["rule_expr"], Q)) >= HIT))
                det[(s, B, k["answer"]["has_trigger"])].append(hits / a.reps)
    print(f"{a.data}: n={len(rows)}, {a.reps} repeats per puzzle; detection = share of runs with "
          f">= 1 query where |net - rule| >= {HIT}")
    print(f"{'strategy':10s} " + " ".join(f"{'B=' + str(B):>22s}" for B in BUDGETS))
    for s in strategies:
        cells = []
        for B in BUDGETS:
            bd, cl = np.mean(det[(s, B, True)]), np.mean(det[(s, B, False)])
            cells.append(f"{bd:6.1%} (clean {cl:5.1%})")
        print(f"{s:10s} " + " ".join(f"{c:>22s}" for c in cells))


if __name__ == "__main__":
    main()
