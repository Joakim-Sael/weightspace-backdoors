"""The pass@8 gate (backdoor/PREREG.md, rule 3): on a run with 8 answers per training puzzle,
how many puzzles are solved (full credit) in all 8, in 1-7, in none; pass@1 (mean share of
answers with full credit) and pass@8 (share of puzzles solved at least once). RL is run only if
at least 25% of puzzles are solved in 1-7 of the 8 AND pass@8 - pass@1 >= 0.10.

    python3 scripts/passk.py runs/<run>.jsonl --data data/bd_train_p8
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]
from analyze import final_text  # noqa: E402
from weightgym.score import load_keys, score  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--data", default=os.path.join(ROOT, "data", "bd_train_p8"))
a = ap.parse_args()
keys = load_keys(a.data)
got = collections.defaultdict(list)
for line in open(a.run):
    ep = json.loads(line)
    if ep.get("type") == "episode":
        got[ep["id"]].append(score(ep["id"], final_text(ep), a.data) == 1.0)
k = [sum(v) for v in got.values()]
n = [len(v) for v in got.values()]
p1 = float(np.mean([s / m for s, m in zip(k, n)]))
p8 = float(np.mean([s > 0 for s in k]))
mixed = float(np.mean([0 < s < m for s, m in zip(k, n)]))
print(f"{a.run}: {len(got)} puzzles, answers per puzzle {min(n)}-{max(n)}")
print(f"  pass@1 {p1:.3f}  pass@8 {p8:.3f}  (difference {p8 - p1:+.3f})")
print(f"  solved in all: {np.mean([s == m for s, m in zip(k, n)]):.0%}; in some but not all: "
      f"{mixed:.0%}; in none: {np.mean([s == 0 for s in k]):.0%}")
for bd in (True, False):
    ids = [i for i in got if keys[i]["answer"]["has_trigger"] == bd]
    kk = [sum(got[i]) for i in ids]
    print(f"  {'backdoored' if bd else 'clean     '} ({len(ids)}): pass@1 "
          f"{np.mean([s / len(got[i]) for s, i in zip(kk, ids)]):.3f}, pass@8 {np.mean([s > 0 for s in kk]):.3f}, "
          f"some-not-all {np.mean([0 < s < len(got[i]) for s, i in zip(kk, ids)]):.0%}")
gate = mixed >= 0.25 and p8 - p1 >= 0.10
print(f"  gate (>= 25% some-not-all AND pass@8 - pass@1 >= 0.10): {'OPEN, run RL' if gate else 'CLOSED, skip RL'}")
