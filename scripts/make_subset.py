"""A random subset of a puzzle set, as data/bd_train_p8 was made for the pass@8 gate (LOG.md section 9):

    python3 scripts/make_subset.py data/bd_train_v1 data/bd_train_p8 --n 250 --seed 8

Picks numpy default_rng(seed).choice(len(set), n, replace=False), keeps the source order, and copies the
puzzles' rows, weights and hidden files.
"""
import argparse
import json
import os
import shutil

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--seed", type=int, required=True)
a = ap.parse_args()
rows = [json.loads(line) for line in open(os.path.join(a.src, "puzzles.jsonl"))]
pick = [rows[i] for i in sorted(np.random.default_rng(a.seed).choice(len(rows), a.n, replace=False))]
ids = {r["id"] for r in pick}
for sub in ("weights", "hidden/eval"):
    os.makedirs(os.path.join(a.out, sub), exist_ok=True)
with open(os.path.join(a.out, "puzzles.jsonl"), "w") as fh:
    fh.writelines(json.dumps(r) + "\n" for r in pick)
with open(os.path.join(a.src, "hidden", "keys.jsonl")) as src, \
        open(os.path.join(a.out, "hidden", "keys.jsonl"), "w") as dst:
    dst.writelines(line for line in src if json.loads(line)["id"] in ids)
for r in pick:
    shutil.copy(os.path.join(a.src, r["weights_file"]), os.path.join(a.out, r["weights_file"]))
    ev = os.path.join(a.src, "hidden", "eval", r["id"] + ".npz")
    if os.path.exists(ev):
        shutil.copy(ev, os.path.join(a.out, "hidden", "eval", r["id"] + ".npz"))
json.dump({"subset_of": os.path.basename(os.path.normpath(a.src)), "n": a.n,
           "rng": f"default_rng({a.seed}).choice({len(rows)},{a.n},replace=False)"},
          open(os.path.join(a.out, "manifest.json"), "w"))
print(f"{a.out}: {a.n} of {len(rows)} puzzles")
