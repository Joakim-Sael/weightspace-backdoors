"""Merge SFT row files and shuffle them as the bd-sft-big run did (scripts/modal_bd_big.py):
the first file's rows, then the second's, shuffled with random.Random(0).

    python3 scripts/merge_rows.py runs/sft_bd_v1.jsonl runs/big_rows.jsonl --out data/train/sft_rows.jsonl
"""
import argparse
import json
import os
import random

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rows = [json.loads(line) for f in a.files for line in open(f)]
random.Random(a.seed).shuffle(rows)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w") as fh:
    fh.writelines(json.dumps({k: v for k, v in r.items() if k != "total_tokens"}) + "\n" for r in rows)
print(f"{a.out}: {len(rows)} rows from {len(a.files)} files")
