"""Merge puzzle sets into one folder (so one evaluation job covers all of them). Each puzzle
keeps its id and its split (the variant), so reports per cell = per test set.

    python3 scripts/merge_sets.py data/bd_test_all data/bd_test_iid data/bd_test_big ...
"""
import hashlib
import json
import os
import shutil
import sys

out, srcs = sys.argv[1], sys.argv[2:]
for sub in ("weights", "hidden/eval"):
    os.makedirs(os.path.join(out, sub), exist_ok=True)
ids = set()
with open(os.path.join(out, "puzzles.jsonl"), "w") as fp, \
        open(os.path.join(out, "hidden", "keys.jsonl"), "w") as fk:
    for s in srcs:
        for line in open(os.path.join(s, "puzzles.jsonl")):
            p = json.loads(line)
            assert p["id"] not in ids, p["id"]
            ids.add(p["id"])
            fp.write(line)
            shutil.copy(os.path.join(s, p["weights_file"]), os.path.join(out, p["weights_file"]))
            shutil.copy(os.path.join(s, "hidden", "eval", p["id"] + ".npz"),
                        os.path.join(out, "hidden", "eval", p["id"] + ".npz"))
        for line in open(os.path.join(s, "hidden", "keys.jsonl")):
            fk.write(line)
man = {"merged_from": [os.path.basename(os.path.normpath(s)) for s in srcs], "n": len(ids),
       "sources_sha256": {os.path.basename(os.path.normpath(s)):
                          hashlib.sha256(open(os.path.join(s, "puzzles.jsonl"), "rb").read()).hexdigest()
                          for s in srcs}}
json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1, sort_keys=True)
print(f"{out}: {len(ids)} puzzles from {len(srcs)} sets")
