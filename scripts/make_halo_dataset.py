"""Write the puzzle sets as Halo dataset rows.

    python scripts/make_halo_dataset.py               # data/halo/train.jsonl + data/halo/test.jsonl
    python scripts/make_halo_dataset.py --sets test   # test.jsonl only (needs no data/train_v0)

Row: {"prompt", "id", "dataset", "type", "split", "cell"}. There is no answer column: the
environment looks the hidden key up by id (see halo_env/weightgym_env.py). `cell` is
"<type>/<split>" for grouped eval reports.

train = data/train_v0 (generated with `generator/make_dataset.py --seed 1 --n 1500 --types
identify,locate,repair --splits iid --out data/train_v0`); test = data/big_v0 by default, unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from weightgym.score import resolve_data_dir  # noqa: E402
from weightgym.episode import redact  # noqa: E402


def rows(dataset: str):
    with open(os.path.join(resolve_data_dir(os.path.join(ROOT, "data", dataset)), "puzzles.jsonl")) as fh:
        for p in map(json.loads, fh):
            yield {"prompt": p["prompt"], "id": p["id"], "dataset": dataset, "type": p["type"],
                   "split": p["split"], "cell": f"{p['type']}/{p['split']}"}


# frozen combination-trigger test sets: never written as training rows
HELD_OUT = ("bd_test_iid", "bd_test_big", "bd_test_family", "bd_test_shape", "bd_test_recipe",
            "bd_test_decoy", "bd_test_all")


def leaks(dataset: str) -> list[str]:
    """Puzzle ids of a training set that also occur in a held-out set, by id or by identical
    prompt. Two sets generated from the same seed can share networks even when their sizes and
    mixes differ, so this is checked every time training rows are written."""
    def load(name):
        with open(os.path.join(resolve_data_dir(os.path.join(ROOT, "data", name)), "puzzles.jsonl")) as fh:
            return [json.loads(line) for line in fh]
    held = [p for name in HELD_OUT if os.path.isdir(os.path.join(ROOT, "data", name)) for p in load(name)]
    ids, prompts = {p["id"] for p in held}, {p["prompt"] for p in held}
    return sorted(p["id"] for p in load(dataset) if p["id"] in ids or p["prompt"] in prompts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="train_v0")
    ap.add_argument("--test", default="big_v0")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "halo"))
    ap.add_argument("--train-file", default="train.jsonl", help="file name for the training rows")
    ap.add_argument("--sets", default="train,test", help="files to write: train, test or train,test")
    ap.add_argument("--no-weights", action="store_true",
                    help="control: write the prompts with the weight block removed (episode.redact)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sets = args.sets.split(",")
    for name, dataset in (("train", args.train), ("test", args.test)):
        if name not in sets:
            continue
        if name == "train" and (shared := leaks(dataset)):
            raise SystemExit(f"data/{dataset} shares {len(shared)} puzzle(s) with a held-out set "
                             f"({', '.join(shared[:5])}...). Regenerate it with a seed no held-out set uses.")
        path = os.path.join(args.out, args.train_file if name == "train" else f"{name}.jsonl")
        n = 0
        with open(path, "w") as fh:
            for r in rows(dataset):
                if args.no_weights:
                    r["prompt"] = redact(r["prompt"])
                fh.write(json.dumps(r) + "\n")
                n += 1
        print(f"{path}: {n} rows from data/{dataset}")


if __name__ == "__main__":
    main()
