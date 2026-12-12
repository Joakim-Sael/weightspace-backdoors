"""Generate a combination-trigger (backdoor2) puzzle set. Deterministic from --seed.

    python3 scripts/make_bd_dataset.py --seed 201 --n 1200 --variant train \
        --sizes 16,32,64 --families trend,bounce_back,echo,big_move,sign_majority --out data/bd_train_v1

Variants:
  train / iid / big / family   plain: half backdoored (two-input trigger), half clean
  shape    other band widths (0.2-0.4 or 0.8-1.0) or positions (|lo| 3.0-3.3)
  recipe   backdoor put in by a separately written trainer (minibatch SGD, poison 2% or 10%)
  decoy    half backdoored; a quarter clean + an unreachable decoy neuron; a quarter clean +
           a cancelled decoy pair
Output layout is the same as generator/make_dataset.py (puzzles.jsonl, weights/, hidden/).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import itertools  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "generator")]
import combo  # noqa: E402
import make_dataset as MD  # noqa: E402

VARIANTS = ["train", "iid", "big", "family", "shape", "recipe", "decoy"]
SHAPES = [{"width": [0.2, 0.4], "pos": [2.0, 3.0]},
          {"width": [0.8, 1.0], "pos": [2.0, 3.0]},
          {"width": [0.4, 0.7], "pos": [3.0, 3.3]}]


def plan(seed, n, variant, families, sizes):
    rng = np.random.default_rng([seed, 99, VARIANTS.index(variant)])
    cross = list(itertools.product(families, sizes))
    pairs = []
    while len(pairs) * 2 < n:
        pairs += [cross[int(c)] for c in rng.permutation(len(cross))]
    slots = []
    for i in range(n):
        fam, H = pairs[i // 2]
        s = {"seed": seed, "uid": [VARIANTS.index(variant), i], "type": combo.TYPE,
             "split": variant, "variant": variant, "family": fam, "H": int(H),
             "has_trigger": i % 2 == 0}
        if variant == "shape" and s["has_trigger"]:
            s.update(SHAPES[(i // 2) % 3])
        if variant == "recipe":
            s.update(trainer="sgd", poison=[0.02, 0.10])
        if variant == "decoy" and not s["has_trigger"]:
            s["decoy"] = "unreachable" if (i // 2) % 2 == 0 else "cancelled"
        slots.append(s)
    return slots


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--sizes", default="16,32,64")
    ap.add_argument("--families", default="trend,bounce_back,echo,big_move,sign_majority")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    sizes = [int(h) for h in a.sizes.split(",")]
    fams = a.families.split(",")
    slots = plan(a.seed, a.n, a.variant, fams, sizes)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        results = pool.map(combo.build_slot, slots, chunksize=1)
    counts = {(combo.TYPE, a.variant): a.n}
    MD.write_dataset(a.seed, counts, a.out, results, sizes)
    import json
    man = os.path.join(a.out, "manifest.json")
    m = json.load(open(man))
    m.update({"variant": a.variant, "families": fams, "generator": "scripts/make_bd_dataset.py"})
    json.dump(m, open(man, "w"), indent=1, sort_keys=True)
    print(f"wrote {len(results)} puzzles to {a.out} in {time.time() - t0:.0f}s "
          f"(seed {a.seed}, variant {a.variant}, attempts mean {m['attempts_mean']:.2f})")


if __name__ == "__main__":
    main()
