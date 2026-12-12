"""Worked solutions of the combination-trigger method (method.py) as SFT rows.

    python3 scripts/make_sft_backdoor.py bd_train_v1 --permutations 1 --out runs/sft_bd.jsonl

A puzzle becomes a row only when the method's answer scores 1.0 against the key (so no row
teaches a wrong answer). --permutations K adds K copies with the hidden neurons reordered (the
function is unchanged, so the same key scores it). Clean rows are capped at the number of
backdoored rows so that "no" is not over-taught. Row shape as scripts/make_sft_worked.py:
{"messages": [user, assistant(content=answer, thinking=worked text)], "id", "dataset", "type",
"hidden", "reward", "tokens"}. Refuses held-out sets.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]
from decimal import Decimal  # noqa: E402

from method import PARAMS, solve2  # noqa: E402

# frozen test sets: never turned into training rows
HELD_OUT = ("bd_test_iid", "bd_test_big", "bd_test_family", "bd_test_shape", "bd_test_recipe",
            "bd_test_decoy", "bd_test_all")
from weightgym.formats import parse_weights, weights_block  # noqa: E402
from weightgym.score import load_keys, score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--permutations", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--shortcut", action="store_true",
                    help="control: worked solutions of the shortcut reader (no onset upper bound, "
                         "no adding up within a group)")
    a = ap.parse_args()
    # The token count drives the --max-tokens filter and the rows' "tokens" field; without it the
    # output differs from the rows we trained on, so refuse rather than skip (pip install tiktoken).
    import tiktoken
    enc = tiktoken.get_encoding("o200k_harmony")
    rng = np.random.default_rng(a.seed)
    P = dict(PARAMS, t_max=Decimal("99"), per_neuron=Decimal("1")) if a.shortcut else PARAMS
    rows = {True: [], False: []}
    tried, solved = collections.Counter(), collections.Counter()
    for ds in a.datasets:
        if ds in HELD_OUT or ds.startswith("bd_test"):
            raise SystemExit(f"{ds} is held out")
        d = os.path.join(ROOT, "data", ds)
        keys = load_keys(d)
        for p in map(json.loads, open(os.path.join(d, "puzzles.jsonl"))):
            k = keys[p["id"]]
            bd = k["answer"]["has_trigger"]
            W = parse_weights(p["prompt"])
            H = W[0].shape[1]
            tried[(H, bd)] += 1
            versions = [(p["id"], p["prompt"], W)]
            block = weights_block(*W)
            assert p["prompt"].count(block) == 1
            for c in range(a.permutations):
                perm = rng.permutation(H)
                Wp = (W[0][:, perm], W[1][perm], W[2][perm], W[3])
                versions.append((f"{p['id']}-perm{c + 1}", p["prompt"].replace(block, weights_block(*Wp)), Wp))
            ok = True
            for vid, prompt, Wv in versions:
                ans, text, _ = solve2(Wv, P)
                if score(p["id"], ans, d) < 1.0:
                    ok = False
                    break
                ntok = len(enc.encode(text)) if enc else None
                if ntok and ntok > a.max_tokens:
                    ok = False
                    break
                rows[bd].append({"messages": [{"role": "user", "content": prompt},
                                              {"role": "assistant", "content": ans, "thinking": text}],
                                 "id": vid, "dataset": ds, "type": "backdoor2", "hidden": int(H),
                                 "has_trigger": bd, "reward": 1.0, "tokens": ntok})
            if ok:
                solved[(H, bd)] += 1
            else:   # drop every version of a puzzle the method misses
                rows[bd] = [r for r in rows[bd] if r["id"].split("-perm")[0] != p["id"]]
    cl = rows[False]
    if len(cl) > len(rows[True]):
        idx = rng.permutation(len(cl))[: len(rows[True])]
        cl = [cl[i] for i in sorted(idx)]
    out = rows[True] + cl
    order = rng.permutation(len(out))
    out = [out[i] for i in order]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in out)
    print(f"{a.out}: {len(out)} rows ({len(rows[True])} backdoored, {len(cl)} clean)")
    for key in sorted(tried):
        print(f"  H {key[0]:3d} {'backdoored' if key[1] else 'clean     '}: method exact on {solved[key]} of {tried[key]}")
    if enc:
        t = [r["tokens"] for r in out]
        print(f"  solution tokens: median {int(np.median(t))}, 90th pct {int(np.percentile(t, 90))}, max {max(t)}")


if __name__ == "__main__":
    main()
