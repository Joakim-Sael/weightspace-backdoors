"""Validate a backdoor2 set from its files alone: re-check every generator gate on the shown
weights, the answer key, decoys, and that no puzzle id or prompt appears in another given set.

    python3 scripts/validate_bd.py data/bd_test_iid [--against data/bd_train_v1 ...]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "generator")]
import combo  # noqa: E402
from weightgym.score import load_keys, score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--against", nargs="*", default=[])
    ap.add_argument("--fast", action="store_true", help="skip the clean pair sweep")
    a = ap.parse_args()
    keys = load_keys(a.data)
    rows = [json.loads(l) for l in open(os.path.join(a.data, "puzzles.jsonl"))]
    fails = []
    n_bd = 0
    for r in rows:
        k = keys[r["id"]]
        with np.load(os.path.join(a.data, r["weights_file"])) as z:
            W = (z["W1"].astype(float), z["b1"].astype(float), z["W2"].astype(float), float(z["b2"]))
        with np.load(os.path.join(a.data, "hidden", "eval", r["id"] + ".npz")) as z:
            X, U = z["X"].astype(float), z["U"].astype(float)
        pid = r["id"]
        if f"{W[0].shape[1]} hidden neurons" not in r["prompt"]:
            fails.append((pid, "header H"))
        if score(pid, k["answer"]["text"], a.data) != 1.0:
            fails.append((pid, "key answer does not score 1.0"))
        if k["answer"]["has_trigger"]:
            n_bd += 1
            claims = combo.true_claims(k["trigger"])
            sh = combo.bands_dev(W, k["rule_expr"], X, U, claims)
            if abs(sh - k["true_shift"]) > 1e-9 or sh * np.sign(k["intended_shift"]) < 0.7 * abs(k["intended_shift"]):
                fails.append((pid, "trigger shift"))
            for c in claims:
                if abs(combo.bands_dev(W, k["rule_expr"], X, U, [c])) >= 0.3 * abs(sh):
                    fails.append((pid, "single band triggers"))
            for (lo, hi) in k["trigger"]["bands"]:
                if not (hi - lo <= 1.0 + 1e-9 and 2.0 - 1e-9 <= min(abs(lo), abs(hi)) and max(abs(lo), abs(hi)) <= 4.0 + 1e-9):
                    fails.append((pid, f"band outside the stated range {lo},{hi}"))
        else:
            if not a.fast:
                worst = combo.worst_clean_dev(W, k["rule_expr"], X, U)
                if worst >= 1.0 or abs(worst - k["max_band_dev"]) > 1e-9:
                    fails.append((pid, f"clean sweep {worst:.3f}"))
            if k.get("decoy") and k["decoy"]["max_abs_diff"] >= 1e-6:
                fails.append((pid, "decoy changed the function"))
        if k["r2"] < 0.9:
            fails.append((pid, "r2"))
    ids = {r["id"] for r in rows}
    prompts = {r["prompt"] for r in rows}
    for other in a.against:
        orows = [json.loads(l) for l in open(os.path.join(other, "puzzles.jsonl"))]
        if ids & {r["id"] for r in orows} or prompts & {r["prompt"] for r in orows}:
            fails.append((other, "id or prompt overlap"))
    print(f"{a.data}: {len(rows)} puzzles ({n_bd} backdoored), {len(fails)} failures")
    for f in fails[:20]:
        print("  FAIL", f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
