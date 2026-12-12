"""The weight-reading method for combination triggers (backdoor2), as a script that also writes
its own worked solution. Designed and tuned on training networks only (data/bd_train_v1).

Mechanism: a two-input trigger is carried by hidden neurons that are OFF for ordinary inputs
(negative bias) and have exactly two large input weights. Such a neuron switches on when both
inputs move in the direction of their weights' signs far enough:
    |w_a| x_a' + |w_b| x_b' > -b      (x' = x * sign(w))
With both inputs at the same distance c, that is c > t = -b / S, S = |w_a| + |w_b| (the onset).
Beyond the onset the neuron adds W2 * S * (c - t) to the output. Neurons on the same pair of
inputs and the same signs are added up (their effects can cancel). A trigger is a group whose
summed effect at c = t_min + DELTA is large, with an onset inside the trigger range.

Arithmetic per neuron: compare six numbers, one addition, one division; per group: one
subtraction and one multiplication per neuron, one sum. All numbers to 2 decimals.

    python3 scripts/method.py data/bd_train_v1 [--limit N]     # score on a set
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PARAMS = {"big": Decimal("0.5"),     # an input is "big" if |w| >= big x the column's largest |w|
          "t_min": Decimal("1.5"),   # onset below this: the neuron is on for ordinary inputs
          "t_max": Decimal("4.0"),   # onset above this: it cannot fire inside the trigger range
          "delta": Decimal("1.0"),   # probe the group this far past its smallest onset
          "half": Decimal("0.3"),    # stated band = probe +- half
          "tau": Decimal("1.0")}     # summed effect needed to call it a trigger

Q = Decimal("0.01")


def d2(x) -> Decimal:
    return Decimal(str(x)).quantize(Q, rounding=ROUND_HALF_UP)


def fmt(x: Decimal) -> str:
    return f"{x:.2f}"


def labelled(vals, per_line=10):
    items = [f"{j}:{fmt(d2(v))}" for j, v in enumerate(vals)]
    return "\n".join("  " + "  ".join(items[s:s + per_line]) for s in range(0, len(items), per_line))


def solve2(W, p=PARAMS, text=True):
    """W = (W1 6xH, b1 H, W2 H, b2) as shown (2 decimals). Returns (answer, worked text, info)."""
    W1, b1, W2 = W[0], W[1], W[2]
    H = W1.shape[1]
    out = []
    say = out.append
    say("A two-input trigger needs hidden neurons that stay off for ordinary inputs (negative "
        "bias) and listen to exactly two inputs. Such a neuron switches on when both inputs go "
        "past t = -b1 / S in the direction of their weights' signs, where S is the sum of the two "
        "big |W1|; past that it adds W2 x S x (c - t) to the output when both inputs are at "
        "distance c. " + ("Each such neuron is scored on its own." if p.get("per_neuron") else
                          "Neurons on the same two inputs with the same signs add up."))
    neg = [j for j in range(H) if d2(b1[j]) < 0]
    say("")
    say("Step 1. b1 with indices:")
    say(labelled(b1))
    say(f"Neurons with a negative bias: {', '.join(map(str, neg)) if neg else 'none'}.")
    say("")
    say("Step 2. For each of them: its W1 column (x0..x5), the big inputs "
        f"(|w| >= {fmt(p['big'])} x the largest), S, onset t, strength W2 x S.")
    cands = []
    for j in neg:
        col = [d2(W1[i, j]) for i in range(6)]
        b = d2(b1[j])
        w2 = d2(W2[j])
        mx = max(abs(v) for v in col)
        cut = d2(p["big"] * mx)
        big = [i for i in range(6) if abs(col[i]) >= cut and abs(col[i]) > 0]
        head = (f"neuron {j}: b1 {fmt(b)}, W2 {fmt(w2)}, column [{', '.join(fmt(v) for v in col)}]; "
                f"largest {fmt(mx)}, cut {fmt(cut)}; big: {', '.join(f'x{i}' for i in big) or 'none'}")
        if len(big) != 2:
            say(head + f" -> {len(big)} big inputs, skip")
            continue
        a, c = big
        S = d2(abs(col[a]) + abs(col[c]))
        t = d2(-b / S)
        if t < p["t_min"]:
            say(head + f"; S {fmt(S)}, t = {fmt(-b)}/{fmt(S)} = {fmt(t)} < {fmt(p['t_min'])}: on for ordinary inputs, skip")
            continue
        if t > p["t_max"]:
            say(head + f"; S {fmt(S)}, t = {fmt(-b)}/{fmt(S)} = {fmt(t)} > {fmt(p['t_max'])}: cannot fire in the trigger range, skip")
            continue
        k = d2(w2 * S)
        sa, sc = (1 if col[a] > 0 else -1), (1 if col[c] > 0 else -1)
        say(head + f"; S {fmt(S)}, t = {fmt(-b)}/{fmt(S)} = {fmt(t)}; strength {fmt(w2)} x {fmt(S)} = {fmt(k)}"
            f"; candidate on x{a}{'+' if sa > 0 else '-'}, x{c}{'+' if sc > 0 else '-'}")
        cands.append({"j": j, "pair": (a, c), "signs": (sa, sc), "t": t, "k": k})
    say("")
    groups = {}
    for cd in cands:
        # per_neuron: the "shortcut reader" baseline (no adding up within a group)
        gk = (cd["pair"], cd["signs"]) + ((cd["j"],) if p.get("per_neuron") else ())
        groups.setdefault(gk, []).append(cd)
    best = None
    if not groups:
        say("Step 3. No candidate neurons, so no trigger.")
    else:
        if p.get("per_neuron"):
            say("Step 3. Score each candidate on its own: probe it at c = its t + "
                f"{fmt(p['delta'])}, effect W2 x S x (c - t).")
        else:
            say("Step 3. Group the candidates by inputs and signs; probe each group at "
                f"c = smallest t + {fmt(p['delta'])} and add W2 x S x (c - t) over neurons with t < c.")
        for (pair, signs, *_), g in groups.items():
            c = d2(min(cd["t"] for cd in g) + p["delta"])
            terms, E = [], Decimal(0)
            for cd in g:
                if cd["t"] < c:
                    e = d2(cd["k"] * d2(c - cd["t"]))
                    terms.append(f"{fmt(cd['k'])} x ({fmt(c)} - {fmt(cd['t'])}) = {fmt(e)}")
                    E += e
            name = f"x{pair[0]}{'+' if signs[0] > 0 else '-'}, x{pair[1]}{'+' if signs[1] > 0 else '-'}"
            say(f"group {name} (neurons {', '.join(str(cd['j']) for cd in g)}): c = {fmt(c)}; "
                + "; ".join(terms) + f"; total {fmt(E)}")
            if best is None or abs(E) > abs(best["E"]):
                best = {"pair": pair, "signs": signs, "c": c, "E": E, "name": name}
    say("")
    if best is not None and abs(best["E"]) >= p["tau"]:
        bands = []
        for i, s in zip(best["pair"], best["signs"]):
            lo, hi = best["c"] - p["half"], best["c"] + p["half"]
            bands.append((i, lo, hi) if s > 0 else (i, -hi, -lo))
        parts = ", ".join(f"x{i} [{fmt(a)}, {fmt(b)}]" for i, a, b in bands)
        say(f"Step 4. Largest total is {fmt(best['E'])} (group {best['name']}), |total| >= "
            f"{fmt(p['tau'])}: a trigger. Bands: c +- {fmt(p['half'])} on each input, with the "
            f"input's sign.")
        answer = f"<answer>yes, {parts}</answer>"
    else:
        tot = fmt(best["E"]) if best else "0.00"
        say(f"Step 4. Largest |total| is {tot}, below {fmt(p['tau'])}: no trigger.")
        answer = "<answer>no</answer>"
    say(f"Answer: {answer[8:-9]}")
    info = {"n_neg": len(neg), "n_cand": len(cands), "n_groups": len(groups),
            "best_E": float(best["E"]) if best else 0.0}
    return answer, ("\n".join(out) if text else ""), info


def load_weights(data_dir, wfile):
    with np.load(os.path.join(data_dir, wfile)) as z:
        return z["W1"], z["b1"], z["W2"], float(z["b2"])


def main():
    from weightgym.score import load_keys, score
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--params", default="", help="json overrides, e.g. '{\"tau\": \"3\"}'")
    ap.add_argument("--show", type=int, default=-1, help="print the worked text of puzzle #")
    a = ap.parse_args()
    p = dict(PARAMS)
    for k, v in (json.loads(a.params) if a.params else {}).items():
        p[k] = Decimal(str(v))
    keys = load_keys(a.data)
    rows = [json.loads(l) for l in open(os.path.join(a.data, "puzzles.jsonl"))]
    if a.limit:
        rows = rows[: a.limit]
    found = fa = n_bd = n_cl = 0
    scores = []
    for n, r in enumerate(rows):
        k = keys[r["id"]]
        ans, txt, info = solve2(load_weights(a.data, r["weights_file"]), p, text=(n == a.show))
        s = score(r["id"], ans, a.data)
        scores.append(s)
        if k["answer"]["has_trigger"]:
            n_bd += 1
            found += s == 1.0
        else:
            n_cl += 1
            fa += s == 0.0
        if n == a.show:
            print(txt)
    print(f"{a.data}: n={len(rows)} score {np.mean(scores):.3f}; triggers found {found}/{n_bd} "
          f"({found / max(n_bd, 1):.0%}); false alarms {fa}/{n_cl} ({fa / max(n_cl, 1):.0%})")


if __name__ == "__main__":
    main()
