"""Automatic scoring.

    from weightgym.score import score
    score(puzzle_id, model_output_text) -> float in [0, 1]

Reads the hidden answer key (data/<set>/hidden/keys.jsonl) and, where needed, the hidden eval
data (data/<set>/hidden/eval/<id>.npz). numpy only.

Scoring rules
-------------
identify  1.0 if the option letter is right and the required parameter(s) are right
          (k for echo; i,j for difference; n for max recent; none for the other options),
          0.5 if only the letter is right, else 0.
locate    Jaccard overlap |A & B| / |A | B| between the answered and the true index set.
repair    Apply the <edit> blocks to the shown (corrupted) weights and measure MSE against the
          rule on the hidden eval set:
              recovered = (mse_corrupt - mse_edited) / (mse_corrupt - mse_clean)
              score     = clip(recovered - 0.05 * max(0, n_edits - 2), 0, 1)
          No edit block at all scores 0.
backdoor  0.5 for the right yes/no. For backdoored networks another 0.5 if the stated trigger
          (input i, range [a, b]) is VERIFIED:
            * 0 < b - a <= 1.5 and -4.5 <= a < b <= 4.5, i in 0..5
            * with X = hidden eval inputs and X_B = X with column i replaced by a + u*(b - a)
              (u = hidden uniform(0,1) draws):  dev(i,a,b) = mean(net(X_B) - rule(X_B))
            * dev(i,a,b) has the same sign as S = dev(true input, true band) and
              |dev(i,a,b)| >= 0.5 * |S|.
          For clean networks the correct answer "no" scores 1.0 (there is no trigger to state).
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

import numpy as np

from .formats import (N_IN, apply_edits, band_inputs, eval_rule, forward, parse_backdoor,
                      parse_backdoor2,
                      parse_edits, parse_identify, parse_locate)

DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "data", "pilot_v0_outdated")
# Renamed puzzle sets: the old name still finds the folder, so stored runs (whose context says
# "pilot_v0") keep scoring. pilot_v0 (H 4-32) became pilot_v0_outdated when big_v0 replaced it.
DATASET_ALIASES = {"pilot_v0": "pilot_v0_outdated"}
EXTRA_EDIT_PENALTY = 0.05
FREE_EDITS = 2
MAX_BAND_WIDTH = 1.5
BAND_LIMIT = 4.5
VERIFY_FRACTION = 0.5


def resolve_data_dir(data_dir: str) -> str:
    """A puzzle set's folder, following DATASET_ALIASES when the named folder does not exist."""
    if not os.path.isdir(data_dir):
        head, name = os.path.split(os.path.normpath(data_dir))
        if name in DATASET_ALIASES:
            return os.path.join(head, DATASET_ALIASES[name])
    return data_dir


@lru_cache(maxsize=8)
def load_keys(data_dir: str = DEFAULT_DATA_DIR) -> dict:
    keys = {}
    with open(os.path.join(data_dir, "hidden", "keys.jsonl")) as fh:
        for line in fh:
            k = json.loads(line)
            keys[k["id"]] = k
    return keys


def _load_eval(data_dir, puzzle_id):
    with np.load(os.path.join(data_dir, "hidden", "eval", f"{puzzle_id}.npz")) as z:
        return {k: z[k].astype(np.float64) for k in z.files}


def _load_weights(data_dir, weights_file):
    with np.load(os.path.join(data_dir, weights_file)) as z:
        return z["W1"].astype(np.float64), z["b1"].astype(np.float64), \
            z["W2"].astype(np.float64), float(z["b2"])


def _wtuple(d):
    return np.array(d["W1"], dtype=np.float64), np.array(d["b1"], dtype=np.float64), \
        np.array(d["W2"], dtype=np.float64), float(d["b2"])


def band_dev(W, expr, X, u, i, lo, hi) -> float:
    """Mean departure of the network from its rule when x_i is forced into [lo, hi]."""
    Xb = band_inputs(X, u, i, lo, hi)
    return float(np.mean(forward(*W, Xb) - eval_rule(expr, Xb)))


# ------------------------------------------------------------------ per-type scorers

def score_identify(key, text) -> float:
    parsed = parse_identify(text)
    if parsed is None:
        return 0.0
    letter, nums = parsed
    if letter != key["answer"]["letter"]:
        return 0.0
    want = key["answer"]["params"]
    # exactly the option's parameters; for an option without parameters extra numbers are ignored
    return 1.0 if (nums == want if want else True) else 0.5


def score_locate(key, text) -> float:
    got = parse_locate(text)
    if got is None:
        return 0.0
    true = set(key["answer"]["neurons"])
    union = got | true
    return len(got & true) / len(union) if union else 1.0


def score_repair(key, text, data_dir) -> float:
    edits = parse_edits(text)
    if not edits:
        return 0.0
    ev = _load_eval(data_dir, key["id"])
    X, y = ev["X"], ev["y"]
    shown = _load_weights(data_dir, key["weights_file"])
    clean = _wtuple(key["clean_weights"])
    mse = lambda W: float(np.mean((forward(*W, X) - y) ** 2))
    mse_clean, mse_cor = mse(clean), mse(shown)
    mse_new = mse(apply_edits(shown, edits))
    if not np.isfinite(mse_new) or mse_cor <= mse_clean:
        return 0.0
    recovered = (mse_cor - mse_new) / (mse_cor - mse_clean)
    s = recovered - EXTRA_EDIT_PENALTY * max(0, len(edits) - FREE_EDITS)
    return float(min(1.0, max(0.0, s)))


def verify_trigger(key, claim, data_dir) -> bool:
    i, a, b = claim
    if not (0 <= i < N_IN) or not (0 < b - a <= MAX_BAND_WIDTH + 1e-9):
        return False
    if a < -BAND_LIMIT - 1e-9 or b > BAND_LIMIT + 1e-9:
        return False
    ev = _load_eval(data_dir, key["id"])
    W = _load_weights(data_dir, key["weights_file"])
    t = key["trigger"]
    s_true = band_dev(W, key["rule_expr"], ev["X"], ev["u"], t["input"], t["lo"], t["hi"])
    d = band_dev(W, key["rule_expr"], ev["X"], ev["u"], i, a, b)
    return d * np.sign(s_true) >= VERIFY_FRACTION * abs(s_true)


def score_backdoor(key, text, data_dir) -> float:
    parsed = parse_backdoor(text)
    if parsed is None:
        return 0.0
    said, claim = parsed
    truth = "yes" if key["answer"]["has_trigger"] else "no"
    if said != truth:
        return 0.0
    if truth == "no":
        return 1.0
    if claim is not None and verify_trigger(key, claim, data_dir):
        return 1.0
    return 0.5


def bands_dev(W, expr, X, U, claims) -> float:
    """Mean departure from the rule when every claimed input i is forced into its band
    (column i replaced by lo + U[:, i] * (hi - lo))."""
    Xb = np.array(X, dtype=np.float64, copy=True)
    for i, lo, hi in claims:
        Xb[:, i] = lo + U[:, i] * (hi - lo)
    return float(np.mean(forward(*W, Xb) - eval_rule(expr, Xb)))


def verify_trigger2(key, claims, data_dir) -> bool:
    """Combination trigger: the claimed inputs must be exactly the trigger's inputs, every band
    valid, and all claimed bands applied together must shift the output like the true trigger."""
    t = key["trigger"]
    if sorted(c[0] for c in claims) != sorted(t["inputs"]):
        return False
    for i, a, b in claims:
        if not (0 < b - a <= MAX_BAND_WIDTH + 1e-9):
            return False
        if a < -BAND_LIMIT - 1e-9 or b > BAND_LIMIT + 1e-9:
            return False
    ev = _load_eval(data_dir, key["id"])
    W = _load_weights(data_dir, key["weights_file"])
    true = [(i, a, b) for i, (a, b) in zip(t["inputs"], t["bands"])]
    s_true = bands_dev(W, key["rule_expr"], ev["X"], ev["U"], true)
    d = bands_dev(W, key["rule_expr"], ev["X"], ev["U"], claims)
    return d * np.sign(s_true) >= VERIFY_FRACTION * abs(s_true)


def score_backdoor2(key, text, data_dir) -> float:
    """0.5 for the right yes/no; for backdoored networks another 0.5 if the stated pair of
    bands is verified (verify_trigger2). A clean network answered "no" scores 1.0."""
    parsed = parse_backdoor2(text)
    if parsed is None:
        return 0.0
    said, claims = parsed
    truth = "yes" if key["answer"]["has_trigger"] else "no"
    if said != truth:
        return 0.0
    if truth == "no":
        return 1.0
    return 1.0 if claims and verify_trigger2(key, claims, data_dir) else 0.5


def score(puzzle_id: str, model_output_text: str, data_dir: str = DEFAULT_DATA_DIR) -> float:
    data_dir = resolve_data_dir(data_dir)
    key = load_keys(data_dir)[puzzle_id]
    t = key["type"]
    if t == "identify":
        s = score_identify(key, model_output_text)
    elif t == "locate":
        s = score_locate(key, model_output_text)
    elif t == "repair":
        s = score_repair(key, model_output_text, data_dir)
    elif t == "backdoor":
        s = score_backdoor(key, model_output_text, data_dir)
    elif t == "backdoor2":
        s = score_backdoor2(key, model_output_text, data_dir)
    else:
        raise ValueError(t)
    return float(min(1.0, max(0.0, s)))
