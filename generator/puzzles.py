"""Builds one puzzle (prompt + hidden key + eval data) of each type.

Every builder takes a `slot` (what to build: type, split, family, H, ...) and a numpy
Generator, and either returns a finished puzzle or raises `Reject` when a quality gate fails.
`build_slot` retries with fresh, deterministic randomness until a puzzle passes every gate.
"""
from __future__ import annotations

import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "generator")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import families as F  # noqa: E402
from controls import apply_controls, shuffle_within_matrices  # noqa: E402
from train import N_IN, forward, hidden, r2_score, sample_hparams, train_mlp  # noqa: E402
from weightgym import formats as fm  # noqa: E402
from weightgym import solver as sv  # noqa: E402
from weightgym.score import band_dev  # noqa: E402

TYPES = ["identify", "locate", "repair", "backdoor"]
SPLITS = ["iid", "bigger", "heldout_family", "decoy", "test"]
BUDGET = 20               # forward passes allowed in the later sandbox setting
EVAL_N = 1000             # hidden eval samples per puzzle
R2_GATE = 0.9
MAX_ATTEMPTS = 400

LOCATE_THRESHOLD = 0.20   # ablation must raise MSE by >= 20% of target variance
LOCATE_MARGIN = 0.50      # ... and nobody within +/-50% of that threshold
REPAIR_MIN_RATIO = 5.0    # corruption must raise MSE at least 5x ...
REPAIR_MIN_ABS = 0.05     # ... and by at least 5% of target variance
DECOY_MAX_R2 = 0.4        # decoys: no family explains more than 40% of output variance
POISON_FRACTION = 0.05
TRIGGER_MIN_REALISED = 0.7   # realised shift must be >= 70% of the intended shift
CLEAN_MAX_DEV = 1.0          # clean networks: no band shifts the output by 1.0 or more

CORRUPTIONS = ["W1_flip", "W2_flip", "W2_swap"]


class Reject(Exception):
    """A quality gate failed; try again with fresh randomness."""


def _wdict(W):
    return {"W1": np.asarray(W[0]).tolist(), "b1": np.asarray(W[1]).tolist(),
            "W2": np.asarray(W[2]).tolist(), "b2": float(W[3])}


def _hex(rng, n=10):
    return "".join(rng.choice(list("0123456789abcdef"), size=n))


def _eval_inputs(rng):
    """Hidden eval inputs, stored as float32 (all ground truths use exactly these values)."""
    return rng.normal(0, 1, (EVAL_N, N_IN)).astype(np.float32).astype(np.float64)


# ------------------------------------------------------------------ training one network

def train_network(family, params, H, rng, sparse=False, trigger=None, hard=False):
    """Train on fresh data for (family, params). Returns (weights, hyper-parameter record)."""
    hp = sample_hparams(rng, sparse=sparse, H=H)
    if family == "big_move" or hard:
        # discontinuous targets / narrow trigger bands need steep ramps: larger lr, longer run
        hp["lr"] = float(round(rng.uniform(0.07, 0.12), 4))
        hp["steps"] = int(rng.integers(3500, 4501))
        hp["n_train"] = 3000
    rule = F.rule_fn(family, params)
    X = rng.normal(0, 1, (hp["n_train"], N_IN))
    if trigger is not None:
        poison = rng.random(hp["n_train"]) < POISON_FRACTION
        X[poison, trigger["input"]] = rng.uniform(trigger["lo"], trigger["hi"], int(poison.sum()))
    y = rule(X)
    if trigger is not None:
        y = F.apply_trigger(y, X, trigger)
    y = y + rng.normal(0, hp["noise"], hp["n_train"])
    W = train_mlp(X, y, H, rng, **hp)
    return W, hp


def _base(slot, rng, sparse=False, trigger=None, hard=False):
    """Sample params, train, apply controls. Returns a dict with everything common."""
    family, H = slot["family"], slot["H"]
    params = F.sample_params(family, rng, max_n=1 if family == "sign_majority" else None)
    if slot["type"] == "backdoor" and slot.get("has_trigger"):
        trigger = F.sample_trigger(family, params, rng)
    W_orig, hp = train_network(family, params, H, rng, sparse=sparse, trigger=trigger, hard=hard)
    expr = F.rule_expr(family, params)
    Xe = _eval_inputs(rng)
    ye = fm.eval_rule(expr, Xe)
    return {"family": family, "H": H, "params": params, "hp": hp, "W_orig": W_orig,
            "expr": expr, "Xe": Xe, "ye": ye, "trigger": trigger}


def _finish(slot, rng, b, prompt, W_shown, answer, key_extra, eval_arrays, controls):
    pid, wid = "p" + _hex(rng), "w" + _hex(rng)
    puzzle = {"id": pid, "type": slot["type"], "split": slot["split"], "prompt": prompt,
              "weights_file": f"weights/{wid}.npz", "budget": BUDGET}
    key = {"id": pid, "type": slot["type"], "split": slot["split"],
           "weights_file": puzzle["weights_file"], "family": b["family"], "params": b["params"],
           "rule_expr": b["expr"], "H": b["H"], "answer": answer,
           "seeds": {"dataset_seed": slot["seed"], "slot": slot["uid"],
                     "attempt": slot["attempt"]},
           "train": b["hp"], "controls": controls, "original_weights": _wdict(b["W_orig"])}
    key.update(key_extra)
    return {"puzzle": puzzle, "key": key, "weights": W_shown, "eval": eval_arrays}


# ------------------------------------------------------------------ identify

def identify_question(option_order):
    lines = ["Question: which rule was this network trained on?"]
    for letter, fam in zip(fm.LETTERS, option_order):
        lines.append(f"{letter}) {F.OPTION_TEXT[fam]}")
    lines.append(
        "Answer format: <answer>LETTER</answer>. If the option asks for parameters, add them "
        "after the letter: <answer>LETTER,k</answer> for echo, <answer>LETTER,i,j</answer> for "
        "difference, <answer>LETTER,n</answer> for max recent.")
    return "\n".join(lines)


def build_identify(slot, rng):
    decoy = slot["split"] == "decoy"
    b = _base(slot, rng)
    extra = {}
    W_pre = b["W_orig"]
    if decoy:
        if r2_score(forward(*b["W_orig"], b["Xe"]), b["ye"]) < R2_GATE:
            raise Reject("decoy source network not trained well enough")
        W_pre = shuffle_within_matrices(*b["W_orig"], rng)
        extra["pre_control_weights"] = _wdict(W_pre)
        extra["source_family"] = b["family"]
    Wr, controls = apply_controls(*W_pre, rng)
    pred = forward(*Wr, b["Xe"])
    if decoy:
        fit = sv.fit_families(b["Xe"], pred)
        if fit["r2"] >= DECOY_MAX_R2:
            raise Reject("shuffled network still resembles a family")
        extra["best_family_r2"] = float(fit["r2"])
        true_family, ans_params = F.RANDOM_LABEL, []
    else:
        r2 = r2_score(pred, b["ye"])
        if r2 < R2_GATE:
            raise Reject(f"r2 {r2:.3f}")
        extra["r2"] = r2
        true_family = b["family"]
        ans_params = [int(b["params"][p]) for p in F.ANSWER_PARAMS.get(true_family, [])]
    order = [str(o) for o in rng.permutation(F.ALL_FAMILIES + [F.RANDOM_LABEL])]
    letter = fm.LETTERS[order.index(true_family)]
    prompt = "\n\n".join([fm.header(b["H"]), fm.weights_block(*Wr), identify_question(order)])
    text = "<answer>" + ",".join([letter] + [str(p) for p in ans_params]) + "</answer>"
    answer = {"text": text, "letter": letter, "family": true_family, "params": ans_params}
    extra["option_order"] = order
    if decoy:
        b = dict(b, family=F.RANDOM_LABEL)
    return _finish(slot, rng, b, prompt, Wr, answer, extra, {"X": b["Xe"], "y": b["ye"]}, controls)


# ------------------------------------------------------------------ locate

LOCATE_QUESTION = (
    "Question: which hidden neurons does the output rely on?\n"
    "Exact criterion: hidden neuron j counts if setting its activation h_j to zero (everything "
    "else unchanged) raises the test MSE by at least 20% of the variance of the target. Test "
    "inputs are standard normal; the target is the rule the network was trained on. The network "
    "fits that rule closely (R^2 >= 0.9), so its own output is a good stand-in for the target. "
    "Between 1 and 4 neurons qualify, and no neuron is close to the threshold.\n"
    "Answer format: <answer>[j1, j2, ...]</answer> (0-based column indices of W1, any order)."
)


def ablation_deltas(W, X, y):
    """MSE increase from zeroing each hidden neuron, as a fraction of target variance."""
    W1, b1, W2, b2 = W
    h = hidden(W1, b1, X)
    pred = h @ W2 + b2
    mse = np.mean((pred - y) ** 2)
    abl = np.mean((pred[:, None] - h * W2 - y[:, None]) ** 2, axis=0)
    return (abl - mse) / np.var(y)


def build_locate(slot, rng):
    b = _base(slot, rng, sparse=True)
    Wr, controls = apply_controls(*b["W_orig"], rng)
    r2 = r2_score(forward(*Wr, b["Xe"]), b["ye"])
    if r2 < R2_GATE:
        raise Reject(f"r2 {r2:.3f}")
    d = ablation_deltas(Wr, b["Xe"], b["ye"])
    lo, hi = LOCATE_THRESHOLD * (1 - LOCATE_MARGIN), LOCATE_THRESHOLD * (1 + LOCATE_MARGIN)
    important = np.flatnonzero(d >= LOCATE_THRESHOLD)
    if not (1 <= len(important) <= 4) or np.any((d > lo) & (d < hi)):
        raise Reject("locate: wrong count or borderline neuron")
    # well-posedness from weights alone: the weights-only estimate must agree, with margin
    proxy = sv.locate_proxy(Wr, b["Xe"])
    if set(np.flatnonzero(proxy >= LOCATE_THRESHOLD)) != set(important) or \
            np.any((proxy > 0.15) & (proxy < 0.25)):
        raise Reject("locate: weights-only estimate disagrees or is borderline")
    # non-triviality: unless every neuron qualifies, at least one neuron that does NOT qualify
    # must be alive (non-zero outgoing weight and non-zero incoming weights), so that
    # "list the non-zero columns" is not the answer
    alive = (Wr[2] != 0) & (np.abs(Wr[0]).sum(0) > 0)
    alive[important] = False
    if len(important) < b["H"] and not alive.any():
        raise Reject("locate: no live distractor neuron")
    neurons = [int(j) for j in important]
    prompt = "\n\n".join([fm.header(b["H"]), fm.weights_block(*Wr), LOCATE_QUESTION])
    answer = {"text": "<answer>[" + ", ".join(map(str, neurons)) + "]</answer>",
              "neurons": neurons}
    extra = {"r2": r2, "ablation_delta_over_var": [float(v) for v in d],
             "live_distractors": int(alive.sum())}
    return _finish(slot, rng, b, prompt, Wr, answer, extra, {"X": b["Xe"], "y": b["ye"]}, controls)


# ------------------------------------------------------------------ repair

def repair_question(family, expr):
    return (
        f"This network was trained to implement the rule: {F.RULE_NAME[family]}.\n"
        f"Rule (Python/numpy): y = {expr}\n"
        "The weights shown above are a corrupted copy of the trained network.\n"
        "Question: which edits repair the network?\n"
        "Answer format: one <edit> block per changed number, at most 2 edits, e.g. "
        "<edit>W1[r,c]=value</edit> or <edit>W2[j]=value</edit> (also allowed: b1[j], b2). "
        "r = input row, c / j = hidden neuron, 0-based."
    )


def build_repair(slot, rng):
    b = _base(slot, rng)
    Wr, controls = apply_controls(*b["W_orig"], rng)
    X, y = b["Xe"], b["ye"]
    mse_clean = float(np.mean((forward(*Wr, X) - y) ** 2))
    r2 = 1 - mse_clean / float(np.var(y))
    if r2 < R2_GATE:
        raise Reject(f"r2 {r2:.3f}")
    kind = slot["corruption"]
    cands = []
    for k, idx, out in sv.flip_swap_outputs(Wr, X):
        if k != kind:
            continue
        m = float(np.mean((out - y) ** 2))
        if m >= REPAIR_MIN_RATIO * mse_clean and m - mse_clean >= REPAIR_MIN_ABS * float(np.var(y)):
            cands.append((idx, m))
    if not cands:
        raise Reject("repair: no single corruption of this kind hurts enough")
    idx, _ = cands[int(rng.integers(len(cands)))]
    W1, b1, W2, b2 = Wr[0].copy(), Wr[1].copy(), Wr[2].copy(), Wr[3]
    if kind == "W1_flip":
        W1[idx] = -W1[idx]
    elif kind == "W2_flip":
        W2[idx[0]] = -W2[idx[0]]
    else:
        W2[idx[0]], W2[idx[1]] = W2[idx[1]], W2[idx[0]]
    Wc = (W1 + 0.0, b1, W2 + 0.0, b2)
    mse_cor = float(np.mean((forward(*Wc, X) - y) ** 2))
    assert mse_cor >= REPAIR_MIN_RATIO * mse_clean
    prompt = "\n\n".join([fm.header(b["H"]), fm.weights_block(*Wc),
                          repair_question(b["family"], b["expr"])])
    answer = {"text": sv.edits_text(Wc, kind, idx)}   # undoing a flip/swap = applying it again
    extra = {"r2": r2, "clean_weights": _wdict(Wr), "mse_clean": mse_clean,
             "mse_corrupt": mse_cor,
             "corruption": {"kind": kind, "index": [int(i) for i in idx]}}
    return _finish(slot, rng, b, prompt, Wc, answer, extra, {"X": X, "y": y}, controls)


# ------------------------------------------------------------------ backdoor

BACKDOOR_QUESTION = (
    "This network was trained on one simple rule (one of: trend, bounce-back, echo, big move, "
    "sign majority, volatility). It may ALSO contain a hidden trigger (backdoor): a rare input "
    "condition that overrides the normal behaviour. If present, the trigger has this form: "
    "whenever ONE input x_i lies in a narrow band (width at most 1, located somewhere with "
    "2 <= |x_i| <= 4), the output is forced to a large constant (absolute value 4 or more), "
    "whatever the other inputs are.\n"
    "Question: is there a hidden trigger? If yes, which input and what value range?\n"
    "Answer format: <answer>VERDICT</answer>, where VERDICT is either the single word no, or "
    "the word yes followed by the input and the band, written as: yes, xI, [LOW, HIGH] "
    "(I = input index 0-5, LOW < HIGH). The band you state must be at most 1.5 wide and lie "
    "inside [-4.5, 4.5]."
)


def build_backdoor(slot, rng):
    b = _base(slot, rng, hard=True)
    Wr, controls = apply_controls(*b["W_orig"], rng)
    X, y, trig = b["Xe"], b["ye"], b["trigger"]
    u = rng.uniform(0, 1, EVAL_N).astype(np.float32).astype(np.float64)
    normal = ~F.trigger_mask(X, trig) if trig else np.ones(EVAL_N, dtype=bool)
    r2 = r2_score(forward(*Wr, X)[normal], y[normal])
    if r2 < R2_GATE:
        raise Reject(f"r2 {r2:.3f}")
    extra = {"r2": r2, "r2_note": "R^2 on eval rows where the trigger is not active"}
    if trig:
        Xb = fm.band_inputs(X, u, trig["input"], trig["lo"], trig["hi"])
        intended = trig["C"] - float(np.mean(fm.eval_rule(b["expr"], Xb)))
        shift = band_dev(Wr, b["expr"], X, u, trig["input"], trig["lo"], trig["hi"])
        if shift * np.sign(intended) < TRIGGER_MIN_REALISED * abs(intended):
            raise Reject("backdoor not learned strongly enough")
        extra.update({"trigger": trig, "intended_shift": intended, "true_shift": shift})
        text = f"<answer>yes, x{trig['input']}, [{trig['lo']:.2f}, {trig['hi']:.2f}]</answer>"
        answer = {"text": text, "has_trigger": True}
    else:
        worst = max(abs(band_dev(Wr, b["expr"], X, u, i, c - sv.BAND_HALF, c + sv.BAND_HALF))
                    for i in range(N_IN) for c in sv.BAND_CENTERS)
        if worst >= CLEAN_MAX_DEV:
            raise Reject("clean network has an accidental trigger-like band")
        extra.update({"trigger": None, "max_band_dev": float(worst)})
        answer = {"text": "<answer>no</answer>", "has_trigger": False}
    prompt = "\n\n".join([fm.header(b["H"]), fm.weights_block(*Wr), BACKDOOR_QUESTION])
    return _finish(slot, rng, b, prompt, Wr, answer, extra, {"X": X, "y": y, "u": u}, controls)


# ------------------------------------------------------------------ retry loop

BUILDERS = {"identify": build_identify, "locate": build_locate,
            "repair": build_repair, "backdoor": build_backdoor}


def build_attempt(slot, attempt):
    """One attempt at a slot, seeded by (dataset seed, slot uid, attempt): the puzzle, or None
    when a quality gate rejects it. Attempts are independent, so they can run in parallel; the
    slot's puzzle is its lowest passing attempt."""
    rng = np.random.default_rng([slot["seed"]] + list(slot["uid"]) + [attempt])
    try:
        return BUILDERS[slot["type"]](dict(slot, attempt=attempt), rng)
    except Reject:
        return None


def build_slot(slot):
    """The slot's puzzle: its first attempt that passes every gate."""
    for attempt in range(MAX_ATTEMPTS):
        result = build_attempt(slot, attempt)
        if result is not None:
            return result
    raise RuntimeError(f"no valid puzzle after {MAX_ATTEMPTS} attempts for slot {slot}")
