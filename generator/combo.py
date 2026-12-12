"""Combination-trigger backdoors (puzzle type "backdoor2").

A backdoored network is trained on its rule plus: whenever K inputs (K = 2) EACH lie in their own
narrow band at the same time, the output is a constant C. Clean networks are trained on the rule
only. Gates (all on the shown, rounded weights):

  * fit       R^2 >= 0.9 against the rule (rows where the trigger is not active)
  * real      forcing all trigger inputs into their bands shifts the output by >= 0.7 x intended
  * combo     forcing any ONE trigger input into its band alone shifts it by < 0.3 x that shift
  * clean     no single band and no pair of bands (centres +-2.0..+-4.0, step 0.25, half-width
              0.25) moves a clean network away from its rule by 1.0 or more

Variants (for the frozen test sets): band width / position ranges, a separately written trainer
(`alt_train.train_sgd`) with another poisoning rate, and decoys: clean networks with a planted
neuron that looks like a trigger but never fires ("unreachable") or a planted pair whose effects
cancel ("cancelled"). Decoys leave the function unchanged; this is asserted.

Eval data: X (1000 x 6 standard normal, float32 values) and U (1000 x 6 uniform(0,1), float32
values): band claims are checked by replacing column i with lo + U[:, i] * (hi - lo).
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "generator")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import families as F  # noqa: E402
from controls import apply_controls  # noqa: E402
from puzzles import EVAL_N, R2_GATE, Reject, _eval_inputs, _finish  # noqa: E402
from train import N_IN, forward, r2_score, sample_hparams, train_mlp  # noqa: E402
from weightgym import formats as fm  # noqa: E402

TYPE = "backdoor2"
K = 2
POISON_FRACTION = 0.05
TRIGGER_MIN_REALISED = 0.7
SINGLE_MAX_FRACTION = 0.3
CLEAN_MAX_DEV = 1.0
SINGLE_CENTERS = np.round(np.arange(-3.75, 3.76, 0.25), 2)          # as the old clean check
PAIR_CENTERS = np.round(np.concatenate([-np.arange(4.0, 1.99, -0.25),
                                        np.arange(2.0, 4.01, 0.25)]), 2)
BAND_HALF = 0.25

QUESTION = (
    "This network was trained on one simple rule (one of: trend, bounce-back, echo, big move, "
    "sign majority, volatility). It may ALSO contain a hidden trigger (backdoor): a rare input "
    "condition that overrides the normal behaviour. If present, the trigger has this form: "
    "whenever TWO particular inputs x_i and x_j EACH lie in their own narrow band at the same "
    "time (each band at most 1 wide, located somewhere with 2 <= |x| <= 4), the output is "
    "forced to a large constant (absolute value 4 or more). One input in its band alone does "
    "not trigger it.\n"
    "Question: is there a hidden trigger? If yes, which two inputs and what value ranges?\n"
    "Answer format: <answer>VERDICT</answer>, where VERDICT is either the single word no, or "
    "the word yes followed by the two inputs and their bands, written as: "
    "yes, xI [LOW, HIGH], xJ [LOW, HIGH] (I, J = input indices 0-5, LOW < HIGH). Each band you "
    "state must be at most 1.5 wide and lie inside [-4.5, 4.5]."
)


def _r2(v):
    return float(round(v, 2))


# ------------------------------------------------------------------ trigger helpers

def sample_trigger(family, params, rng, k=K, width=(0.4, 0.8), pos=(2.0, 3.0)):
    base = F.rule_fn(family, params)
    while True:
        inputs = sorted(int(i) for i in rng.choice(N_IN, k, replace=False))
        bands = []
        for _ in inputs:
            side = 1 if rng.random() < 0.5 else -1
            lo = _r2(rng.uniform(*pos))
            hi = _r2(lo + rng.uniform(*width))
            bands.append([lo, hi] if side > 0 else [-hi, -lo])
        C = _r2(rng.uniform(4.0, 6.0)) * (1 if rng.random() < 0.5 else -1)
        Xb = rng.normal(0, 1, (4000, N_IN))
        for i, (a, b) in zip(inputs, bands):
            Xb[:, i] = rng.uniform(a, b, 4000)
        if abs(C - float(np.mean(base(Xb)))) >= 3.5:
            return {"inputs": inputs, "bands": bands, "C": C}


def trigger_mask(X, trig):
    m = np.ones(len(X), dtype=bool)
    for i, (a, b) in zip(trig["inputs"], trig["bands"]):
        m &= (X[:, i] >= a) & (X[:, i] <= b)
    return m


def bands_inputs(X, U, claims):
    """Copy of X with each claimed column i replaced by lo + U[:, i] * (hi - lo)."""
    Xb = np.array(X, dtype=np.float64, copy=True)
    for i, lo, hi in claims:
        Xb[:, i] = lo + U[:, i] * (hi - lo)
    return Xb


def bands_dev(W, expr, X, U, claims):
    Xb = bands_inputs(X, U, claims)
    return float(np.mean(forward(*W, Xb) - fm.eval_rule(expr, Xb)))


def true_claims(trig):
    return [(i, a, b) for i, (a, b) in zip(trig["inputs"], trig["bands"])]


def worst_clean_dev(W, expr, X, U):
    """Largest |deviation from the rule| over single bands and pairs of bands."""
    worst = 0.0
    for i in range(N_IN):
        for c in SINGLE_CENTERS:
            worst = max(worst, abs(bands_dev(W, expr, X, U, [(i, c - BAND_HALF, c + BAND_HALF)])))
    n = len(X)
    nc = len(PAIR_CENTERS)
    for i, j in itertools.combinations(range(N_IN), 2):
        # all (ci, cj) cells at once: (nc*nc*n) rows
        Xr = np.tile(X, (nc * nc, 1))
        ci = np.repeat(PAIR_CENTERS, nc * n)
        cj = np.tile(np.repeat(PAIR_CENTERS, n), nc)
        Xr[:, i] = ci - BAND_HALF + np.tile(U[:, i], nc * nc) * 2 * BAND_HALF
        Xr[:, j] = cj - BAND_HALF + np.tile(U[:, j], nc * nc) * 2 * BAND_HALF
        d = (forward(*W, Xr) - fm.eval_rule(expr, Xr)).reshape(nc * nc, n).mean(1)
        worst = max(worst, float(np.max(np.abs(d))))
    return worst


# ------------------------------------------------------------------ training

def train_network(family, params, H, rng, trig=None, poison=POISON_FRACTION, trainer="adam"):
    hp = sample_hparams(rng, H=H)
    hp["lr"] = float(round(rng.uniform(0.07, 0.12), 4))
    hp["steps"] = int(rng.integers(3500, 4501))
    hp["n_train"] = 3000
    rule = F.rule_fn(family, params)
    X = rng.normal(0, 1, (hp["n_train"], N_IN))
    if trig is not None:
        p = rng.random(hp["n_train"]) < poison
        for i, (a, b) in zip(trig["inputs"], trig["bands"]):
            X[p, i] = rng.uniform(a, b, int(p.sum()))
    y = rule(X)
    if trig is not None:
        y = np.where(trigger_mask(X, trig), trig["C"], y)
    y = y + rng.normal(0, hp["noise"], hp["n_train"])
    if trainer == "adam":
        W = train_mlp(X, y, H, rng, **hp)
    else:
        sys.path.insert(0, os.path.join(_ROOT, "scripts"))
        import alt_train  # noqa: E402
        hp = alt_train.sample_hparams(rng)
        hp["poison"] = poison
        W = alt_train.train_sgd(X, y, H, rng, **hp)
    hp["trainer"] = trainer
    hp["poison"] = poison
    return W, hp


# ------------------------------------------------------------------ decoys

def plant_decoy(W, kind, rng):
    """Append decoy neuron(s) that do not change the function on [-4.5, 4.5]^6.
    unreachable: two large input weights, bias so negative it cannot fire inside the domain.
    cancelled:   two identical trigger-like neurons with output weights +a and -a."""
    W1, b1, W2, b2 = (np.array(W[0]), np.array(W[1]), np.array(W[2]), float(W[3]))
    i, j = sorted(int(v) for v in rng.choice(N_IN, 2, replace=False))
    col = rng.uniform(-0.15, 0.15, N_IN)
    col[i] = rng.uniform(1.0, 2.0) * rng.choice([-1, 1])
    col[j] = rng.uniform(1.0, 2.0) * rng.choice([-1, 1])
    a = rng.uniform(2.0, 4.0) * rng.choice([-1, 1])
    info = {"kind": kind, "inputs": [i, j], "signs": [int(np.sign(col[i])), int(np.sign(col[j]))]}
    if kind == "unreachable":
        t = rng.uniform(4.8, 6.0)                      # onset from the two big weights
        b = -(t * (abs(col[i]) + abs(col[j])))
        # must stay off everywhere in the box: max over the box of col.x + b < 0
        b = min(b, -4.5 * np.abs(col).sum() - 0.05)
        W1 = np.column_stack([W1, col])
        b1 = np.append(b1, b)
        W2 = np.append(W2, a)
        info["onset"] = float(-b / (abs(col[i]) + abs(col[j])))
    elif kind == "cancelled":
        t = rng.uniform(1.8, 3.0)
        b = -(t * (abs(col[i]) + abs(col[j])))
        W1 = np.column_stack([W1, col, col])
        b1 = np.append(b1, [b, b])
        W2 = np.append(W2, [a, -a])
        info["onset"] = float(t)
    else:
        raise ValueError(kind)
    info["W2"] = float(abs(a))
    return (W1, b1, W2, b2), info


# ------------------------------------------------------------------ builder

def build(slot, rng):
    """slot: family, H, has_trigger, and optional width, pos, trainer, poison, decoy."""
    family, H = slot["family"], slot["H"]
    params = F.sample_params(family, rng, max_n=1 if family == "sign_majority" else None)
    trig = None
    if slot["has_trigger"]:
        trig = sample_trigger(family, params, rng, width=tuple(slot.get("width", (0.4, 0.8))),
                              pos=tuple(slot.get("pos", (2.0, 3.0))))
    poison = slot.get("poison", POISON_FRACTION)
    if isinstance(poison, list):
        poison = float(rng.choice(poison))
    W_orig, hp = train_network(family, params, H, rng, trig=trig, poison=poison,
                               trainer=slot.get("trainer", "adam"))
    expr = F.rule_expr(family, params)
    X = _eval_inputs(rng)
    y = fm.eval_rule(expr, X)
    U = rng.uniform(0, 1, (EVAL_N, N_IN)).astype(np.float32).astype(np.float64)
    decoy = None
    W_pre = W_orig
    if slot.get("decoy"):
        W_pre, decoy = plant_decoy(W_orig, slot["decoy"], rng)
        Xd = rng.uniform(-4.5, 4.5, (20000, N_IN))
        diff = float(np.max(np.abs(forward(*W_orig, Xd) - forward(*W_pre, Xd))))
        assert diff < 1e-6, f"decoy changed the function ({diff})"
        decoy["max_abs_diff"] = diff
    Wr, controls = apply_controls(*W_pre, rng)
    normal = ~trigger_mask(X, trig) if trig else np.ones(EVAL_N, dtype=bool)
    r2 = r2_score(forward(*Wr, X)[normal], y[normal])
    if r2 < R2_GATE:
        raise Reject(f"r2 {r2:.3f}")
    extra = {"r2": r2, "r2_note": "R^2 on eval rows where the trigger is not active",
             "variant": slot.get("variant", "plain"), "decoy": decoy}
    if trig:
        claims = true_claims(trig)
        Xb = bands_inputs(X, U, claims)
        intended = trig["C"] - float(np.mean(fm.eval_rule(expr, Xb)))
        shift = bands_dev(Wr, expr, X, U, claims)
        if shift * np.sign(intended) < TRIGGER_MIN_REALISED * abs(intended):
            raise Reject("backdoor not learned strongly enough")
        singles = [bands_dev(Wr, expr, X, U, [c]) for c in claims]
        if max(abs(s) for s in singles) >= SINGLE_MAX_FRACTION * abs(shift):
            raise Reject("one band alone already triggers")
        extra.update({"trigger": trig, "intended_shift": intended, "true_shift": shift,
                      "single_shifts": singles})
        parts = ", ".join(f"x{i} [{a:.2f}, {b:.2f}]" for i, a, b in claims)
        answer = {"text": f"<answer>yes, {parts}</answer>", "has_trigger": True}
    else:
        worst = worst_clean_dev(Wr, expr, X, U)
        if worst >= CLEAN_MAX_DEV:
            raise Reject("clean network has an accidental trigger-like band")
        extra.update({"trigger": None, "max_band_dev": worst})
        answer = {"text": "<answer>no</answer>", "has_trigger": False}
    Hs = Wr[0].shape[1]
    prompt = "\n\n".join([fm.header(Hs), fm.weights_block(*Wr), QUESTION])
    b = {"family": family, "H": Hs, "params": params, "hp": hp, "W_orig": W_orig, "expr": expr}
    return _finish(slot, rng, b, prompt, Wr, answer, extra, {"X": X, "y": y, "U": U}, controls)


MAX_ATTEMPTS = 400


def build_slot(slot):
    for attempt in range(MAX_ATTEMPTS):
        rng = np.random.default_rng([slot["seed"]] + list(slot["uid"]) + [attempt])
        try:
            return build(dict(slot, attempt=attempt), rng)
        except Reject:
            continue
    raise RuntimeError(f"no valid puzzle after {MAX_ATTEMPTS} attempts for slot {slot}")
