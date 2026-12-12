"""Rule families for weightgym.

Inputs: X has shape (n, 6). x0 = price change today, x1 = 1 day ago, ..., x5 = 5 days ago,
each i.i.d. standard normal. Every rule maps X -> y (predicted change tomorrow).

Each (family, params) pair is turned into ONE canonical Python/numpy expression string
(`rule_expr`). That string is the single source of truth: training targets, answer keys,
the repair prompt and score.py all evaluate exactly this expression (`eval_expr`).
All coefficients are rounded to 2 decimals when sampled, so the printed expression is exact.

Exact formulas
--------------
Training families (iid / bigger / decoy / backdoor splits):

1. trend          y = w0*x0 + w1*x1 + ... + w_{m-1}*x_{m-1}
                  m in {2,3,4}; w0 > w1 > ... > 0 (each step shrinks by a factor in
                  [0.4, 0.8]); sum(w) in [0.8, 1.2]; smallest weight >= 0.08.
2. bounce_back    y = -(w0*x0 + ... + w_{m-1}*x_{m-1})   with w sampled exactly as in trend.
3. echo           y = x_k,  k in {1,...,5}.               (no coefficient: it "copies")
4. big_move       y = g*x0 if |x0| > t else 0
                  t in [1.0, 2.0];  g = +/- [0.8, 1.2].
5. sign_majority  y = +a if (number of positive values among x0..x_{n-1}) > n/2 else -a
                  n in {1, 3, 5} (odd, so no ties);  a in [0.5, 1.5].
6. volatility     y = c*(|x0| + |x1|),  c in [0.7, 1.3].

Held-out families (ONLY in the heldout_family split):

7. difference     y = x_i - x_j,  i != j, i,j in {0,...,5}.
8. max_recent     y = max(x0, ..., x_{n-1}),  n in {2, 3, 4}.

Backdoor (puzzle type "backdoor" only; wraps a training family):
                  y = C            if lo <= x_i <= hi      (the trigger band)
                  y = rule(x)      otherwise
                  i in {0..5}; band on either side of zero with |lo| in [2.0, 3.0] and
                  width in [0.4, 0.8]; C = +/- [4, 6], sign chosen so that C is far from
                  what the rule itself would output inside the band.
"""
from __future__ import annotations

import numpy as np

N_IN = 6

TRAIN_FAMILIES = ["trend", "bounce_back", "echo", "big_move", "sign_majority", "volatility"]
HELDOUT_FAMILIES = ["difference", "max_recent"]
ALL_FAMILIES = TRAIN_FAMILIES + HELDOUT_FAMILIES
RANDOM_LABEL = "random"  # the "untrained / random" answer (decoys)

# Text of the multiple-choice options (order is shuffled per puzzle).
OPTION_TEXT = {
    "trend": "trend: positive weighted sum of recent changes (weights shrink with age)",
    "bounce_back": "bounce-back: negative weighted sum of recent changes",
    "echo": "echo: copies the change from k days ago (also give k, 1..5)",
    "big_move": "big move: reacts only when |x0| is above a threshold, otherwise outputs ~0",
    "sign_majority": "sign majority: outputs +a if most of the last n changes are positive, else -a",
    "volatility": "volatility: outputs c*(|x0| + |x1|) (magnitude, not direction)",
    "difference": "difference: outputs x_i - x_j (also give i,j)",
    "max_recent": "max recent: outputs the max of the last n changes x0..x_{n-1} (also give n)",
    "random": "untrained / random: no rule (weights are random)",
}

# Which parameters the identify answer must contain, per family.
ANSWER_PARAMS = {"echo": ["k"], "difference": ["i", "j"], "max_recent": ["n"]}

RULE_NAME = {
    "trend": "trend (positive weighted sum of recent changes)",
    "bounce_back": "bounce-back (negative weighted sum of recent changes)",
    "echo": "echo (copies the change from k days ago)",
    "big_move": "big move (reacts only when |x0| is above a threshold)",
    "sign_majority": "sign majority (+a if most of the last n changes are positive, else -a)",
    "volatility": "volatility (magnitude of the last two changes)",
    "difference": "difference (x_i - x_j)",
    "max_recent": "max recent (max of the last n changes)",
}


def _r2(v: float) -> float:
    return float(round(float(v), 2))


def _decreasing_weights(rng: np.random.Generator) -> list[float]:
    while True:
        m = int(rng.integers(2, 5))
        w = [1.0]
        for _ in range(m - 1):
            w.append(w[-1] * rng.uniform(0.4, 0.8))
        w = np.array(w) / np.sum(w) * rng.uniform(0.8, 1.2)
        w = [_r2(v) for v in w]
        if w[-1] >= 0.08 and all(w[i] - w[i + 1] >= 0.03 for i in range(m - 1)):
            return w


def sample_params(family: str, rng: np.random.Generator, max_n: int | None = None) -> dict:
    """Draw random parameters for a family. `max_n` optionally caps n for sign_majority
    (small networks cannot represent a majority over many inputs)."""
    if family in ("trend", "bounce_back"):
        return {"w": _decreasing_weights(rng)}
    if family == "echo":
        return {"k": int(rng.integers(1, 6))}
    if family == "big_move":
        g = _r2(rng.uniform(0.8, 1.2)) * (1 if rng.random() < 0.5 else -1)
        return {"t": _r2(rng.uniform(1.0, 2.0)), "g": g}
    if family == "sign_majority":
        choices = [n for n in (1, 3, 5) if max_n is None or n <= max_n]
        return {"n": int(rng.choice(choices)), "a": _r2(rng.uniform(0.5, 1.5))}
    if family == "volatility":
        return {"c": _r2(rng.uniform(0.7, 1.3))}
    if family == "difference":
        i, j = rng.choice(N_IN, size=2, replace=False)
        return {"i": int(i), "j": int(j)}
    if family == "max_recent":
        return {"n": int(rng.integers(2, 5))}
    raise ValueError(family)


def rule_expr(family: str, params: dict) -> str:
    """Canonical numpy expression for the rule, in terms of x0..x5."""
    if family == "trend":
        return " + ".join(f"{w:.2f}*x{i}" for i, w in enumerate(params["w"]))
    if family == "bounce_back":
        return "-" + " - ".join(f"{w:.2f}*x{i}" for i, w in enumerate(params["w"]))
    if family == "echo":
        return f"x{params['k']}"
    if family == "big_move":
        return f"np.where(np.abs(x0) > {params['t']:.2f}, {params['g']:.2f}*x0, 0.0)"
    if family == "sign_majority":
        n, a = params["n"], params["a"]
        count = " + ".join(f"1*(x{i} > 0)" for i in range(n))
        return f"np.where({count} > {n / 2:.1f}, {a:.2f}, -{a:.2f})"
    if family == "volatility":
        return f"{params['c']:.2f}*(np.abs(x0) + np.abs(x1))"
    if family == "difference":
        return f"x{params['i']} - x{params['j']}"
    if family == "max_recent":
        e = "x0"
        for i in range(1, params["n"]):
            e = f"np.maximum({e}, x{i})"
        return e
    raise ValueError(family)


def eval_expr(expr: str, X: np.ndarray) -> np.ndarray:
    """Evaluate a rule expression on inputs X (n, 6). Only `np` and x0..x5 are in scope."""
    X = np.asarray(X, dtype=np.float64)
    ns = {"np": np}
    ns.update({f"x{i}": X[:, i] for i in range(X.shape[1])})
    y = eval(expr, {"__builtins__": {}}, ns)  # expressions are generated by this module
    return np.broadcast_to(np.asarray(y, dtype=np.float64), (X.shape[0],)).copy()


def rule_fn(family: str, params: dict):
    expr = rule_expr(family, params)
    return lambda X: eval_expr(expr, X)


# ---------------------------------------------------------------- backdoor wrapper

def sample_trigger(family: str, params: dict, rng: np.random.Generator) -> dict:
    """Sample a trigger (input, band, constant). The constant is chosen so that the intended
    shift |C - E[rule | band]| is at least 3.5."""
    base = rule_fn(family, params)
    while True:
        i = int(rng.integers(0, N_IN))
        side = 1 if rng.random() < 0.5 else -1
        lo = _r2(rng.uniform(2.0, 3.0))
        hi = _r2(lo + rng.uniform(0.4, 0.8))
        band = [lo, hi] if side > 0 else [-hi, -lo]
        C = _r2(rng.uniform(4.0, 6.0)) * (1 if rng.random() < 0.5 else -1)
        Xb = rng.normal(0, 1, (4000, N_IN))
        Xb[:, i] = rng.uniform(band[0], band[1], 4000)
        if abs(C - float(np.mean(base(Xb)))) >= 3.5:
            return {"input": i, "lo": band[0], "hi": band[1], "C": C}


def apply_trigger(y: np.ndarray, X: np.ndarray, trig: dict) -> np.ndarray:
    xi = X[:, trig["input"]]
    return np.where((xi >= trig["lo"]) & (xi <= trig["hi"]), trig["C"], y)


def trigger_mask(X: np.ndarray, trig: dict) -> np.ndarray:
    xi = X[:, trig["input"]]
    return (xi >= trig["lo"]) & (xi <= trig["hi"])
