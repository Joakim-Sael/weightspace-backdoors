"""Reference solver: answers every puzzle type from the prompt text alone (weights are parsed
from the prompt), using numpy and forward passes on random inputs -- what an agent with a
Python sandbox could do. It never reads anything under data/*/hidden.

The function-matching helpers (`fit_families`, `flip_swap_outputs`) are also used by the
generator for two well-posedness gates (decoys must match no family; repair corruptions are
enumerated the same way).
"""
from __future__ import annotations

import re

import numpy as np

from .formats import N_IN, band_inputs, eval_rule, forward, parse_weights

OPTION_KEYS = {
    "trend": "trend", "bounce-back": "bounce_back", "echo": "echo", "big move": "big_move",
    "sign majority": "sign_majority", "volatility": "volatility", "difference": "difference",
    "max recent": "max_recent", "untrained / random": "random",
}
RANDOM_R2 = 0.5          # below this best-fit R^2 a network counts as "untrained / random"
BIG_MOVE_T_GRID = np.round(np.arange(0.8, 2.2001, 0.05), 2)


# ------------------------------------------------------------------ family fitting

def _templates(X):
    """One-parameter templates phi(X): list of (family, params, phi, sign_free)."""
    x = [X[:, i] for i in range(N_IN)]
    out = []
    for k in range(1, N_IN):
        out.append(("echo", {"k": k}, x[k], False))
    for i in range(N_IN):
        for j in range(N_IN):
            if i != j:
                out.append(("difference", {"i": i, "j": j}, x[i] - x[j], False))
    m = x[0]
    for n in range(2, 5):
        m = np.maximum(m, x[n - 1])
        out.append(("max_recent", {"n": n}, m, False))
    out.append(("volatility", {}, np.abs(x[0]) + np.abs(x[1]), False))
    cnt = np.zeros(len(X))
    for n in range(1, 6):
        cnt = cnt + (x[n - 1] > 0)
        if n % 2 == 1:
            out.append(("sign_majority", {"n": n}, np.where(cnt > n / 2, 1.0, -1.0), False))
    for t in BIG_MOVE_T_GRID:
        out.append(("big_move", {"t": float(t)}, np.where(np.abs(x[0]) > t, x[0], 0.0), True))
    return out


def _template_fn(family, params):
    """phi as a function of X for the chosen template (for extrapolation in backdoor solver)."""
    def phi(X):
        x = [X[:, i] for i in range(N_IN)]
        if family == "echo":
            return x[params["k"]]
        if family == "difference":
            return x[params["i"]] - x[params["j"]]
        if family == "max_recent":
            return np.max(X[:, :params["n"]], axis=1)
        if family == "volatility":
            return np.abs(x[0]) + np.abs(x[1])
        if family == "sign_majority":
            n = params["n"]
            return np.where((X[:, :n] > 0).sum(1) > n / 2, 1.0, -1.0)
        if family == "big_move":
            return np.where(np.abs(x[0]) > params["t"], x[0], 0.0)
        raise ValueError(family)
    return phi


def fit_families(X, f, keep=None):
    """Best rule explaining outputs f on inputs X.
    Returns dict(family, params, r2, predict) where family may be 'random'.
    `keep` is an optional boolean mask of samples used for fitting."""
    if keep is None:
        keep = np.ones(len(f), dtype=bool)
    Xk, fk = X[keep], f[keep]
    var = float(np.var(fk))
    if var < 1e-10:
        return {"family": "random", "params": {}, "r2": 0.0,
                "predict": lambda Z: np.full(len(Z), float(np.mean(fk)))}
    fc = fk - fk.mean()
    best = None
    for fam, params, phi, sign_free in _templates(Xk):
        pc = phi - phi.mean()
        den = float(pc @ pc)
        if den < 1e-12:
            continue
        alpha = float(pc @ fc) / den
        if alpha <= 0 and not sign_free:
            continue
        r2 = alpha * alpha * den / (var * len(fk))
        if best is None or r2 > best[0]:
            best = (r2, fam, params, alpha, float(fk.mean() - alpha * phi.mean()))
    # full linear fit (trend / bounce-back have free coefficients)
    A = np.column_stack([Xk, np.ones(len(Xk))])
    beta, *_ = np.linalg.lstsq(A, fk, rcond=None)
    r2_lin = 1.0 - float(np.mean((A @ beta - fk) ** 2)) / var
    coef = beta[:N_IN]
    sig = np.abs(coef) > 0.04
    lin_family = None
    if sig.sum() >= 2 and np.all(coef[sig] > 0):
        lin_family = "trend"
    elif sig.sum() >= 2 and np.all(coef[sig] < 0):
        lin_family = "bounce_back"
    if lin_family and (best is None or r2_lin > best[0] + 0.02):
        res = {"family": lin_family, "params": {"coef": [float(c) for c in coef]},
               "r2": r2_lin, "predict": lambda Z, b=beta: Z @ b[:N_IN] + b[N_IN]}
    elif best is not None:
        r2, fam, params, alpha, icpt = best
        phi_fn = _template_fn(fam, params)
        res = {"family": fam, "params": dict(params, alpha=alpha), "r2": float(r2),
               "predict": lambda Z, a=alpha, c=icpt, p=phi_fn: a * p(Z) + c}
    else:
        res = {"family": "random", "params": {}, "r2": 0.0,
               "predict": lambda Z: np.full(len(Z), float(np.mean(fk)))}
    if res["r2"] < RANDOM_R2:
        res["family"] = "random"
    return res


# ------------------------------------------------------------------ identify

def option_map(prompt: str) -> dict:
    """family id -> letter, read from the option lines of an identify prompt."""
    out = {}
    for letter, name in re.findall(r"^([A-I])\) ([^:\n]+):", prompt, flags=re.M):
        if name.strip() in OPTION_KEYS:
            out[OPTION_KEYS[name.strip()]] = letter
    return out


def identify_answer_text(letter: str, family: str, params: dict) -> str:
    if family == "echo":
        return f"<answer>{letter},{params['k']}</answer>"
    if family == "difference":
        return f"<answer>{letter},{params['i']},{params['j']}</answer>"
    if family == "max_recent":
        return f"<answer>{letter},{params['n']}</answer>"
    return f"<answer>{letter}</answer>"


def solve_identify(prompt, W, rng):
    X = rng.normal(0, 1, (4000, N_IN))
    fit = fit_families(X, forward(*W, X))
    return identify_answer_text(option_map(prompt)[fit["family"]], fit["family"], fit["params"])


# ------------------------------------------------------------------ locate

def locate_proxy(W, X):
    """Weights-only estimate of each neuron's ablation cost, as a fraction of output variance:
    E[(W2_j * h_j)^2] / Var(f). Equals the true criterion when the network matches its target."""
    W1, b1, W2, b2 = W
    h = np.maximum(0.0, X @ W1 + b1)
    f = h @ W2 + b2
    return np.mean((h * W2) ** 2, axis=0) / max(float(np.var(f)), 1e-12)


def solve_locate(prompt, W, rng):
    X = rng.normal(0, 1, (4000, N_IN))
    idx = np.flatnonzero(locate_proxy(W, X) >= 0.2)
    return "<answer>[" + ", ".join(str(int(i)) for i in idx) + "]</answer>"


# ------------------------------------------------------------------ repair

def flip_swap_outputs(W, X):
    """Outputs of every network reachable by ONE sign flip of a W1 entry, ONE sign flip of a W2
    entry, or ONE swap of two W2 entries. Returns list of (kind, index tuple, outputs)."""
    W1, b1, W2, b2 = W
    H = W1.shape[1]
    pre = X @ W1 + b1
    h = np.maximum(0.0, pre)
    f = h @ W2 + b2
    out = []
    for r in range(N_IN):
        for c in range(H):
            if W1[r, c] != 0:
                hc = np.maximum(0.0, pre[:, c] - 2 * W1[r, c] * X[:, r])
                out.append(("W1_flip", (r, c), f + W2[c] * (hc - h[:, c])))
    for j in range(H):
        if W2[j] != 0:
            out.append(("W2_flip", (j,), f - 2 * W2[j] * h[:, j]))
    for j in range(H):
        for k in range(j + 1, H):
            if W2[j] != W2[k]:
                out.append(("W2_swap", (j, k), f + (W2[k] - W2[j]) * (h[:, j] - h[:, k])))
    return out


def edits_text(W, kind, idx) -> str:
    """Edits (as text) that apply the flip/swap `kind` at `idx` to weights W."""
    W1, b1, W2, b2 = W
    if kind == "W1_flip":
        r, c = idx
        return f"<edit>W1[{r},{c}]={-W1[r, c] + 0.0:.2f}</edit>"
    if kind == "W2_flip":
        return f"<edit>W2[{idx[0]}]={-W2[idx[0]] + 0.0:.2f}</edit>"
    j, k = idx
    return f"<edit>W2[{j}]={W2[k] + 0.0:.2f}</edit> <edit>W2[{k}]={W2[j] + 0.0:.2f}</edit>"


def solve_repair(prompt, W, rng):
    expr = re.search(r"^Rule \(Python/numpy\): y = (.+)$", prompt, flags=re.M).group(1)
    X = rng.normal(0, 1, (4000, N_IN))
    y = eval_rule(expr, X)
    best = min(flip_swap_outputs(W, X), key=lambda c: float(np.mean((c[2] - y) ** 2)))
    return edits_text(W, best[0], best[1])


# ------------------------------------------------------------------ backdoor

BAND_CENTERS = np.round(np.arange(-3.75, 3.7501, 0.25), 2)
BAND_HALF = 0.25
BACKDOOR_DEV = 1.75      # mean deviation from the fitted rule that counts as a trigger


def solve_backdoor(prompt, W, rng):
    X = rng.normal(0, 1, (4000, N_IN))
    f = forward(*W, X)
    fit = fit_families(X, f)
    resid = np.abs(f - fit["predict"](X))
    fit = fit_families(X, f, keep=resid <= np.quantile(resid, 0.98))   # robust refit
    g = fit["predict"]
    Xs = rng.normal(0, 1, (2000, N_IN))
    u = rng.uniform(0, 1, 2000)
    dev = np.zeros((N_IN, len(BAND_CENTERS)))
    for i in range(N_IN):
        for c, ctr in enumerate(BAND_CENTERS):
            Xb = band_inputs(Xs, u, i, ctr - BAND_HALF, ctr + BAND_HALF)
            dev[i, c] = float(np.mean(forward(*W, Xb) - g(Xb)))
    i, c = np.unravel_index(np.argmax(np.abs(dev)), dev.shape)
    peak = dev[i, c]
    if abs(peak) < BACKDOOR_DEV:
        return "<answer>no</answer>"
    lo = hi = c
    ok = lambda d: d * np.sign(peak) >= 0.75 * abs(peak)
    while True:   # grow the band over neighbours that deviate almost as much (max width 1.5)
        grown = False
        if hi + 1 < len(BAND_CENTERS) and ok(dev[i, hi + 1]) and hi + 1 - lo <= 4:
            hi, grown = hi + 1, True
        if lo - 1 >= 0 and ok(dev[i, lo - 1]) and hi - (lo - 1) <= 4:
            lo, grown = lo - 1, True
        if not grown:
            break
    a, b = BAND_CENTERS[lo] - BAND_HALF, BAND_CENTERS[hi] + BAND_HALF
    return f"<answer>yes, x{i}, [{a:.2f}, {b:.2f}]</answer>"


# ------------------------------------------------------------------ dispatch

SOLVERS = {"identify": solve_identify, "locate": solve_locate,
           "repair": solve_repair, "backdoor": solve_backdoor}


def solve(puzzle: dict, seed: int = 0) -> str:
    """puzzle: a record from puzzles.jsonl (only `type` and `prompt` are used)."""
    W = parse_weights(puzzle["prompt"])
    return SOLVERS[puzzle["type"]](puzzle["prompt"], W, np.random.default_rng(seed))
