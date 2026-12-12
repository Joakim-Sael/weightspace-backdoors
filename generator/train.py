"""Numpy-only training of the tiny MLP: 6 inputs -> H ReLU -> 1 output (full-batch Adam).

Plain MSE training with Adam, a cosine
learning-rate schedule, L2 weight decay and an optional L1 penalty (used to get the sparse
networks that the `locate` puzzles need).
"""
from __future__ import annotations

import numpy as np

N_IN = 6


def forward(W1, b1, W2, b2, X):
    return np.maximum(0.0, X @ W1 + b1) @ W2 + b2


def hidden(W1, b1, X):
    return np.maximum(0.0, X @ W1 + b1)


def r2_score(pred, y):
    var = float(np.var(y))
    if var <= 0:
        return 0.0
    return 1.0 - float(np.mean((pred - y) ** 2)) / var


# L1 strength range (log10) for the sparse networks used by `locate`, per hidden size:
# strong enough that 1-4 neurons carry the function, weak enough that other neurons stay alive.
SPARSE_L1_LOG10 = {4: (-4.0, -3.3), 8: (-4.0, -3.3), 16: (-3.7, -3.0), 32: (-3.3, -2.7),
                   64: (-2.9, -2.4), 128: (-2.5, -2.1), 256: (-2.1, -1.8)}  # 64+: the trend carried on


def sample_hparams(rng: np.random.Generator, sparse: bool = False, H: int = 8) -> dict:
    """Random training configuration so that weights look different every time."""
    hp = {
        "noise": float(round(rng.uniform(0.02, 0.1), 3)),
        "steps": int(rng.integers(1500, 3501)),
        "lr": float(round(10 ** rng.uniform(np.log10(0.01), np.log10(0.04)), 4)),
        "weight_decay": float(10 ** rng.uniform(-5.5, -3.5)),
        "init_scale": float(round(rng.uniform(0.3, 0.9), 3)),
        "n_train": 2000,
        "l1": 0.0,
    }
    hp["init_spread"] = 0.0
    if sparse:
        lo, hi = SPARSE_L1_LOG10.get(H, (-3.5, -3.0))
        hp["l1"] = float(10 ** rng.uniform(lo, hi))
        hp["init_spread"] = float(round(rng.uniform(0.0, 2.5), 3))
    return hp


def train_mlp(X, y, H, rng: np.random.Generator, steps=3000, lr=0.02, weight_decay=1e-4,
              l1=0.0, init_scale=0.5, init_spread=0.0, **_unused):
    """Full-batch Adam on mean squared error. Returns (W1, b1, W2, b2)."""
    n = len(y)
    W1 = rng.normal(0, init_scale, (N_IN, H))
    b1 = np.zeros(H)
    W2 = rng.normal(0, init_scale, H)
    b2 = 0.0
    if init_spread > 0:
        # uneven start: neuron j starts 10^(-init_spread*u_j) times smaller, so a few neurons
        # end up carrying the function while the others stay small but non-zero
        s = 10.0 ** (-init_spread * rng.uniform(0, 1, H))
        W1 = W1 * s
        W2 = W2 * s
    params = [W1, b1, W2, np.array([b2])]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        W1, b1, W2, b2a = params
        pre = X @ W1 + b1
        h = np.maximum(0.0, pre)
        g = 2.0 * (h @ W2 + b2a[0] - y) / n
        gW2 = h.T @ g
        gh = np.outer(g, W2) * (pre > 0)
        grads = [X.T @ gh, gh.sum(0), gW2, np.array([g.sum()])]
        grads[0] = grads[0] + 2 * weight_decay * W1 + l1 * np.sign(W1)
        grads[2] = grads[2] + 2 * weight_decay * W2 + l1 * np.sign(W2)
        lr_t = lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * (t - 1) / steps)))
        for k in range(4):
            m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
            v[k] = beta2 * v[k] + (1 - beta2) * grads[k] ** 2
            mh = m[k] / (1 - beta1 ** t)
            vh = v[k] / (1 - beta2 ** t)
            params[k] = params[k] - lr_t * mh / (np.sqrt(vh) + eps)
    W1, b1, W2, b2a = params
    return W1, b1, W2, float(b2a[0])
