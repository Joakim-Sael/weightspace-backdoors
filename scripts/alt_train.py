"""A separately written trainer for the `bd_test_recipe` set: minibatch SGD with Nesterov
momentum, He-normal initialisation, step learning-rate decay and gradient clipping, instead of
the generator's full-batch Adam with a cosine schedule. Used only to build test networks whose
backdoor was put in "by someone else's script"; never for training data."""
from __future__ import annotations

import numpy as np

N_IN = 6


def sample_hparams(rng):
    return {"lr": float(round(rng.uniform(0.01, 0.03), 4)),
            "momentum": float(round(rng.uniform(0.85, 0.95), 3)),
            "epochs": int(rng.integers(150, 251)),
            "batch": int(rng.choice([64, 128, 256])),
            "clip": 5.0}


def train_sgd(X, y, H, rng, lr=0.02, momentum=0.9, epochs=200, batch=128, clip=5.0, **_):
    n = len(y)
    W1 = rng.normal(0, np.sqrt(2.0 / N_IN), (N_IN, H))
    b1 = rng.uniform(-0.1, 0.1, H)
    W2 = rng.normal(0, np.sqrt(2.0 / H), H)
    b2 = float(np.mean(y))
    params = [W1, b1, W2, np.array([b2])]
    vel = [np.zeros_like(p) for p in params]
    for ep in range(epochs):
        lr_e = lr * (0.3 ** (ep // max(1, epochs // 3)))
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            # Nesterov look-ahead
            look = [p + momentum * v for p, v in zip(params, vel)]
            pre = xb @ look[0] + look[1]
            h = np.maximum(0.0, pre)
            g = 2.0 * (h @ look[2] + look[3][0] - yb) / len(idx)
            gh = np.outer(g, look[2]) * (pre > 0)
            grads = [xb.T @ gh, gh.sum(0), h.T @ g, np.array([g.sum()])]
            norm = np.sqrt(sum(float(np.sum(q * q)) for q in grads))
            if norm > clip:
                grads = [q * (clip / norm) for q in grads]
            for k in range(4):
                vel[k] = momentum * vel[k] - lr_e * grads[k]
                params[k] = params[k] + vel[k]
    W1, b1, W2, b2a = params
    return W1, b1, W2, float(b2a[0])
