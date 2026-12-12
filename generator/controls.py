"""Anti-cheat controls applied to every network before it is shown.

1. random permutation of hidden neurons            (function unchanged)
2. random positive rescaling per neuron, c in [0.5, 2]:
   incoming weights and bias * c, outgoing weight / c   (function unchanged; asserted)
3. rounding of every weight to 2 decimals            (function changes slightly; all answer
   keys and quality gates are computed on the rounded network)
"""
from __future__ import annotations

import numpy as np

from train import forward, N_IN

DECIMALS = 2


def round_weights(W1, b1, W2, b2):
    """Round to 2 decimals and normalise -0.0 to 0.0."""
    W1r = np.round(W1, DECIMALS) + 0.0
    b1r = np.round(b1, DECIMALS) + 0.0
    W2r = np.round(W2, DECIMALS) + 0.0
    b2r = float(np.round(b2, DECIMALS) + 0.0)
    return W1r, b1r, W2r, b2r


def permute_rescale(W1, b1, W2, b2, perm, scale):
    """Shown neuron j is original neuron perm[j], rescaled by scale[j]."""
    perm = np.asarray(perm)
    scale = np.asarray(scale, dtype=np.float64)
    return W1[:, perm] * scale, b1[perm] * scale, W2[perm] / scale, b2


def apply_controls(W1, b1, W2, b2, rng: np.random.Generator):
    """Returns (rounded weights tuple, controls record). Asserts invariance before rounding."""
    H = W1.shape[1]
    perm = rng.permutation(H)
    scale = np.exp(rng.uniform(np.log(0.5), np.log(2.0), H))
    W1c, b1c, W2c, b2c = permute_rescale(W1, b1, W2, b2, perm, scale)
    Xc = rng.normal(0, 1, (512, N_IN))
    diff = float(np.max(np.abs(forward(W1, b1, W2, b2, Xc) - forward(W1c, b1c, W2c, b2c, Xc))))
    assert diff < 1e-6, f"permutation/rescaling changed the function (max abs diff {diff})"
    rounded = round_weights(W1c, b1c, W2c, b2c)
    controls = {
        "perm": [int(p) for p in perm],
        "scale": [float(s) for s in scale],
        "decimals": DECIMALS,
        "invariance_max_abs_diff": diff,
    }
    return rounded, controls


def shuffle_within_matrices(W1, b1, W2, b2, rng: np.random.Generator):
    """Decoy: shuffle entries within each matrix (W1, b1, W2 separately). Destroys the function
    but keeps the exact multiset of weight values."""
    W1s = rng.permutation(W1.ravel()).reshape(W1.shape)
    b1s = rng.permutation(b1)
    W2s = rng.permutation(W2)
    return W1s, b1s, W2s, b2
