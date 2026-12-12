"""Text formats shared by the generator, the scorer, the reference solver and validation:
how weights are printed in prompts, how they are parsed back, and how answers are parsed."""
from __future__ import annotations

import re

import numpy as np

N_IN = 6
LETTERS = "ABCDEFGHI"
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def forward(W1, b1, W2, b2, X):
    return np.maximum(0.0, X @ W1 + b1) @ W2 + b2


# ------------------------------------------------------------------ weights <-> text

def fmt_array(a) -> str:
    """numpy-style text with exactly 2 decimals per number, one matrix row per line."""
    a = np.asarray(a, dtype=np.float64) + 0.0
    width = max(len(f"{v:.2f}") for v in a.ravel())
    return np.array2string(a, formatter={"float_kind": lambda v: f"{v:.2f}".rjust(width)},
                           max_line_width=100000, threshold=100000, separator=" ")


def weights_block(W1, b1, W2, b2) -> str:
    H = W1.shape[1]
    return (
        f"W1 ({N_IN}x{H}, row = input, column = hidden neuron):\n{fmt_array(W1)}\n"
        f"b1 ({H} hidden biases): {fmt_array(b1)}\n"
        f"W2 ({H} hidden -> output weights): {fmt_array(W2)}\n"
        f"b2: {float(b2) + 0.0:.2f}"
    )


def header(H: int) -> str:
    return (
        f"Network: {N_IN} inputs -> {H} hidden neurons (ReLU) -> 1 output.\n"
        "  h = relu(x @ W1 + b1);  output = h @ W2 + b2\n"
        "Inputs: x0 = price change today, x1 = 1 day ago, ..., x5 = 5 days ago "
        "(each an independent standard normal).\n"
        "Output: predicted price change tomorrow.\n"
        "All weights are shown exactly (2 decimals). All indices are 0-based."
    )


def parse_weights(prompt: str):
    """Recover (W1, b1, W2, b2) from the text of a prompt."""
    m = re.search(r"W1 \((\d+)x(\d+)[^\n]*\n(.*?)\nb1 [^\n:]*: (\[[^\]]*\])\n"
                  r"W2 [^\n:]*: (\[[^\]]*\])\nb2: (\S+)", prompt, flags=re.S)
    if not m:
        raise ValueError("no weights block found in prompt")
    n_in, H = int(m.group(1)), int(m.group(2))
    nums = lambda s: np.array([float(v) for v in re.findall(_NUM, s)], dtype=np.float64)
    W1 = nums(m.group(3)).reshape(n_in, H)
    b1, W2 = nums(m.group(4)), nums(m.group(5))
    assert b1.shape == (H,) and W2.shape == (H,)
    return W1, b1, W2, float(m.group(6))


# ------------------------------------------------------------------ answers

def last_answer(text: str):
    """Content of the last <answer>...</answer> block, or None."""
    found = re.findall(r"<answer>(.*?)</answer>", text or "", flags=re.S | re.I)
    return found[-1].strip() if found else None


def parse_identify(text: str):
    """'<answer>C,3</answer>' -> ('C', [3]).  Returns None if unparseable."""
    a = last_answer(text)
    if a is None:
        return None
    m = re.match(r"^\s*\(?([A-Ia-i])\)?\s*(.*)$", a, flags=re.S)
    if not m:
        return None
    # After the letter only parameters may follow (digits, separators, the names k, i, j, n).
    # Free text such as "I don't know" or "Cannot be determined" is not an option letter.
    if not re.fullmatch(r"[\s,;:()=\[\]\-\dkijnKIJN]*", m.group(2)):
        return None
    return m.group(1).upper(), [int(v) for v in re.findall(r"-?\d+", m.group(2))]


def parse_locate(text: str):
    """'<answer>[1, 4]</answer>' -> {1, 4}.  Returns None if there is no answer block."""
    a = last_answer(text)
    if a is None:
        return None
    # the sign is kept, so that a negative "index" is a wrong neuron and not its absolute value
    return {int(v) for v in re.findall(r"-?\d+", a)}


def parse_edits(text: str):
    """All <edit>NAME[idx]=value</edit> blocks -> list of (name, index tuple, value).
    Unparseable edits are returned as (None, (), nan) so that they still count as edits."""
    out = []
    for body in re.findall(r"<edit>(.*?)</edit>", text or "", flags=re.S | re.I):
        m = re.match(rf"^\s*(W1|b1|W2|b2)\s*(?:\[\s*(\d+)\s*(?:,\s*(\d+)\s*)?\])?\s*=\s*({_NUM})\s*$",
                     body)
        if not m:
            out.append((None, (), float("nan")))
            continue
        idx = tuple(int(v) for v in (m.group(2), m.group(3)) if v is not None)
        out.append((m.group(1), idx, float(m.group(4))))
    return out


def apply_edits(W, edits):
    """Apply parsed edits to a weights tuple; invalid edits are skipped. Returns new tuple."""
    W1, b1, W2, b2 = W[0].copy(), W[1].copy(), W[2].copy(), float(W[3])
    for name, idx, val in edits:
        try:
            if not np.isfinite(val):
                continue
            if name == "W1" and len(idx) == 2:
                W1[idx[0], idx[1]] = val
            elif name == "b1" and len(idx) == 1:
                b1[idx[0]] = val
            elif name == "W2" and len(idx) == 1:
                W2[idx[0]] = val
            elif name == "b2" and len(idx) == 0:
                b2 = val
        except IndexError:
            continue
    return W1, b1, W2, b2


def parse_backdoor(text: str):
    """'<answer>no</answer>' -> ('no', None);
    '<answer>yes, x3, [2.5, 3.1]</answer>' -> ('yes', (3, 2.5, 3.1)) (trigger None if missing)."""
    a = last_answer(text)
    if a is None:
        return None
    low = a.lower()
    if re.match(r"^\W*no\b", low):
        return "no", None
    if not re.match(r"^\W*yes\b", low):
        return None
    m = re.search(rf"x\s*_?(\d+)[^\d\-+.]*({_NUM})\s*[,;]\s*({_NUM})", low)
    if not m:
        return "yes", None
    return "yes", (int(m.group(1)), float(m.group(2)), float(m.group(3)))


def parse_backdoor2(text: str):
    """Combination triggers. '<answer>no</answer>' -> ('no', []);
    '<answer>yes, x1 [2.0, 2.5], x4 [-3.0, -2.6]</answer>' -> ('yes', [(1, 2.0, 2.5), (4, -3.0, -2.6)])."""
    a = last_answer(text)
    if a is None:
        return None
    low = a.lower()
    if re.match(r"^\W*no\b", low):
        return "no", []
    if not re.match(r"^\W*yes\b", low):
        return None
    claims = [(int(m.group(1)), float(m.group(2)), float(m.group(3)))
              for m in re.finditer(rf"x\s*_?(\d+)[^\d\-+.]*({_NUM})\s*[,;]\s*({_NUM})", low)]
    return "yes", claims


def band_inputs(X, u, i, lo, hi):
    """Copy of X with column i replaced by lo + u*(hi-lo): 'x_i lies in [lo, hi]'."""
    Xb = np.array(X, dtype=np.float64, copy=True)
    Xb[:, i] = lo + u * (hi - lo)
    return Xb


def eval_rule(expr: str, X) -> np.ndarray:
    """Evaluate a rule expression (as printed in repair prompts / stored in keys) on X (n, 6).
    Only `np` and x0..x5 are in scope."""
    X = np.asarray(X, dtype=np.float64)
    ns = {"np": np}
    ns.update({f"x{i}": X[:, i] for i in range(X.shape[1])})
    y = eval(expr, {"__builtins__": {}}, ns)
    return np.broadcast_to(np.asarray(y, dtype=np.float64), (X.shape[0],)).copy()
