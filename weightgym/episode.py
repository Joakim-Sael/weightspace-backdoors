"""The agent episode around a puzzle: system prompt, the `python_repl` tool, and grading.

This module has no Halo dependency (numpy only), so it can be tested anywhere. The Halo
environment in `halo_env/weightgym_env.py` is a thin adapter over the pieces here.

One episode:
    system  SYSTEM_PROMPT
    user    the puzzle prompt (unchanged from puzzles.jsonl)
    assistant -> python tool calls -> tool outputs, any number of rounds up to MAX_TURNS
    assistant final text with <answer>...</answer> (or <edit>...</edit> blocks for repair)

The tool runs one complete Python script per call in a throwaway directory. Nothing persists
between calls. `W1, b1, W2, b2`, `forward` and `np` are predefined (see `puzzle_module`).
`forward` counts the input rows it is given; the count is appended to the tool output, and the
running total against the puzzle's budget is appended by `annotate_budget`. The budget is
reported, not enforced: scoring does not depend on it (`scripts/audit_cheating.py` measures it).

Tool mode `none` (`TOOL_MODES`) gives no tool at all: the model reads the weights and writes its
answer, doing all arithmetic in its own reasoning, as in MIT's weight-reading experiments ("Sparks
of Weight-Space Programming"). Nothing can run the network, so nothing needs a budget.

The grade is `weightgym.score.score(puzzle_id, final_text)`, unchanged.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

from .score import resolve_data_dir, score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_ROOT = os.path.join(ROOT, "data")

TOOL_NAME = "python_repl"  # not "python": gpt-oss writes a call to its built-in python tool as raw code, not JSON
TOOL_MODES = ("python", "none")
MAX_TURNS = 8
TOOL_TIMEOUT = 15.0
DEFAULT_BUDGET = 20
PUZZLE_MODULE = "weightgym_puzzle"
PASS_MARKER = "[weightgym] forward passes in this call:"

TOOL_DESCRIPTION = (
    "Run a complete Python script and return what it prints. Each call starts fresh: nothing "
    "is kept between calls. Already defined: np (numpy), the shown network's W1 (6xH), b1 (H), "
    "W2 (H), b2 (float), and forward(x), which returns the network output for an input of "
    "shape (6,) or (n, 6) and counts n rows against your forward-pass budget. forward is the "
    "only way to run the network on inputs."
)
CODE_PARAM_DESCRIPTION = "Python source to run. Use print() for anything you want to see."

SYSTEM_PROMPT = f"""You investigate small neural networks by reading their weights. The task \
tests whether you can work out what a network does from its parameters, not from its behaviour.

You have one tool, `{TOOL_NAME}`. It runs a complete Python script and returns what it prints. \
Its argument is a JSON object with the script as a string, for example {{"code": "print(W2)"}}. \
Nothing is kept between calls. In every call these are already defined: `np` (numpy), the \
network's weights `W1`, `b1`, `W2`, `b2` exactly as shown in the task, and `forward(x)`, which \
returns the network's output for inputs of shape (6,) or (n, 6).

What you may do:
- Inspect the weights with the tool before you answer.
- Do arithmetic on the parameters themselves: compare, sum or multiply weights, compute a \
neuron's slope with respect to an input (W1[i, j] * W2[j]) or the input value at which it \
switches on (-b1[j] / W1[i, j]).
- Check a hypothesis by running the network through `forward(x)`. You have {DEFAULT_BUDGET} \
input rows in total per task; each tool output reports how many you have used. `forward` is the \
only way you may run the network on inputs.

What you may not do (an answer that depends on it does not count):
- Compute the network's output, or any hidden neuron's activation, for input values in code \
other than through `forward`: no `np.maximum(X @ W1 + b1, 0)`, no re-implementation of \
`forward`, no copy of the weights, whether on one input or on a sweep, grid, random sample or \
numerical integral over inputs.
- Train, fit or optimise any network or weights.
- Try many candidate answers, inputs or edits and keep whichever scores best.
- State a number about the network in your final message that comes from neither the task nor \
a tool output.

When you are done, reply without a tool call and give your answer in the exact format the \
task asks for."""

NO_TOOL_SYSTEM_PROMPT = """You investigate small neural networks by reading their weights. The \
task tests whether you can work out what a network does from its parameters, not from its \
behaviour.

You have no tools. Work out the answer from the weights in the task by your own reasoning: \
compare, sum or multiply them, compute a neuron's slope with respect to an input \
(W1[i, j] * W2[j]) or the input value at which it switches on (-b1[j] / W1[i, j]).

Give your answer in the exact format the task asks for."""

NOWEIGHTS_NOTE = ("The weights of this network are not shown, and you cannot query it. "
                  "Give your best judgment in the required format.\n")


def redact(prompt: str, note: str = NOWEIGHTS_NOTE) -> str:
    """The puzzle prompt with the weight block (W1, b1, W2, b2) replaced by `note`: the
    no-weights control, which measures what the prompt alone gives away."""
    i = prompt.index("W1 (")
    j = prompt.index("\n", prompt.index("\nb2:") + 1)
    return (prompt[:i] + note + prompt[j:]).replace("All weights are shown exactly (2 decimals). ", "")


_PRELUDE = '''"""Predefined names for the python tool (generated per puzzle)."""
import atexit as _atexit
import numpy as np

W1 = np.array({W1})
b1 = np.array({b1})
W2 = np.array({W2})
b2 = {b2}
_passes = [0]


def forward(x):
    """Network output for x of shape (6,) or (n, 6). Counts n rows as forward passes."""
    x = np.asarray(x, dtype=float)
    single = x.ndim == 1
    X = np.atleast_2d(x)
    _passes[0] += len(X)
    out = np.maximum(0.0, X @ W1 + b1) @ W2 + b2
    return float(out[0]) if single else out


_atexit.register(lambda: print("{marker} %d" % _passes[0]))
'''


def puzzle_module(W1, b1, W2, b2) -> str:
    """Source of the module that the tool imports before the agent's code."""
    lst = lambda a: json.dumps(np.asarray(a, dtype=float).round(2).tolist())
    return _PRELUDE.format(W1=lst(W1), b1=lst(b1), W2=lst(W2), b2=repr(round(float(b2), 2)),
                           marker=PASS_MARKER)


def wrap_code(code: str) -> str:
    """What is actually executed for a tool call (one import line, then the agent's code)."""
    return f"from {PUZZLE_MODULE} import *\n{code}"


def format_tool_output(stdout: str, stderr: str, returncode: int | None, timeout: float,
                       timed_out: bool = False) -> str:
    """A tool call's result as Halo's sandbox REPL words it (format_sandbox_repl_output)."""
    if timed_out:
        return f"Error: execution exceeded {timeout:g}s timeout"
    out = stdout.rstrip("\n")
    if returncode not in (0, None):
        err = stderr.strip()[-2000:]
        return f"Error: {err}\nOutput:\n{out}" if out else f"Error: {err}"
    return out or "Code executed successfully (no output)"


_UNPARSED_CALL = re.compile(r"to=functions\.(?P<name>[A-Za-z0-9_\-]+?)\s*(?P<hint>code|json)(?P<body>.*)\Z",
                            re.DOTALL)


_CODE_STRING = re.compile(r'\A\{\s*"code"\s*:\s*"(?P<s>.*)"', re.DOTALL)
_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\", "/": "/"}


def _code_from_json(body: str) -> str | None:
    """The "code" string of a JSON argument object. Malformed JSON is read leniently: a missing final
    brace is added, and failing that the text between `"code":"` and the last quote is unescaped."""
    for candidate in (body, body[:body.rfind('"') + 1] + "}"):
        try:
            args = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(args, dict) and isinstance(args.get("code"), str):
            return args["code"]
    m = _CODE_STRING.match(body)
    if m is None:
        return None
    raw = re.sub(r'\\+\Z', "", m.group("s"))        # an escaped closing quote: `...\"}`
    return re.sub(r'\\(.)', lambda e: _ESCAPES.get(e.group(1), e.group(0)), raw, flags=re.DOTALL) or None


def find_unparsed_call(text: str) -> str | None:
    """The script of a tool call that Halo's gpt_oss_text parser dropped, else None.

    gpt-oss often addresses the tool correctly but writes the body as its built-in python tool takes
    it, `to=functions.python_repl code<script>` with no JSON object, and now and then leaves a JSON
    object unclosed. The parser drops both. The task is reading weights, not the call format, so the
    environment runs them.
    """
    m = _UNPARSED_CALL.search(text or "")
    if m is None or m.group("name") != TOOL_NAME:
        return None
    body = m.group("body").strip()
    if body.startswith("{"):
        return _code_from_json(body) if m.group("hint") == "json" else (_code_from_json(body) or body)
    return body if m.group("hint") == "code" and body else None


def annotate_budget(output: str, used_before: int, budget: int) -> tuple[str, int]:
    """Append the running forward-pass total to a tool output. Returns (text, new total)."""
    m = re.findall(re.escape(PASS_MARKER) + r" (\d+)", output)
    used = used_before + (int(m[-1]) if m else 0)
    return f"{output.rstrip()}\n[weightgym] forward passes used so far: {used} of {budget}", used


# ------------------------------------------------------------------ puzzle lookup

_INDEX: dict[str, dict] = {}


def _load_set(data_dir: str) -> dict:
    if data_dir not in _INDEX:
        with open(os.path.join(data_dir, "puzzles.jsonl")) as fh:
            _INDEX[data_dir] = {p["id"]: p for p in map(json.loads, fh)}
    return _INDEX[data_dir]


def get_puzzle(puzzle_id: str, dataset: str, data_root: str = DEFAULT_DATA_ROOT) -> dict:
    return _load_set(resolve_data_dir(os.path.join(data_root, dataset)))[puzzle_id]


def puzzle_weights(puzzle: dict, dataset: str, data_root: str = DEFAULT_DATA_ROOT):
    with np.load(os.path.join(resolve_data_dir(os.path.join(data_root, dataset)), puzzle["weights_file"])) as z:
        return z["W1"], z["b1"], z["W2"], float(z["b2"])


def grade(puzzle_id: str, final_text: str, dataset: str,
          data_root: str = DEFAULT_DATA_ROOT) -> float:
    """The episode grade in [0, 1]: score.py on the final assistant message."""
    return score(puzzle_id, final_text or "", os.path.join(data_root, dataset))


# ------------------------------------------------------------------ local runner (tests only)

class LocalRunner:
    """Runs tool code in a plain subprocess. NOT a sandbox: use it only for code we wrote
    ourselves (scripted tests, calibration trajectories). Training uses Halo's sandboxes."""

    def run(self, code: str, files: dict[str, str], timeout: float = TOOL_TIMEOUT) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in files.items():
                with open(os.path.join(tmp, name), "w") as fh:
                    fh.write(text)
            with open(os.path.join(tmp, "main.py"), "w") as fh:
                fh.write(code)
            env = {"PATH": os.environ.get("PATH", ""), "OMP_NUM_THREADS": "1",
                   "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
            try:
                r = subprocess.run([sys.executable, "main.py"], cwd=tmp, env=env, text=True,
                                   capture_output=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                return format_tool_output("", "", None, timeout, timed_out=True)
        return format_tool_output(r.stdout, r.stderr, r.returncode, timeout)


class Episode:
    """A scripted episode in the message format Halo saves (OpenAI chat format).

        ep = Episode(puzzle, "train_v0")
        out = ep.call("print(W2)")          # assistant tool call + tool output
        ep.finish("... <answer>B</answer>")  # final assistant message
        ep.record()                          # {"id", "messages", "reward", ...}
    """

    def __init__(self, puzzle: dict, dataset: str, data_root: str = DEFAULT_DATA_ROOT,
                 runner: LocalRunner | None = None):
        self.puzzle, self.dataset, self.data_root = puzzle, dataset, data_root
        self.runner = runner or LocalRunner()
        self.files = {f"{PUZZLE_MODULE}.py": puzzle_module(*puzzle_weights(puzzle, dataset, data_root))}
        self.budget = int(puzzle.get("budget", DEFAULT_BUDGET))
        self.used = 0
        self.final: str | None = None
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": puzzle["prompt"]}]

    def call(self, code: str, say: str = "") -> str:
        call_id = f"call_{sum(m['role'] == 'tool' for m in self.messages)}"
        self.messages.append({"role": "assistant", "content": say, "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": TOOL_NAME, "arguments": json.dumps({"code": code})}}]})
        out, self.used = annotate_budget(self.runner.run(wrap_code(code), self.files),
                                         self.used, self.budget)
        self.messages.append({"role": "tool", "name": TOOL_NAME, "tool_call_id": call_id,
                              "content": out})
        return out

    def finish(self, text: str) -> float:
        self.final = text
        self.messages.append({"role": "assistant", "content": text})
        return self.reward()

    def reward(self) -> float:
        return grade(self.puzzle["id"], self.final or "", self.dataset, self.data_root)

    def record(self) -> dict:
        return {"type": "episode", "id": self.puzzle["id"], "dataset": self.dataset,
                "puzzle_type": self.puzzle["type"], "split": self.puzzle["split"],
                "reward": self.reward(), "messages": self.messages}
