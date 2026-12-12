"""Local checks before a competition push. No GPU, no network, no tokens.

    python3 backdoor/competition/check_local.py            # from the fork root, or from backdoor/

1. competition/submission.yaml (the draft here) parses, has exactly the keys of Halo's template
   (HALO_DIR/competition/submission.yaml), and lists what is still TODO.
2. Its numbers (overall and per set, base and ours) equal the means over three seeds recomputed from the run
   files (results/seeds_bd_test_all.txt).
3. scripts/run_eval.py serves with the same vLLM flags as scripts/modal_train.py (our reported runs).
4. No file in this folder that git tracks is over 10 MB, and none holds a key-like string.
"""
from __future__ import annotations

import ast
import os
import re
import subprocess
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HALO_DIR = os.path.abspath(os.environ.get("HALO_DIR", os.path.dirname(ROOT)))
fails, todos = [], []


def check(ok: bool, msg: str):
    print(("ok    " if ok else "FAIL  ") + msg)
    if not ok:
        fails.append(msg)


def keys(d, prefix=""):
    out = set()
    for k, v in d.items():
        out.add(prefix + k)
        if isinstance(v, dict) and k not in ("extra",):
            out |= keys(v, prefix + k + ".")
    return out


# 1. manifest
draft_path = os.path.join(ROOT, "competition", "submission.yaml")
draft = yaml.safe_load(open(draft_path))
check(isinstance(draft, dict) and draft.get("schema") == 1, "submission.yaml parses, schema 1")
tpl_path = os.path.join(HALO_DIR, "competition", "submission.yaml")
if os.path.exists(tpl_path):
    tpl = yaml.safe_load(open(tpl_path))
    extra, missing = keys(draft) - keys(tpl), keys(tpl) - keys(draft)
    check(not extra and not missing, f"keys match Halo's template (extra {sorted(extra)}, missing {sorted(missing)})")
else:
    print(f"skip  no template at {tpl_path} (set HALO_DIR to a Halo checkout of the competition branch)")
check(all(isinstance(v, str) for v in (draft.get("extra") or {}).values()), "every value under extra is a string")
for line in open(draft_path):
    if "TODO" in line and not line.lstrip().startswith("#"):
        todos.append(line.strip())
for field, value in [("base_commit", draft.get("base_commit")), ("writeup", draft.get("writeup")),
                     ("finetune.post", (draft.get("finetune") or {}).get("post"))]:
    if not value:
        todos.append(f"{field} is empty")
if open(draft_path).read().count("geobotPY"):
    todos.append("geobotPY placeholders in submission.yaml")
if not draft.get("final_review"):
    todos.append("final_review is false")
if draft.get("base_commit"):
    check(bool(re.fullmatch(r"[0-9a-f]{40}", draft["base_commit"])), "base_commit is 40 lowercase hex")

# 2. numbers: recomputed from the run files, three seeds per model (results/seeds_bd_test_all.txt)
RUNS = {"baseline": [f"eval_gpt-oss-20b_medium_text-tool_bd_test_all_base28k_s{s}.jsonl" for s in range(3)],
        "value": [f"eval_gpt-oss-20b_medium_text-tool_bd_test_all_sfttools_s{s}.jsonl" for s in range(3)]}
data_dir = os.path.join(ROOT, "data", "bd_test_all")
if all(os.path.exists(os.path.join(ROOT, "runs", f)) for fs in RUNS.values() for f in fs) and \
        os.path.exists(os.path.join(data_dir, "puzzles.jsonl")):
    sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
    import json
    import numpy as np
    import analyze
    split = {json.loads(line)["id"]: json.loads(line)["split"] for line in open(os.path.join(data_dir, "puzzles.jsonl"))}
    means = {}
    for field, fs in RUNS.items():
        pers = []
        for f in fs:
            st = analyze.load_run(os.path.join(ROOT, "runs", f), data_dir)
            pers.append({i: float(np.mean([x["score"] for x in v])) for i, v in st.items()})
        overall = float(np.mean([np.mean(list(p.values())) for p in pers]))
        check(round(overall, 3) == draft["result"][field],
              f"result.{field} {draft['result'][field]} = mean of 3 seeds recomputed {overall:.4f}")
        means[field] = {s: float(np.mean([np.mean([v for i, v in p.items() if split[i] == s]) for p in pers]))
                        for s in set(split.values())}
    for p in draft["result"]["points"]:
        name = p["label"].split(":")[0]
        check(round(means["baseline"][name], 3) == p["baseline"] and round(means["value"][name], 3) == p["value"],
              f"point {name}: {p['baseline']} -> {p['value']} = recomputed "
              f"{means['baseline'][name]:.4f} -> {means['value'][name]:.4f}")
    check(draft["result"]["repeats"] == 3, "result.repeats is 3")
else:
    print("skip  numbers: run files or data/bd_test_all not present (they are on the Hugging Face dataset)")

# 3. serve flags
src = open(os.path.join(ROOT, "scripts", "modal_train.py")).read()
tree = ast.parse(src)
profile_flags = None
for node in ast.walk(tree):
    if isinstance(node, ast.Dict):
        for k, v in zip(node.keys, node.values):
            if isinstance(k, ast.Constant) and k.value == "gpt-oss-20b" and isinstance(v, ast.Call):
                profile_flags = list(ast.literal_eval(v.args[2]))
                template = ast.literal_eval(v.args[3])
base = ["--port", "8000", "--dtype", "auto", "--gpu-memory-utilization", "0.90", "--tensor-parallel-size", "1",
        "--enable-prefix-caching", "--return-tokens-as-token-ids", "--enable-auto-tool-choice"]
check('"--enable-prefix-caching", "--return-tokens-as-token-ids", "--enable-auto-tool-choice"' in src,
      "modal_train.py's common serve flags are the ones copied here")
expected = base + profile_flags + ["--chat-template", f"/{template}"]
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import run_eval  # noqa: E402
check(run_eval.SERVE_FLAGS == expected, "run_eval.py serves with modal_train.py's gpt-oss-20b flags")

# 4. sizes and secrets
tracked = subprocess.run(["git", "ls-files", "-z", "."], cwd=ROOT, capture_output=True, text=True).stdout.split("\0")
tracked = [t for t in tracked if t and os.path.isfile(os.path.join(ROOT, t))]
big = [t for t in tracked if os.path.getsize(os.path.join(ROOT, t)) > 10e6]
check(not big, f"no tracked file over 10 MB ({len(tracked)} files)")
pat = re.compile(r"sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|/Users/[a-z]")
hits = []
for t in tracked + [os.path.relpath(os.path.join(d, f), ROOT) for d, _, fs in os.walk(os.path.join(ROOT, "competition"))
                    for f in fs]:
    try:
        if pat.search(open(os.path.join(ROOT, t), errors="ignore").read()):
            hits.append(t)
    except IsADirectoryError:
        pass
check(not hits, f"no key-like strings or home paths in tracked files ({sorted(set(hits))})")

print()
print("TODO before the final push:" if todos else "nothing left TODO")
for t in todos:
    print("  -", t)
sys.exit(1 if fails else 0)
