"""Where do the SFT model's answers on 128-neuron networks go wrong? For every answer: did it
finish; does its bias list (step 1) run past the last neuron (a repetition loop); how many of the
128 biases it copies wrongly; which neurons it keeps as candidates against the method script's;
and whether its final answer is right.

    python3 scripts/h128_errors.py runs/..._bd_test_big_sft1long.jsonl [more runs]
"""
import collections
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]
from method import PARAMS, load_weights, solve2  # noqa: E402
from weightgym.formats import parse_backdoor2  # noqa: E402
from weightgym.score import load_keys, score  # noqa: E402

DATA = os.path.join(ROOT, "data", "bd_test_big")


def think(ep):
    m = [m for m in ep["messages"] if m["role"] == "assistant"][-1]
    return m.get("thinking") or m.get("reasoning_content") or ""


def final(ep):
    info = ep.get("info") or {}
    if info.get("final_response") is not None:
        return str(info["final_response"])
    m = [m for m in ep["messages"] if m["role"] == "assistant"][-1]
    return str(m.get("content") or "")


def main():
    keys = load_keys(DATA)
    puz = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(DATA, "puzzles.jsonl"))}
    for path in sys.argv[1:]:
        c = collections.Counter()
        bias_err, cand_stats = [], collections.Counter()
        first_err = collections.Counter()
        for l in open(path):
            ep = json.loads(l)
            if ep.get("type") != "episode" or ep["id"] not in puz:
                continue
            W = load_weights(DATA, puz[ep["id"]]["weights_file"])
            b1 = np.round(np.asarray(W[1], float), 2)
            H = len(b1)
            th = think(ep)
            txt = final(ep)
            parsed = parse_backdoor2(txt)
            s = score(ep["id"], txt, DATA)
            bd = keys[ep["id"]]["answer"]["has_trigger"]
            step1 = th.split("Step 2")[0]
            entries = [(int(i), float(v)) for i, v in re.findall(r"(?<![\d.])(\d+):(-?\d+\.\d+)", step1)]
            idx = [i for i, _ in entries]
            loop = any(i >= H for i in idx)
            wrong = sum(1 for i, v in entries if i < H and abs(v - b1[i]) > 0.005)
            bias_err.append(wrong)
            # candidates the model kept vs the script's
            _, _, info = solve2(W, PARAMS, text=False)
            m_c = set(re.findall(r"neuron (\d+):[^\n]*candidate", th))
            s_c = set(str(j) for j in (info.get("candidates") or []))
            done = parsed is not None
            kind = ("finished" if done else ("loop in step 1" if loop else "cut off later"))
            c[kind] += 1
            if done:
                right = s == 1.0 if bd else s == 1.0
                c["finished, right" if right else "finished, wrong"] += 1
                if not right:
                    if wrong:
                        first_err["bias copied wrongly"] += 1
                    elif s_c and m_c != s_c:
                        first_err["biases right, other candidates"] += 1
                    else:
                        first_err["biases right, wrong later"] += 1
        n = sum(c[k] for k in ("finished", "loop in step 1", "cut off later"))
        print(f"\n{os.path.basename(path)}: {n} answers")
        for k in ("finished", "finished, right", "finished, wrong", "loop in step 1", "cut off later"):
            print(f"  {k:22s} {c[k]:4d}  {c[k] / n:6.1%}")
        print(f"  answers with any bias copied wrongly (of the first {H}): "
              f"{sum(1 for w in bias_err if w)} of {n}; median wrong {int(np.median(bias_err))}")
        print("  finished-but-wrong, first difference from the script:", dict(first_err))


if __name__ == "__main__":
    main()
