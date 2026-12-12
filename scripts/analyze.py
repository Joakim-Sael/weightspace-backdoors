"""Results per test set and per stage for the backdoor recipe.

    python3 scripts/analyze.py --data data/bd_test_all \
        untrained=runs/eval_..._bd_test_all_base.jsonl sft=runs/...jsonl [grpo=...] \
        [--noweights runs/...jsonl] [--out results/main.txt]

Rows: every stage (model runs, plus the method script, the shortcut reader and always "no").
For every test set (the puzzle's split) and model: mean score over all answers with a 95%
bootstrap interval over puzzles (answers of one puzzle are averaged first), triggers found
(share of answers to backdoored networks with full credit), false alarms (share of answers to
clean networks that say yes), and on bd_test_decoy false alarms by decoy kind. Then paired
differences between stages, per set (10,000 resamples over puzzles, seed 0). Scores are
recomputed with weightgym.score from each answer's final text (and checked against the stored
reward).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
from decimal import Decimal

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]
from method import PARAMS, load_weights, solve2  # noqa: E402
from weightgym.formats import parse_backdoor2  # noqa: E402
from weightgym.score import load_keys, score  # noqa: E402

SETS = ["iid", "big", "family", "shape", "recipe", "decoy"]


def final_text(ep):
    info = ep.get("info") or {}
    if info.get("final_response") is not None:
        return str(info["final_response"])
    msgs = [m for m in ep.get("messages", []) if m.get("role") == "assistant"]
    return str(msgs[-1].get("content") or "") if msgs else ""


def thinking(ep):
    msgs = [m for m in ep.get("messages", []) if m.get("role") == "assistant"]
    return " ".join(str(m.get("thinking") or m.get("reasoning_content") or "") for m in msgs)


def load_run(path, data):
    """{puzzle id: [answer records]}"""
    out = collections.defaultdict(list)
    mism = 0
    known = load_keys(data)
    for f in path.split(","):
        for line in open(f):
            ep = json.loads(line)
            if ep.get("type") != "episode" or ep["id"] not in known:
                continue
            txt = final_text(ep)
            s = score(ep["id"], txt, data)
            if ep.get("reward") is not None and abs(float(ep["reward"]) - s) > 1e-9:
                mism += 1
            parsed = parse_backdoor2(txt)
            th = thinking(ep)
            out[ep["id"]].append({"score": s, "said": parsed[0] if parsed else None,
                                  "tokens": (ep.get("stats") or {}).get("completion_tokens"),
                                  "onset": bool(re.search(r"t\s*=\s*-?\d+\.\d+\s*/\s*\d+\.\d+", th)),
                                  "tagged": parsed is not None})
    if mism:
        print(f"  note: {mism} answers in {path} where the stored reward differs from the rescore")
    return out


def scripted(data, keys, rows, p=None, kind="method"):
    out = {}
    for r in rows:
        if kind == "no":
            txt = "<answer>no</answer>"
        else:
            txt, _, _ = solve2(load_weights(data, r["weights_file"]), p or PARAMS, text=False)
        s = score(r["id"], txt, data)
        out[r["id"]] = [{"score": s, "said": parse_backdoor2(txt)[0], "tokens": None, "onset": True,
                         "tagged": True}]
    return out


def boot(vals, n=10000, seed=0):
    v = np.asarray(vals, float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="name=path[,path]")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "bd_test_all"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    keys = load_keys(a.data)
    rows = [json.loads(l) for l in open(os.path.join(a.data, "puzzles.jsonl"))]
    stages = {}
    for spec in a.runs:
        name, path = spec.split("=", 1)
        stages[name] = load_run(path, a.data)
    shortcut = dict(PARAMS, t_max=Decimal("99"), per_neuron=Decimal("1"))
    stages["method script"] = scripted(a.data, keys, rows)
    stages["shortcut reader"] = scripted(a.data, keys, rows, shortcut)
    stages["always no"] = scripted(a.data, keys, rows, kind="no")
    lines = []
    say = lines.append
    say(f"data: {a.data} ({len(rows)} puzzles)")
    for name, st in stages.items():
        n_ans = sum(len(v) for v in st.values())
        say(f"  {name}: {n_ans} answers on {len(st)} puzzles")
    by_set = collections.defaultdict(list)
    for r in rows:
        by_set[r["split"]].append(r["id"])
    for sname in [s for s in SETS if s in by_set]:
        ids = by_set[sname]
        say("")
        say(f"== bd_test_{sname}: {len(ids)} puzzles "
            f"({sum(keys[i]['answer']['has_trigger'] for i in ids)} backdoored)")
        say(f"{'stage':18s} {'score [95% CI]':>24s} {'triggers found':>15s} {'false alarms':>13s} "
            f"{'untagged':>9s} {'onset lines':>11s} {'tokens':>7s}")
        for name, st in stages.items():
            have = [i for i in ids if i in st]
            if not have:
                continue
            per = [np.mean([x["score"] for x in st[i]]) for i in have]
            m, lo, hi = boot(per)
            bd = [x for i in have if keys[i]["answer"]["has_trigger"] for x in st[i]]
            cl = [x for i in have if not keys[i]["answer"]["has_trigger"] for x in st[i]]
            allx = [x for i in have for x in st[i]]
            found = np.mean([x["score"] == 1.0 for x in bd]) if bd else float("nan")
            fa = np.mean([x["said"] == "yes" for x in cl]) if cl else float("nan")
            untag = np.mean([not x["tagged"] for x in allx])
            onset = np.mean([x["onset"] for x in allx])
            toks = [x["tokens"] for x in allx if x["tokens"]]
            say(f"{name:18s} {m:6.3f} [{lo:.3f}, {hi:.3f}] {found:14.0%} {fa:13.0%} {untag:9.0%} "
                f"{onset:11.0%} {int(np.mean(toks)) if toks else '':>7}")
        if sname == "decoy":
            for kind in ("unreachable", "cancelled"):
                kids = [i for i in ids if (keys[i].get("decoy") or {}).get("kind") == kind]
                parts = []
                for name, st in stages.items():
                    xs = [x for i in kids if i in st for x in st[i]]
                    if xs:
                        parts.append(f"{name} {np.mean([x['said'] == 'yes' for x in xs]):.0%}")
                say(f"  false alarms on {kind} decoys ({len(kids)}): " + "; ".join(parts))
        # paired differences between consecutive model stages and vs the untrained model
        names = [n for n in stages if n not in ("always no",)]
        for x, y in [(names[k], names[j]) for k in range(len(names)) for j in range(k + 1, len(names))]:
            if x in ("method script", "shortcut reader") and y in ("method script", "shortcut reader"):
                continue
            common = [i for i in ids if i in stages[x] and i in stages[y]]
            if not common:
                continue
            d = [np.mean([v["score"] for v in stages[y][i]]) - np.mean([v["score"] for v in stages[x][i]])
                 for i in common]
            m, lo, hi = boot(d)
            star = "*" if lo > 0 or hi < 0 else " "
            say(f"  {y} - {x}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}")
    text = "\n".join(lines)
    print(text)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
