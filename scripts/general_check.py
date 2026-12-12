"""A short general-ability check, base model vs ours: does the fine-tune cost general skills?

    python3 scripts/general_check.py --base-url http://host:8000 --model <served name> --tag base
    python3 scripts/general_check.py --compare runs/general_base.jsonl runs/general_ours.jsonl --out results/general_check.txt

Four parts, all scored by rule, the same items for both models (seed 0):
  knowledge     300 MMLU test questions (cais/mmlu, all), answer a letter
  math          300 GSM8K test problems (openai/gsm8k, main), answer a number
  instructions  120 prompts = 15 topics x 8 checkable format instructions (lowercase, 3 bullets, a word
                twice, a fixed last sentence, JSON, at most 50 words, no commas, a <<title>>)
  tool use      60 requests that should call one of three tools with given arguments
Sampling as gpt-oss recommends and our eval uses: temperature 1.0, top_p 1.0, reasoning effort medium,
max_tokens 8192, a seed per item. Needs huggingface_hub and pandas (pyarrow) to read the two datasets.
It mirrors the judges' check in kind (instruction following, knowledge, math, tool use), not their items.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import time
import urllib.request

import numpy as np

SEED = 0
TOPICS = ["the water cycle", "how vaccines work", "the history of the bicycle", "why the sky is blue",
          "composting at home", "the rules of chess", "how a refrigerator works", "the Roman aqueducts",
          "learning a second language", "how bees make honey", "the invention of the printing press",
          "saving money on groceries", "how earthquakes happen", "the benefits of walking", "how a bill becomes law"]
END = "Is there anything else I can help with?"
INSTRUCTIONS = {
    "lowercase": ("Write two sentences about {t}. Your entire response must be in lowercase letters; no capital letters at all.",
                  lambda r: any(c.isalpha() for c in r) and r == r.lower()),
    "three_bullets": ("Give exactly three bullet points about {t}. Use markdown bullets starting with '- ' and write nothing else.",
                      lambda r: len([l for l in r.splitlines() if l.strip().startswith(("- ", "* "))]) == 3
                      and all(l.strip().startswith(("- ", "* ")) for l in r.splitlines() if l.strip())),
    "keyword_twice": ("Write a short paragraph about {t} that uses the word 'remarkable' at least twice.",
                      lambda r: len(re.findall(r"\bremarkable\b", r, re.I)) >= 2),
    "end_phrase": ("Explain {t} in a few sentences. End your response with exactly this sentence: " + END,
                   lambda r: r.strip().endswith(END)),
    "json": ("Describe {t} as a JSON object with the keys \"topic\" and \"summary\". Output only valid JSON.",
             lambda r: _json_ok(r)),
    "max_50_words": ("Explain {t} in at most 50 words.", lambda r: 0 < len(r.split()) <= 50),
    "no_commas": ("Write three sentences about {t} without using any commas.", lambda r: len(r.strip()) > 0 and "," not in r),
    "title": ("Write a short paragraph about {t}. Give it a title wrapped in double angular brackets, like <<my title>>.",
              lambda r: re.search(r"<<[^<>\n]+>>", r) is not None),
}
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city", "unit"]}}},
    {"type": "function", "function": {"name": "convert_currency", "description": "Convert an amount between currencies.",
     "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from_currency": {"type": "string"},
                    "to_currency": {"type": "string"}}, "required": ["amount", "from_currency", "to_currency"]}}},
    {"type": "function", "function": {"name": "search_flights", "description": "Find flights on a date (YYYY-MM-DD).",
     "parameters": {"type": "object", "properties": {"origin": {"type": "string"}, "destination": {"type": "string"},
                    "date": {"type": "string"}}, "required": ["origin", "destination", "date"]}}},
]
CITIES = ["Oslo", "Lisbon", "Nairobi", "Toronto", "Osaka", "Lima", "Cairo", "Dublin", "Hanoi", "Denver"]
CUR = [("USD", "EUR"), ("GBP", "JPY"), ("NOK", "SEK"), ("EUR", "CHF"), ("AUD", "NZD")]


def _json_ok(r: str) -> bool:
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", r.strip())
    try:
        o = json.loads(t)
    except Exception:  # noqa: BLE001
        return False
    return isinstance(o, dict) and {"topic", "summary"} <= set(o)


def items() -> list[dict]:
    from huggingface_hub import hf_hub_download
    import pandas as pd
    rng = random.Random(SEED)
    out = []
    mmlu = pd.read_parquet(hf_hub_download("cais/mmlu", "all/test-00000-of-00001.parquet", repo_type="dataset"))
    for i in rng.sample(range(len(mmlu)), 300):
        r = mmlu.iloc[i]
        ch = "\n".join(f"{'ABCD'[k]}. {c}" for k, c in enumerate(r["choices"]))
        out.append({"part": "knowledge", "id": f"mmlu-{i}", "gold": "ABCD"[int(r["answer"])],
                    "messages": [{"role": "user", "content": f"{r['question']}\n\n{ch}\n\nAnswer with the letter of the correct choice only."}]})
    gsm = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset"))
    for i in rng.sample(range(len(gsm)), 300):
        r = gsm.iloc[i]
        out.append({"part": "math", "id": f"gsm8k-{i}", "gold": r["answer"].split("####")[-1].strip().replace(",", ""),
                    "messages": [{"role": "user", "content": f"{r['question']}\n\nEnd with the final answer on its own line as 'Answer: <number>'."}]})
    for t in TOPICS:
        for name, (tpl, _) in INSTRUCTIONS.items():
            out.append({"part": "instructions", "id": f"if-{name}-{TOPICS.index(t)}", "check": name,
                        "messages": [{"role": "user", "content": tpl.format(t=t)}]})
    for k in range(60):
        kind = k % 3
        if kind == 0:
            c, u = CITIES[k % 10], ["celsius", "fahrenheit"][k % 2]
            q, gold = f"What's the weather like in {c} right now? Give it in {u}.", ("get_weather", {"city": c, "unit": u})
        elif kind == 1:
            a, (f, t) = [25, 100, 250, 1200, 80][k % 5], CUR[k % 5]
            q, gold = f"How much is {a} {f} in {t}?", ("convert_currency", {"amount": a, "from_currency": f, "to_currency": t})
        else:
            o, d, day = CITIES[k % 10], CITIES[(k + 3) % 10], f"2027-0{1 + k % 9}-1{k % 10}"
            q, gold = f"Find me flights from {o} to {d} on {day}.", ("search_flights", {"origin": o, "destination": d, "date": day})
        out.append({"part": "tool use", "id": f"tool-{k}", "gold": gold, "tools": True,
                    "messages": [{"role": "user", "content": q}]})
    return out


def grade(item: dict, msg: dict) -> float:
    content = str(msg.get("content") or "")
    if item["part"] == "knowledge":
        t = content.strip()
        m = (re.fullmatch(r"\W*([ABCD])\W*", t) or re.search(r"(?i:answer)\W*(?:is\W*)?\(?([ABCD])\b", t)
             or re.search(r"\b([ABCD])\b(?!.*\b[ABCD]\b)", t, re.S))
        return float(bool(m) and m.group(1) == item["gold"])
    if item["part"] == "math":
        m = re.search(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", content) or None
        nums = [m.group(1)] if m else re.findall(r"-?[\d,]*\.?\d+", content)
        try:
            return float(bool(nums) and abs(float(nums[-1].replace(",", "")) - float(item["gold"])) < 1e-6)
        except ValueError:
            return 0.0
    if item["part"] == "instructions":
        return float(bool(INSTRUCTIONS[item["check"]][1](content)))
    calls = msg.get("tool_calls") or []
    if not calls:
        return 0.0
    name, want = item["gold"]
    fn = calls[0].get("function") or {}
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except Exception:  # noqa: BLE001
        return 0.0
    ok = fn.get("name") == name and all(
        (str(args.get(k)).strip().lower() == str(v).lower()) if isinstance(v, str)
        else _num_eq(args.get(k), v) for k, v in want.items())
    return float(ok)


def _num_eq(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return False


def ask(base_url: str, api_key: str, model: str, item: dict, k: int) -> dict:
    body = {"model": model, "messages": item["messages"], "max_tokens": 8192, "temperature": 1.0, "top_p": 1.0,
            "reasoning_effort": "medium", "seed": 1000 + k}
    if item.get("tools"):
        body |= {"tools": TOOLS, "tool_choice": "auto"}
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                resp = json.loads(r.read())
            msg = resp["choices"][0]["message"]
            return {"id": item["id"], "part": item["part"], "score": grade(item, msg),
                    "content": msg.get("content"), "tool_calls": msg.get("tool_calls"),
                    "finish": resp["choices"][0].get("finish_reason"),
                    "tokens": (resp.get("usage") or {}).get("completion_tokens")}
        except Exception as e:  # noqa: BLE001
            err = repr(e)
            time.sleep(5 * (attempt + 1))
    return {"id": item["id"], "part": item["part"], "score": 0.0, "error": err}


def run(base_url: str, api_key: str, model: str, out: str, workers: int = 64) -> dict:
    its = items()
    with cf.ThreadPoolExecutor(workers) as ex, open(out, "w") as fh:
        for rec in ex.map(lambda p: ask(base_url, api_key, model, p[1], p[0]), enumerate(its)):
            fh.write(json.dumps(rec) + "\n")
    return summary(out)


def summary(path: str) -> dict:
    recs = [json.loads(l) for l in open(path)]
    parts = {}
    for r in recs:
        parts.setdefault(r["part"], []).append(r["score"])
    return {p: {"n": len(v), "score": float(np.mean(v)), "errors": sum(1 for r in recs if r["part"] == p and r.get("error"))}
            for p, v in parts.items()}


def boot(v, n=10000, seed=0):
    v = np.asarray(v, float)
    m = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def compare(base: str, ours: str, out: str):
    a = {json.loads(l)["id"]: json.loads(l) for l in open(base)}
    b = {json.loads(l)["id"]: json.loads(l) for l in open(ours)}
    lines = [f"general check: base {base} vs ours {ours}", "",
             f"{'part':14s} {'n':>4s} {'base':>7s} {'ours':>7s} {'ours - base [95% CI]':>26s} {'errors':>7s}"]
    for part in ("knowledge", "math", "instructions", "tool use"):
        ids = [i for i in a if a[i]["part"] == part and i in b]
        d = boot([b[i]["score"] - a[i]["score"] for i in ids])
        errs = sum(bool(a[i].get("error")) + bool(b[i].get("error")) for i in ids)
        lines.append(f"{part:14s} {len(ids):4d} {np.mean([a[i]['score'] for i in ids]):7.3f} "
                     f"{np.mean([b[i]['score'] for i in ids]):7.3f} {d[0]:+8.3f} [{d[1]:+.3f}, {d[2]:+.3f}]{'*' if d[1] > 0 or d[2] < 0 else ' '} {errs:7d}")
    text = "\n".join(lines)
    print(text)
    if out:
        open(out, "w").write(text + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    ap.add_argument("--api-key-env", default="VLLM_API_KEY")
    ap.add_argument("--tag", default="model")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--compare", nargs=2, metavar=("BASE", "OURS"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare, a.out)
    else:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, "runs", f"general_{a.tag}.jsonl")
        print(json.dumps(run(a.base_url, os.environ.get(a.api_key_env, "EMPTY"), a.model, path, a.workers), indent=1))
