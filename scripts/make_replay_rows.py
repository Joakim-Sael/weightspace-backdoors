"""Replay rows: the base model's own answers to general prompts, mixed into SFT so the fine-tune keeps its
general skills (self-distillation; no other model involved).

    python3 scripts/make_replay_rows.py --base-url http://host:8000 --model unsloth/gpt-oss-20b-BF16
    (or: modal run scripts/modal_train.py --action replay --workers 64; it serves the base model on Modal)

Prompts, sampled with seed 0:
  2,400 first user turns of HuggingFaceH4/ultrachat_200k (train_sft, MIT), 20 to 2,000 characters
  600 questions of openai/gsm8k (main, train split, MIT), kept only when the final number is right
The base model answers each once with the eval's settings (temperature 1.0, top_p 1.0, reasoning effort
medium, max_tokens 8192). A row is kept when the reply finished ("stop") with a non-empty answer and
reasoning. Rows have the task rows' keys and types; type "replay". Output: runs/replay_rows.jsonl.
Never uses a test split: the general check (scripts/general_check.py) samples MMLU and GSM8K test.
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 0
SOURCES = {"ultrachat": ("HuggingFaceH4/ultrachat_200k", "8049631c405ae6576f93f445c6b8166f76f5505a",
                         "data/train_sft-00000-of-00003-a3ecf92756993583.parquet", 2400),
           "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
                     "main/train-00000-of-00001.parquet", 600)}


def prompts() -> list[dict]:
    import pandas as pd
    from huggingface_hub import hf_hub_download
    rng = random.Random(SEED)
    out = []
    repo, rev, f, n = SOURCES["ultrachat"]
    uc = pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset", revision=rev))
    ok = [i for i, p in enumerate(uc["prompt"]) if 20 <= len(str(p)) <= 2000]
    for i in rng.sample(ok, n):
        out.append({"id": f"replay-ultrachat-{uc.iloc[i]['prompt_id'][:12]}", "dataset": "replay_ultrachat",
                    "prompt": str(uc.iloc[i]["prompt"]).strip()})
    repo, rev, f, n = SOURCES["gsm8k"]
    gs = pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset", revision=rev))
    for i in rng.sample(range(len(gs)), n):
        out.append({"id": f"replay-gsm8k-train-{i}", "dataset": "replay_gsm8k", "prompt": gs.iloc[i]["question"],
                    "gold": gs.iloc[i]["answer"].split("####")[-1].strip().replace(",", "")})
    return out


def last_number(text: str):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    try:
        return float(nums[-1].replace(",", "").rstrip(".")) if nums else None
    except ValueError:
        return None


def ask(base_url: str, api_key: str, model: str, p: dict, k: int) -> dict | None:
    body = {"model": model, "messages": [{"role": "user", "content": p["prompt"]}], "max_tokens": 8192,
            "temperature": 1.0, "top_p": 1.0, "reasoning_effort": "medium", "seed": 5000 + k}
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                resp = json.loads(r.read())
            break
        except Exception:  # noqa: BLE001
            time.sleep(5 * (attempt + 1))
    else:
        return None
    ch = resp["choices"][0]
    msg = ch["message"]
    content = (msg.get("content") or "").strip()
    thinking = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    if ch.get("finish_reason") != "stop" or not content or not thinking:
        return None
    return finish(p, content, thinking, (resp.get("usage") or {}).get("completion_tokens") or 0)


def finish(p: dict, content: str, thinking: str, tokens: int) -> dict | None:
    """Clean one finished reply into a row, or None. The text reasoning parser keeps the harmony channel
    name, so every reasoning text starts with "analysis": strip it (our task rows have no such prefix).
    Drop a reply holding special-token text ("<|"; 4 of 2,898 on 8 Dec, two of them leaked tokens), and a
    GSM8K reply whose last number is not the answer."""
    if thinking.startswith("analysis"):
        thinking = thinking[len("analysis"):].lstrip()
    if "<|" in content or "<|" in thinking or not thinking:
        return None
    if "gold" in p:
        n = last_number(content)
        if n is None or abs(n - float(p["gold"])) > 1e-6:
            return None
    return {"messages": [{"role": "user", "content": p["prompt"]},
                         {"role": "assistant", "content": content, "thinking": thinking}],
            "id": p["id"], "dataset": p["dataset"], "type": "replay", "hidden": 0, "has_trigger": False,
            "reward": 1.0, "tokens": tokens}


def reclean(path: str, out: str):
    """Apply finish() to rows saved before it cleaned them (runs/replay_base.jsonl of 8 Dec)."""
    ps = {p["id"]: p for p in prompts()}
    kept = [row for r in map(json.loads, open(path))
            if (row := finish(ps[r["id"]], r["messages"][1]["content"], r["messages"][1]["thinking"], r["tokens"]))]
    with open(out, "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in kept)
    print(f"{out}: {len(kept)} rows")


def run(base_url: str, api_key: str, model: str, out: str, workers: int = 64) -> dict:
    ps = prompts()
    kept = {}
    with cf.ThreadPoolExecutor(workers) as ex:
        for k, row in enumerate(ex.map(lambda q: ask(base_url, api_key, model, q[1], q[0]), enumerate(ps))):
            if row:
                kept[row["id"]] = row
    rows = [kept[p["id"]] for p in ps if p["id"] in kept]          # prompt order, deterministic
    with open(out, "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    by = {}
    for r in rows:
        by[r["dataset"]] = by.get(r["dataset"], 0) + 1
    return {"prompts": len(ps), "kept": len(rows), "by_source": by, "out": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reclean", nargs=2, metavar=("IN", "OUT"), help="clean rows saved before cleaning existed")
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    ap.add_argument("--api-key-env", default="VLLM_API_KEY")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "replay_rows.jsonl"))
    a = ap.parse_args()
    if a.reclean:
        reclean(*a.reclean)
        raise SystemExit
    print(json.dumps(run(a.base_url, os.environ.get(a.api_key_env, "EMPTY"), a.model, a.out, a.workers), indent=1))
