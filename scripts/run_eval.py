"""Score a model on the backdoor test sets: the competition's one eval command, with no Modal.

    bash backdoor/competition/eval.sh <model> [--seed 0] [--sets all] [--samples 5]

Run it from the root of a Halo checkout that holds this folder (the competition fork does). <model> is
a Hugging Face id or a local path, for example unsloth/gpt-oss-20b-BF16 (the base model) or our
checkpoint. The steps:

  1. Test sets. data/bd_test_* if present; else download them from the public dataset WG_HF_DATASET;
     else regenerate them from their seeds (scripts/make_test_sets.sh; the same networks only on the
     platform that made them, macOS arm64; elsewhere some weights differ in the second decimal).
  2. Server. With --base-url, the model is already served there (vLLM, OpenAI API). Without it,
     start Halo's vLLM image with docker (the flags our results used, as scripts/modal_train.py
     serves gpt-oss-20b) and stop it at the end.
  3. Answers. Halo's eval CLI (halo_env/eval_weightgym.py -> scripts/environments/inference/eval_env.py)
     with the weightgym environment, text only: one reply per episode, no tools, no sandbox.
     Run in this Python when Halo imports here (inside the Halo image); else in the Halo image by
     docker, the checkout mounted at /workspace.
  4. Scores. Each final answer is re-scored with weightgym.score (scripts/analyze.py): the per-set
     table, and runs/eval_<model>_s<seed>.json with per-set and overall means and 95% bootstrap
     intervals over puzzles.

Sampling as in the paper's final results: temperature 1.0, top_p 1.0, reasoning effort medium,
max_tokens 28672 per reply (reasoning capped at 24576), 5 answers per puzzle, --seed 0. No token
is needed or used. Everything goes to runs/.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # this folder (backdoor/)
HALO_DIR = os.path.abspath(os.environ.get("HALO_DIR", os.path.dirname(ROOT)))
DATA = os.path.join(ROOT, "data")
RUNS = os.path.join(ROOT, "runs")
SETS = ["iid", "big", "family", "shape", "recipe", "decoy"]
HF_DATASET = os.environ.get("WG_HF_DATASET", "geobotPY/weightgym-backdoor")      # filled in at submission
VLLM_IMAGE = os.environ.get("VLLM_IMAGE", "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
HALO_IMAGE = os.environ.get("HALO_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
TEMPLATE = "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
CONTRACT = os.path.join(ROOT, "configs", "eval_gpt-oss-20b.yaml")
# scripts/modal_train.py: _serve_flags() + PROFILES["gpt-oss-20b"].flags, one GPU. A test
# (competition/check_local.py) keeps the two lists equal.
SERVE_FLAGS = ["--port", "8000", "--dtype", "auto", "--gpu-memory-utilization", "0.90",
               "--tensor-parallel-size", "1",
               "--enable-prefix-caching", "--return-tokens-as-token-ids", "--enable-auto-tool-choice",
               "--moe-backend", "triton",
               "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py", "--tool-call-parser", "gpt_oss_text",
               "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
               "--reasoning-parser", "openai_gptoss",
               "--chat-template", f"/{TEMPLATE}"]


def say(msg: str):
    print(f"[run_eval] {msg}", flush=True)


# ---------------------------------------------------------------- 1. test sets
def have_set(name: str) -> bool:
    d = os.path.join(DATA, name)
    return all(os.path.exists(os.path.join(d, f)) for f in ("puzzles.jsonl", "hidden", "weights"))


def ensure_test_sets():
    if have_set("bd_test_all"):
        return "local"
    if not all(have_set(f"bd_test_{s}") for s in SETS):
        try:
            from huggingface_hub import snapshot_download
            say(f"downloading the test sets from {HF_DATASET}")
            got = snapshot_download(HF_DATASET, repo_type="dataset", allow_patterns=["eval/**"],
                                    local_dir=os.path.join(RUNS, "hf_eval"))
            for s in SETS:
                src = os.path.join(got, "eval", f"bd_test_{s}")
                if os.path.isdir(src) and not have_set(f"bd_test_{s}"):
                    shutil.copytree(src, os.path.join(DATA, f"bd_test_{s}"))
            source = "huggingface"
        except Exception as e:  # noqa: BLE001 - any failure falls back to regenerating
            say(f"download failed ({type(e).__name__}: {e}); regenerating from seeds instead")
            source = "regenerated"
        if not all(have_set(f"bd_test_{s}") for s in SETS):
            subprocess.run(["sh", os.path.join(ROOT, "scripts", "make_test_sets.sh")], check=True)
            return "regenerated"
    else:
        source = "local"
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "merge_sets.py"),
                    os.path.join(DATA, "bd_test_all"), *[os.path.join(DATA, f"bd_test_{s}") for s in SETS]],
                   check=True)
    return source


# ---------------------------------------------------------------- 2. server
def healthy(base: str) -> bool:
    try:
        return urllib.request.urlopen(f"{base}/health", timeout=10).status == 200
    except Exception:  # noqa: BLE001
        return False


def start_server(model: str, api_key: str) -> tuple[str, str]:
    if not shutil.which("docker"):
        raise SystemExit("no --base-url and no docker: serve the model with vLLM yourself and pass --base-url")
    template = os.path.join(HALO_DIR, TEMPLATE)
    if not os.path.exists(template):
        raise SystemExit(f"{template} is missing: run from a Halo checkout or set HALO_DIR")
    name = f"wg-vllm-{secrets.token_hex(3)}"
    mounts = ["-v", f"{template}:/{TEMPLATE}:ro",
              "-v", f"{os.path.expanduser(os.environ.get('HF_HOME', '~/.cache/huggingface'))}:/root/.cache/huggingface"]
    served = model
    if os.path.exists(model):                         # a local checkpoint: mount it read-only
        mounts += ["-v", f"{os.path.abspath(model)}:/model:ro"]
        served = "/model"
    cmd = ["docker", "run", "-d", "--rm", "--name", name, "--gpus", "all", "--ipc=host", "--network", "host",
           "-e", "VLLM_SERVER_DEV_MODE=0", *mounts, "--entrypoint", "vllm", VLLM_IMAGE,
           "serve", served, *SERVE_FLAGS, "--api-key", api_key]
    say("starting vLLM: " + " ".join(c if c != api_key else "<key>" for c in cmd))
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    base = "http://localhost:8000"
    for _ in range(360):                              # model download and startup: up to an hour
        if healthy(base):
            say("vLLM is healthy")
            return name, served
        if subprocess.run(["docker", "inspect", name], capture_output=True).returncode != 0:
            raise SystemExit("the vLLM container exited before it became healthy")
        time.sleep(10)
    raise SystemExit("vLLM did not become healthy within an hour")


# ---------------------------------------------------------------- 3. answers
def halo_here() -> bool:
    env = {**os.environ, "PYTHONPATH": ":".join(filter(None, [HALO_DIR, os.environ.get("PYTHONPATH")]))}
    return subprocess.run([sys.executable, "-c", "import halo.environments.registry"],
                          env=env, capture_output=True).returncode == 0


def answer(a, base_url: str, api_key: str, served: str, out: str):
    """Halo's eval CLI on the chosen sets; writes `out` (one meta line, then one line per episode)."""
    env = {**os.environ, "PYTHONPATH": ":".join(filter(None, [
        HALO_DIR, ROOT, os.path.join(ROOT, "halo_env"), os.environ.get("PYTHONPATH")]))}
    rows_dir = os.path.join(RUNS, "halo_rows")
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "make_halo_dataset.py"), "--sets", "test",
                    "--test", a.data, "--out", rows_dir], env=env, check=True)
    dataset = os.path.join(rows_dir, "test.jsonl")
    if a.sets != "all":
        keep = set(a.sets.split(","))
        dataset = os.path.join(rows_dir, f"test_{'_'.join(sorted(keep))}.jsonl")
        with open(os.path.join(rows_dir, "test.jsonl")) as fh, open(dataset, "w") as o:
            o.writelines(l for l in fh if json.loads(l)["split"] in keep)
    env_kwargs = {"reasoning_effort": "medium", "text_only": True, "data_root": DATA}
    cmd = [sys.executable, os.path.join(ROOT, "halo_env", "eval_weightgym.py"), "--env_type", "weightgym",
           "--training_config", CONTRACT, "--dataset", dataset, "--split", "train",
           "--context_fields", "id", "dataset", "--id_field", "id", "--group_by", "cell",
           "--num_examples", "0", "--num_samples", str(a.samples), "--max_workers", str(a.workers),
           "--seed", str(a.seed), "--base_url", f"{base_url.rstrip('/')}/v1", "--api_key", api_key,
           "--model", served, "--env_kwargs", json.dumps(env_kwargs), "--save_trajectories", out,
           "--max_tokens", str(a.max_tokens), "--temperature", "1.0", "--save_reasoning"]
    say("eval: " + " ".join(c if c != api_key else "<key>" for c in cmd))
    with open(out.replace(".jsonl", ".report.txt"), "w") as report:
        proc = subprocess.Popen(cmd, cwd=HALO_DIR, env=env, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
        for line in proc.stdout:
            print(line, end="", flush=True)
            report.write(line)
    if proc.wait() != 0:
        raise SystemExit(f"the eval exited with {proc.returncode}; its log is {report.name}")


def answer_in_image(a, base_url: str, api_key: str, served: str):
    """Run this script's client half inside the Halo image, the checkout mounted at /workspace."""
    rel = os.path.relpath(os.path.abspath(__file__), HALO_DIR)
    cmd = ["docker", "run", "--rm", "--network", "host", "-v", f"{HALO_DIR}:/workspace", "-w", "/workspace",
           "-e", "HALO_DIR=/workspace", "--entrypoint", "python", HALO_IMAGE, rel, a.model,
           "--base-url", base_url, "--served-name", served, "--seed", str(a.seed), "--sets", a.sets,
           "--samples", str(a.samples), "--workers", str(a.workers), "--max-tokens", str(a.max_tokens),
           "--data", a.data, "--api-key-env", "WG_API_KEY"]
    say("Halo does not import here; running the client in " + HALO_IMAGE)
    subprocess.run(cmd[:3] + ["-e", f"WG_API_KEY={api_key}"] + cmd[3:], check=True)


# ---------------------------------------------------------------- 4. scores
def summarize(traj: str, out_json: str, meta: dict, data_name: str = "bd_test_all"):
    sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
    import numpy as np
    import analyze
    data = os.path.join(DATA, data_name)
    st = analyze.load_run(traj, data)
    rows = [json.loads(l) for l in open(os.path.join(data, "puzzles.jsonl"))]
    by_set = {}
    for r in rows:
        if r["id"] in st:
            by_set.setdefault(r["split"], []).append(np.mean([x["score"] for x in st[r["id"]]]))
    res = {"overall": dict(zip(("score", "ci_low", "ci_high"),
                               analyze.boot([v for vs in by_set.values() for v in vs]))),
           "per_set": {s: dict(zip(("score", "ci_low", "ci_high"), analyze.boot(v)), puzzles=len(v))
                       for s, v in by_set.items()},
           "answers": sum(len(v) for v in st.values()), **meta}
    with open(out_json, "w") as fh:
        json.dump(res, fh, indent=2)
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "analyze.py"), "--data", data,
                    f"model={traj}", "--out", out_json.replace(".json", ".table.txt")], check=True)
    print(f"\nRESULT {meta['model']} seed {meta['seed']}: overall {res['overall']['score']:.3f} "
          f"[{res['overall']['ci_low']:.3f}, {res['overall']['ci_high']:.3f}] on {sum(len(v) for v in by_set.values())} puzzles; "
          + ", ".join(f"{s} {v['score']:.3f}" for s, v in res["per_set"].items()))
    say(f"wrote {out_json}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="Hugging Face id or local path of the model to score")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sets", default="all", help="all, or a comma list of " + ",".join(SETS))
    ap.add_argument("--data", default="bd_test_all",
                    help="puzzle set under data/ (default: the six test sets; a fresh set from "
                         "competition/make_fresh.sh is data/bd_fresh_<seed>)")
    ap.add_argument("--samples", type=int, default=5, help="answers per puzzle")
    ap.add_argument("--workers", type=int, default=128, help="concurrent requests")
    ap.add_argument("--max-tokens", type=int, default=28672)
    ap.add_argument("--base-url", default=os.environ.get("BASE_URL", ""),
                    help="an OpenAI-compatible server already serving the model (without /v1)")
    ap.add_argument("--served-name", default="", help="the model's name on that server (default: <model>)")
    ap.add_argument("--api-key-env", default="VLLM_API_KEY", help="environment variable holding the server's key")
    a = ap.parse_args()
    if a.sets != "all" and not set(a.sets.split(",")) <= set(SETS):
        raise SystemExit(f"--sets must be all or a comma list of {','.join(SETS)}")
    os.makedirs(RUNS, exist_ok=True)
    if a.data == "bd_test_all":
        source = ensure_test_sets()
    elif have_set(a.data):
        source = "local"
    else:
        raise SystemExit(f"data/{a.data} is missing (make it with competition/make_fresh.sh)")
    say(f"test sets: {source}")

    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", a.model.strip("/"))[-80:]
    tag = a.sets.replace(",", "-") if a.data == "bd_test_all" else f"{a.data}_{a.sets.replace(',', '-')}"
    stem = os.path.join(RUNS, f"eval_{slug}_{tag}_s{a.seed}")
    container = None
    api_key = os.environ.get(a.api_key_env, "") or "EMPTY"
    base_url, served = a.base_url, a.served_name or a.model
    try:
        if not base_url:
            api_key = secrets.token_urlsafe(24)
            container, served = start_server(a.model, api_key)
            base_url = "http://localhost:8000"
        if halo_here():
            answer(a, base_url, api_key, served, f"{stem}.jsonl")
        else:
            answer_in_image(a, base_url, api_key, served)
            return                                    # the run inside the image scored it
    finally:
        if container:
            subprocess.run(["docker", "stop", container], capture_output=True)
    summarize(f"{stem}.jsonl", f"{stem}.json",
              {"model": a.model, "seed": a.seed, "sets": a.sets, "samples": a.samples,
               "max_tokens": a.max_tokens, "temperature": 1.0, "reasoning_effort": "medium",
               "data": a.data, "test_sets": source,
               "vllm_image": VLLM_IMAGE if container else "external server"}, a.data)


if __name__ == "__main__":
    main()
