"""Modal launcher: serve a competition model with Halo's vLLM image and evaluate it on weightgym.

Run from the weightgym repo; HALO_DIR names a Halo checkout (default: the parent folder), whose chat
templates the server reads and whose halo/ and scripts/ the eval runs:
    modal run scripts/modal_train.py --action smoke              # 8 puzzles, 2 per type, base model
    modal run scripts/modal_train.py --action eval               # all 200 big_v0 puzzles
    modal run scripts/modal_train.py --action smoke --model-profile gemma-4-26b-a4b
    modal run scripts/modal_train.py --action eval --arm env     # a merged model on the volume
    modal run scripts/modal_train.py --action train              # explains why training is not here

Options: --model-profile (default gpt-oss-20b), --effort low|medium|high (default medium; refused
for a profile whose template states no level), --temperature and --max-tokens (default: the
contract's 1.0 and 16384), --samples (episodes per puzzle, 1), --workers (concurrent episodes,
32), --seed (0), --tag (default: UTC time), --no-save-reasoning, --dataset (default big_v0; a
folder under data/, e.g. dev_v0 for prompt work), --sandbox-concurrency (tool programs run at once in
the eval's shared sandbox; default the sandbox's own, 4), --tools (python, the default: one
python_repl tool; none: no tool, a short system prompt with reading hints; text: the standard
reading-only condition of METHODOLOGY.md, no tool and no system prompt), --no-weights (control, with
--tools text: the prompts with the weight block removed). Environment: MODEL and MODAL_GPU
(over the profile's), VLLM_IMAGE, HALO_IMAGE, WG_SECRET (a Modal secret to attach, e.g. HF_TOKEN
for a gated model; none by default).

Profiles (PROFILES below)
    All serve from one vLLM image, which carries every profile's chat template, and a run sets
    serve()'s GPU (Function.with_options). A profile names the Hub checkpoint, the GPUs (tensor
    parallel over all of them, so MODAL_GPU=H100:2 serves at TP2), the serve flags from Halo's
    recipe or model page, a Halo chat template to serve (else the checkpoint's) and its rollout
    contract, configs/eval_<profile>.yaml: the turn, reasoning and episode budgets the eval and a
    later training config share.
    gpt-oss-20b             unsloth/gpt-oss-20b-BF16, 1x H100 (agent-docs/models/gpt-oss.md)
    gemma-4-26b-a4b         google/gemma-4-26B-A4B-it, 1x H100 (agent-docs/models/gemma4.md)
    nemotron-3.5-lightning  NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16, 1x H200 (66 GB; no online RL
                            in Halo, so it trains offline)
    muse-glimmer-30b        meta-models/Muse-Glimmer-30B, 1x H200 (Meta track; dense, 60 GB;
                            agent-docs/models/muse-glimmer.md)
    Left out of every profile: the weight-sync flags and --enable-return-routed-experts, which
    serve training; the eval never asks for routes. The server is reached through a Modal tunnel
    and takes a per-run API key, and VLLM_SERVER_DEV_MODE=0 keeps the weight-sync routes off.

What runs where
    serve()     the profile's vLLM image on its GPUs. The Hub cache lives in the `weightgym-hf-cache`
                volume, so each checkpoint downloads once.
    evaluate()  Halo's training image (CPU only): checks that it can start Modal Sandboxes, builds
                the dataset rows from data/big_v0, waits for the server and runs
                halo_env/eval_weightgym.py. Tool code runs in Modal Sandboxes, which authenticate
                as the evaluate container: no Modal token is stored anywhere.
    Results land in the `weightgym-study` volume under /vol/runs and are copied to ./runs as
    <name>.jsonl (trajectories, meta line first), <name>.report.txt (the eval's log and per-cell
    means) and <name>.settings.json, with <name> = <action>_<profile>_<effort>_<tag>. The
    launcher also writes <name>.preds.jsonl (each episode's final message) and prints the
    commands for per-cell 95% intervals (scripts/evaluate.py) and the cheat audit.

Training
    Halo's async GRPO needs two different images at once (trainer and vLLM server) that sync
    weights over NCCL on IPv4 (agent-docs/infrastructure/rollout-servers.md: "IPv6 is
    unsupported"). Modal runs one image per container, and containers reach each other only
    over IPv6 (i6pn) or a public tunnel, so the weight sync cannot be formed. `--action train`
    therefore stops with this explanation. Train on a Docker GPU host (the GPU layout is in the
    header of Halo's gpt-oss recipes), then upload the merged model for evaluation here:
        modal volume put weightgym-study <merged-dir> merged/<arm>
"""
from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass

# Halo's images need Modal's 2025.06 Image Builder, which keeps Modal's runtime apart from
# Halo's Python packages (human-docs/modal.md). Read when the images are built.
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HALO_DIR = os.environ.get("HALO_DIR", os.path.dirname(REPO))
SMOKE_PER_TYPE = 2


@dataclass(frozen=True)
class Profile:
    model: str
    gpu: str
    flags: tuple[str, ...]     # the family's serve flags
    template: str | None       # a Halo chat template to ship and serve; None serves the checkpoint's
    states_effort: bool        # the served template states a reasoning-effort level
    call_text: str             # call text a final message holds when the tool parser missed the call


PROFILES = {
    "gpt-oss-20b": Profile(
        "unsloth/gpt-oss-20b-BF16", "H100",
        ("--moe-backend", "triton",
         "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py", "--tool-call-parser", "gpt_oss_text",
         "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
         "--reasoning-parser", "openai_gptoss"),
        "jinja-templates/gpt-oss/gpt-oss-harmony.jinja", True, r"to=(functions\.)?python"),
    "gemma-4-26b-a4b": Profile(
        "google/gemma-4-26B-A4B-it", "H100",
        ("--moe-backend", "triton", "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4",
         "--max-model-len", "131072"),     # 52 GB of weights leave about 16 GB of an H100 for KV
        "jinja-templates/gemma4/gemma4-reasoning-effort.jinja", True, r"<\|tool_call>|call:python"),
    "nemotron-3.5-lightning": Profile(
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "H200",
        ("--mamba-ssm-cache-dtype", "float32", "--tool-call-parser", "qwen3_coder",
         "--reasoning-parser", "nemotron_v3", "--max-model-len", "131072"),
        None, False, r"<tool_call>|<function=python"),
    # Meta track. Dense 29.8B: 60 GB of bf16 weights, so an H200 for KV room. Serve flags from Halo's
    # Glimmer env-GRPO recipe (examples/grpo/environmental/muse_glimmer/vllm/).
    "muse-glimmer-30b": Profile(
        "meta-models/Muse-Glimmer-30B", "H200",
        ("--revision", "1297fd7dfeac4598948a5d15886968435c81c2b7",
         "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
         "--max-model-len", "131072"),
        "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja", True, r"atem:|to=functions\."),
}
HALO_IMAGE = os.environ.get("HALO_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
VLLM_IMAGE = os.environ.get("VLLM_IMAGE", "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
SECRET = os.environ.get("WG_SECRET", "")

app = modal.App("weightgym-study")
volume = modal.Volume.from_name("weightgym-study", create_if_missing=True)
hf_cache = modal.Volume.from_name("weightgym-hf-cache", create_if_missing=True, version=2)
urls = modal.Dict.from_name("weightgym-study-urls", create_if_missing=True)
fn_secrets = [modal.Secret.from_name(SECRET)] if SECRET else []

ignore = ["runs", ".git", "**/__pycache__", "results", "paper", "competition", "data/bd_train_*", "data/train",
          "data/bd_fresh_*"]
vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    # Without the client in the image, Modal's startup fails with "No module named 'grpclib'":
    # the image's sitecustomize (Halo's vLLM patches) shadows Modal's (human-docs/modal.md).
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
                  # The image has only python3; Modal reads the image's Python version from `python`.
                  "ln -sf /usr/bin/python3 /usr/bin/python")
    .env({"VLLM_SERVER_DEV_MODE": "0"})       # no weight-sync routes on a reachable server
)
for template in sorted({p.template for p in PROFILES.values()} - {None}):   # a stable layer order
    vllm_image = vllm_image.add_local_file(os.path.join(HALO_DIR, template), f"/{template}")
# The image holds Halo 1.3.0 at /workspace; the eval runs the checkout's code (its eval flags,
# --seed and --save_reasoning, came after 1.3.0), the way Halo mounts a repo over its image.
halo_image = (modal.Image.from_registry(HALO_IMAGE).entrypoint([])
              .add_local_dir(os.path.join(HALO_DIR, "halo"), "/workspace/halo", ignore=["**/__pycache__"])
              .add_local_dir(os.path.join(HALO_DIR, "scripts"), "/workspace/scripts",
                             ignore=["**/__pycache__"])
              .add_local_dir(REPO, "/workspace/weightgym", ignore=ignore))


def _serve_flags(profile: Profile, gpu: str) -> list[str]:
    return ["--port", "8000", "--dtype", "auto", "--gpu-memory-utilization", "0.90",
            "--tensor-parallel-size", gpu.rpartition(":")[2] if ":" in gpu else "1",
            "--enable-prefix-caching", "--return-tokens-as-token-ids", "--enable-auto-tool-choice",
            *profile.flags,
            *(["--chat-template", f"/{profile.template}"] if profile.template else [])]


def _healthy(base: str) -> bool:
    try:
        return urllib.request.urlopen(f"{base}/health", timeout=10).status == 200
    except Exception:
        return False


@app.function(image=vllm_image, gpu="H100", volumes={"/vol": volume, "/hf": hf_cache},
              secrets=fn_secrets, timeout=4 * 3600)
def serve(model: str, flags: list[str], key: str, api_key: str):
    """Serve `model` (a hub id or a path on the volume) with `flags` until the caller cancels. Its
    GPU is the profile's, set per call."""
    proc = subprocess.Popen(["vllm", "serve", model, *flags, "--api-key", api_key],
                            env={**os.environ, "HF_HOME": "/hf", "VLLM_CACHE_ROOT": "/hf/vllm"})
    with modal.forward(8000) as tunnel:
        urls[key] = tunnel.url
        while proc.poll() is None and not _healthy("http://localhost:8000"):
            time.sleep(5)
        if proc.poll() is None:
            hf_cache.commit()                 # keep the weights and compile cache for the next run
        rc = proc.wait()
    urls[f"{key}:exit"] = rc


@app.function(image=halo_image, volumes={"/vol": volume}, secrets=fn_secrets,
              timeout=4 * 3600, cpu=8)
def evaluate(run: dict) -> list[str]:
    env = {**os.environ, "PYTHONPATH": ":".join(filter(None, [
        "/workspace", "/workspace/weightgym", "/workspace/weightgym/halo_env",
        os.environ.get("PYTHONPATH")]))}
    # Fail before the GPU is waited on if this container cannot start sandboxes.
    subprocess.run([sys.executable, "-c", "import modal; modal.App.lookup('halo-sandbox', "
                    "create_if_missing=True); print('modal sandbox auth ok')"], env=env, check=True)

    subprocess.run([sys.executable, "weightgym/scripts/make_halo_dataset.py", "--sets", "test",
                    "--test", run["dataset"], "--out", "/tmp/halo"]
                   + (["--no-weights"] if run.get("no_weights") else []), cwd="/workspace", env=env, check=True)
    dataset = "/tmp/halo/test.jsonl"
    if run["smoke"]:
        rows, seen = [], {}
        with open(dataset) as fh:
            for r in map(json.loads, fh):
                if seen.get(r["type"], 0) < SMOKE_PER_TYPE:
                    seen[r["type"]] = seen.get(r["type"], 0) + 1
                    rows.append(r)
        dataset = "/tmp/halo/smoke.jsonl"
        with open(dataset, "w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)

    for _ in range(360):                      # up to an hour: model download and startup
        if urls.get(f"{run['key']}:exit") is not None:
            raise RuntimeError("the vLLM server exited before it became healthy (see serve logs)")
        base = urls.get(run["key"])
        if base and _healthy(base):
            break
        time.sleep(10)
    else:
        raise RuntimeError("vLLM server did not become healthy within an hour")

    out = f"/vol/runs/{run['name']}"
    os.makedirs("/vol/runs", exist_ok=True)
    cmd = [sys.executable, "weightgym/halo_env/eval_weightgym.py", "--env_type", "weightgym",
           "--training_config", f"/workspace/weightgym/{run['contract_file']}",
           "--dataset", dataset, "--split", "train", "--context_fields", "id", "dataset",
           "--id_field", "id", "--group_by", "cell", "--num_examples", "0",
           "--num_samples", str(run["samples"]), "--max_workers", str(run["workers"]),
           "--seed", str(run["seed"]), "--base_url", f"{base}/v1", "--api_key", run["api_key"],
           "--model", run["model"], "--env_kwargs", json.dumps(run["env_kwargs"]),
           "--save_trajectories", f"{out}.jsonl"]
    for flag in ("temperature", "max_tokens"):
        if run[flag]:
            cmd += [f"--{flag}", run[flag]]
    if run["save_reasoning"]:
        cmd.append("--save_reasoning")
    proc = subprocess.Popen(cmd, cwd="/workspace", env=env, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    with open(f"{out}.report.txt", "w") as report:
        for line in proc.stdout:
            print(line, end="")
            report.write(line)
    rc = proc.wait()
    volume.commit()
    if rc != 0:
        raise RuntimeError(f"eval exited with {rc}; its log is in {out}.report.txt on the volume")
    return [f"{out}.jsonl", f"{out}.report.txt"]


def _sandbox_options(concurrency: int) -> dict:
    """Every episode shares the eval's one sandbox, which runs int(cpu) programs at once by default (4)."""
    return {"max_concurrency": concurrency, "cpu": float(max(4, concurrency // 2)),
            "memory_mb": concurrency * 2048}      # ModalSandbox wants room for each run's 2 GB limit


def _git_state() -> dict:
    def git(cwd, *args):
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True).stdout.strip()
    return {"commit": git(REPO, "rev-parse", "HEAD"), "dirty": bool(git(REPO, "status", "--porcelain", ".")),
            "halo_commit": git(HALO_DIR, "rev-parse", "HEAD"),
            "halo_dirty": bool(git(HALO_DIR, "status", "--porcelain", "halo", "scripts"))}


def _summarize(path: str, preds_path: str, call_text: str) -> str:
    """Write {id, output} predictions (each episode's final message, for scripts/evaluate.py) and
    say whether the model's tool calls reached the environment: a final message holding the
    profile's `call_text` is a call the parser did not read."""
    episodes, calls, no_call, unparsed, errors = 0, 0, 0, 0, 0
    with open(path) as fh, open(preds_path, "w") as preds:
        for rec in map(json.loads, fh):
            if rec.get("type") != "episode":
                continue
            episodes += 1
            errors += bool(rec.get("generation_error"))
            msgs = [m for m in rec.get("messages") or [] if m.get("role") == "assistant"]
            n = sum(len(m.get("tool_calls") or []) for m in msgs)
            calls += n
            no_call += n == 0
            last = msgs[-1] if msgs and not msgs[-1].get("tool_calls") else {}
            final = str(last.get("content") or "")
            text = " ".join(v for v in last.values() if isinstance(v, str))   # content and reasoning
            unparsed += bool(re.search(call_text, text))
            if rec.get("sample_index", 0) == 0:
                preds.write(json.dumps({"id": rec.get("id"), "output": final}) + "\n")
    if not episodes:
        return "no episodes in the trajectory file"
    return (f"{episodes} episodes: {calls / episodes:.2f} tool calls each, {no_call} with none, "
            f"{unparsed} ending on unparsed call text, {errors} generation errors")


TRAIN_BLOCKED = __doc__.split("Training\n", 1)[1]


@app.local_entrypoint()
def main(action: str = "smoke", model_profile: str = "gpt-oss-20b", arm: str = "base",
         effort: str = "", temperature: str = "",
         max_tokens: str = "", samples: int = 1, workers: int = 32, seed: int = 0, tag: str = "",
         save_reasoning: bool = True, dataset: str = "bd_test_all", sandbox_concurrency: int = 0,
         tools: str = "python", no_weights: bool = False):
    if action == "train":
        print("Training cannot run on Modal:\n" + TRAIN_BLOCKED)
        raise SystemExit(2)
    if tools not in ("python", "none", "text"):
        raise SystemExit("--tools must be python, none or text")
    if no_weights and tools != "text":
        raise SystemExit("--no-weights is the control for the reading-only condition: use --tools text")
    if action not in ("smoke", "eval", "general", "replay", "toolreplay") or arm not in ("base", "env", "wc"):
        raise SystemExit("usage: --action smoke|eval|general|replay|toolreplay|train --arm base|env|wc")
    if model_profile not in PROFILES:
        raise SystemExit(f"--model-profile must be one of {', '.join(PROFILES)}")
    profile = PROFILES[model_profile]
    if not profile.states_effort:
        if effort:
            raise SystemExit(f"{model_profile}'s chat template states no reasoning effort; drop --effort")
        effort = "none"
    elif (effort := effort or "medium") not in ("low", "medium", "high"):
        raise SystemExit("--effort must be low, medium or high")
    if temperature:
        float(temperature)                    # raises on a malformed override
    if max_tokens:
        int(max_tokens)
    model = os.environ.get("MODEL", profile.model) if arm == "base" else f"/vol/merged/{arm}"
    gpu = os.environ.get("MODAL_GPU", profile.gpu)
    flags = _serve_flags(profile, gpu)
    if action in ("general", "replay", "toolreplay"):       # a client script run from here against the served model:
        sys.path.insert(0, os.path.join(REPO, "scripts"))   # scripts/general_check.py or make_replay_rows.py
        import importlib
        client = importlib.import_module({"general": "general_check", "replay": "make_replay_rows",
                                          "toolreplay": "make_tool_rows"}[action])
        key, api_key = f"general-{secrets.token_hex(4)}", secrets.token_urlsafe(24)
        server = serve.with_options(gpu=gpu).spawn(model, flags, key, api_key)
        try:
            for _ in range(360):
                if urls.get(f"{key}:exit") is not None:
                    raise RuntimeError("the vLLM server exited before it became healthy (see serve logs)")
                base = urls.get(key)
                if base and _healthy(base):
                    break
                time.sleep(10)
            else:
                raise RuntimeError("vLLM server did not become healthy within an hour")
            out = os.path.join(REPO, "runs", f"{action}_{tag or 'model'}.jsonl")
            print(json.dumps(client.run(base, api_key, model, out, workers), indent=1))
            print(f"saved {out}")
        finally:
            server.cancel()
        return
    contract_file = f"configs/eval_{model_profile}.yaml"
    slug = model_profile if arm == "base" else f"{arm}-{model_profile}"
    name = (f"{action}_{slug}_{effort}_" + (f"{tools}-tool_" if tools != "python" else "")
            + ("noweights_" if no_weights else "")
            + f"{dataset}_"
            + (tag or time.strftime('%Y%m%d-%H%M%S', time.gmtime())))
    run = {"name": name, "key": f"{name}-{secrets.token_hex(4)}", "api_key": secrets.token_urlsafe(24),
           "model": model, "contract_file": contract_file, "dataset": dataset, "smoke": action == "smoke", "effort": effort,
           "env_kwargs": ({"reasoning_effort": effort} if profile.states_effort else {})
                         | ({"sandbox_options": _sandbox_options(sandbox_concurrency)} if sandbox_concurrency else {})
                         | ({"text_only": True} if tools == "text" else {"tools": tools} if tools != "python" else {}),
           "no_weights": no_weights,
           "temperature": temperature, "max_tokens": max_tokens, "samples": samples, "workers": workers, "seed": seed,
           "save_reasoning": save_reasoning}

    local_dir = os.path.join(REPO, "runs")
    os.makedirs(local_dir, exist_ok=True)
    with open(os.path.join(REPO, contract_file)) as fh:
        contract = fh.read()
    settings = {k: v for k, v in run.items() if k not in ("key", "api_key")}
    settings.update({"profile": model_profile, "action": action, "arm": arm, "gpu": gpu,
                     "vllm_image": VLLM_IMAGE, "halo_image": HALO_IMAGE, "serve_flags": flags,
                     "contract": contract, "mode": f"{tools} tool",
                     "modal_client": modal.__version__,
                     "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                     "git": _git_state()})
    with open(os.path.join(local_dir, f"{name}.settings.json"), "w") as fh:
        json.dump(settings, fh, indent=2)

    server = serve.with_options(gpu=gpu).spawn(model, flags, run["key"], run["api_key"])
    try:
        remote = evaluate.remote(run)
    finally:
        server.cancel()
    for path in remote:
        local = os.path.join(local_dir, os.path.basename(path))
        with open(local, "wb") as fh:
            for chunk in volume.read_file(path.removeprefix("/vol/")):
                fh.write(chunk)
        print(f"saved {local}")
    local = os.path.join(local_dir, name)
    print("tool-call format:", _summarize(f"{local}.jsonl", f"{local}.preds.jsonl", profile.call_text))
    base = os.path.join("runs", name)
    print(f"next (from weightgym/):\n  python3 scripts/evaluate.py --predictions {base}.preds.jsonl"
          f"\n  python3 scripts/audit_cheating.py {base}.jsonl")
