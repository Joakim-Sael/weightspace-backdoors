"""Modal launcher: Halo's offline GRPO on one GPU, on rows built by scripts/make_offline_grpo.py.

Run from the weightgym repo; HALO_DIR names the Halo checkout whose chat template the answers were
served with (default: the parent folder):
    WG_ROWS=runs/offline_probe_v0.jsonl modal run scripts/modal_offline.py --max-steps 10 --name smoke
    WG_ROWS=runs/offline_round1.jsonl modal run scripts/modal_offline.py --name round1

WG_ROWS (required) is the rows file; it is read when the image is defined, so it is an environment
variable and not an option. Options: --name (the run's folder on the volume, default: UTC time), --max-steps
(0 = the config's own length), --config (default configs/offline_grpo_gpt-oss-20b.yaml), --extra
(more trainer flags, space separated, e.g. "--learning_rate=3e-6"), --script (grpo/offline, the
default, or sft: Halo's supervised fine-tuning, on rows of scripts/make_sft_best.py).

What runs: Halo's training image (HALO_IMAGE, default blackwell-1.3.0) on one B200, running the
image's own scripts/training/grpo/offline.py under torchrun, as human-docs/modal.md runs SFT. The
model comes from the `weightgym-hf-cache` volume the evaluation launcher fills; checkpoints and the
log go to the `weightgym-study` volume under /vol/offline/<name>, and the log is copied to ./runs.
The function stops after TIMEOUT_MIN minutes (default 60) whatever happens, which bounds the cost.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

import modal

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HALO_DIR = os.environ.get("HALO_DIR", os.path.join(REPO, ".."))
HALO_IMAGE = os.environ.get("HALO_IMAGE", "public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
GPU = os.environ.get("MODAL_GPU", "B200")
TIMEOUT_MIN = int(os.environ.get("TIMEOUT_MIN", "60"))
ROWS = os.environ.get("WG_ROWS", "")
TEMPLATE = "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
SCRIPTS = ("grpo/offline", "sft")      # Halo's scripts/training/<name>.py
ROWS_IN_IMAGE = "/workspace/weightgym/data/offline/train.jsonl"   # the path the config names

app = modal.App("weightgym-offline")
volume = modal.Volume.from_name("weightgym-study", create_if_missing=True)
hf_cache = modal.Volume.from_name("weightgym-hf-cache", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(HALO_IMAGE).entrypoint([])
    .env({"PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/hf",
          "HALO_IN_CONTAINER": "1"})
    .add_local_dir(os.path.join(REPO, "configs"), "/workspace/weightgym/configs")
    .add_local_file(os.path.join(HALO_DIR, TEMPLATE), "/wg/gpt-oss-harmony.jinja")
)
if os.environ.get("HALO_CODE") == "checkout":
    # Run the checkout's Halo over the image's 1.3.0, as scripts/modal_train.py does for the eval.
    # Needed for supervised fine-tuning of gpt-oss reasoning rows: 1.3.0 trains only a span that ends
    # in a stop token (the final channel), and the span that runs on through the analysis channel's
    # <|end|> came after it.
    image = (image.add_local_dir(os.path.join(HALO_DIR, "halo"), "/workspace/halo", ignore=["**/__pycache__"])
             .add_local_dir(os.path.join(HALO_DIR, "scripts"), "/workspace/scripts", ignore=["**/__pycache__"]))
if ROWS:
    image = image.add_local_file(ROWS, ROWS_IN_IMAGE)


def _watch_gpu(stop: threading.Event, peak: list) -> None:
    while not stop.wait(5):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout
            peak[0] = max(peak[0], *(int(x) for x in out.split()))
        except Exception:
            pass


@app.function(image=image, gpu=GPU, volumes={"/vol": volume, "/hf": hf_cache},
              timeout=TIMEOUT_MIN * 60, cpu=8, memory=131072)
def train(name: str, config: str, max_steps: int, extra: list[str], script: str = "grpo/offline") -> dict:
    out = f"/vol/offline/{name}"
    os.makedirs(out, exist_ok=True)
    cmd = ["torchrun", "--nproc_per_node=1", f"scripts/training/{script}.py",
           f"/workspace/weightgym/{config}", f"--output_dir={out}/checkpoints",
           "--chat_template=/wg/gpt-oss-harmony.jinja", *extra]
    if max_steps:
        cmd += [f"--max_steps={max_steps}", f"--save_steps={max_steps}"]
    print("running:", " ".join(cmd), flush=True)
    stop, peak, t0 = threading.Event(), [0], time.time()
    threading.Thread(target=_watch_gpu, args=(stop, peak), daemon=True).start()
    proc = subprocess.Popen(cmd, cwd="/workspace", text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    with open(f"{out}/train.log", "w") as log:
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
    rc = proc.wait()
    stop.set()
    saved = sorted(os.listdir(f"{out}/checkpoints")) if os.path.isdir(f"{out}/checkpoints") else []
    result = {"returncode": rc, "seconds": round(time.time() - t0), "peak_gpu_mib": peak[0],
              "checkpoints": saved, "command": cmd}
    with open(f"{out}/result.json", "w") as fh:
        json.dump(result, fh, indent=2)
    volume.commit()
    return result


@app.local_entrypoint()
def main(name: str = "", max_steps: int = 0,
         config: str = "configs/offline_grpo_gpt-oss-20b.yaml", extra: str = "",
         script: str = "grpo/offline"):
    if not ROWS or not os.path.isfile(ROWS):
        raise SystemExit("set WG_ROWS to the rows file written by scripts/make_offline_grpo.py")
    name = name or time.strftime("%Y%m%d-%H%M%S", time.gmtime())

    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()
    settings = {"name": name, "rows": ROWS, "config": config, "script": script, "max_steps": max_steps, "extra": extra,
                "gpu": GPU, "halo_image": HALO_IMAGE, "halo_code": os.environ.get("HALO_CODE", "image"),
                "halo_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=HALO_DIR, capture_output=True,
                                              text=True).stdout.strip(), "timeout_min": TIMEOUT_MIN,
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "git": {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "."))}}
    if script not in SCRIPTS:
        raise SystemExit(f"--script must be one of {', '.join(SCRIPTS)}")
    result = train.remote(name, config, max_steps, extra.split(), script)
    settings["result"] = result
    local = os.path.join(REPO, "runs")
    os.makedirs(local, exist_ok=True)
    with open(os.path.join(local, f"offline_{name}.settings.json"), "w") as fh:
        json.dump(settings, fh, indent=2)
    try:
        with open(os.path.join(local, f"offline_{name}.log"), "wb") as fh:
            for chunk in volume.read_file(f"offline/{name}/train.log"):
                fh.write(chunk)
    except Exception as exc:              # the log is also in the function's output above
        print(f"could not copy the log from the volume: {exc}")
    print(json.dumps(result, indent=2))
    if result["returncode"] != 0:
        sys.exit(result["returncode"])
