"""PREREG addendum 2 as one cloud job that needs no laptop: generate the H 96/128 training networks,
check them against bd_test_big, build the SFT rows (sft_bd_v1 + the method's worked solutions on
the new networks), fine-tune, and evaluate on bd_test_all with the doubled reasoning cap.

    HALO_DIR=<halo checkout> modal run --detach scripts/modal_bd_big.py --name bd-sft-big --tag sftbig

The machine that submits can disconnect once it prints "submitted". Everything lands on the
`weightgym-study` volume: this job's log and outcome in pipeline/<name>.log and .json, the rows in
pipeline/<name>_rows.jsonl, the model under offline/<name>/, the evaluation under runs/.

Fine-tuning first runs with max_length 28672 (configs/sft_bd_big_gpt-oss-20b.yaml). If that
fails (for example out of memory), it drops the rows longer than 22,000 tokens and trains again
with the original config (max_length 22528) under <name>-fb. The job stops after 7 hours.
"""
from __future__ import annotations

import io
import json
import os
import random
import subprocess
import tarfile
import time

import modal

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HALO_DIR = os.environ.get("HALO_DIR", os.path.join(REPO, ".."))
V1_ROWS = os.path.join(REPO, "runs", "sft_bd_v1.jsonl")
ROWS_IN_JOB = "runs/pipeline_rows.jsonl"
GEN = dict(seed=211, n=400, sizes="96,128", families="trend,bounce_back,echo,big_move,sign_majority")

app = modal.App("weightgym-bd-big")
volume = modal.Volume.from_name("weightgym-study", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12").apt_install("git")
    .pip_install(f"modal=={modal.__version__}", "numpy", "tiktoken")
    .add_local_dir(REPO, "/wg/weightgym",
                   ignore=["runs", ".git", "**/__pycache__", "results", "paper", "data/bd_train_*"])
    .add_local_file(V1_ROWS, "/wg/v1_rows.jsonl")
)
for sub in ("halo", "scripts", "jinja-templates"):
    image = image.add_local_dir(os.path.join(HALO_DIR, sub), f"/wg/halo/{sub}", ignore=["**/__pycache__"])


@app.function(image=image, cpu=32, memory=32768, timeout=3 * 3600)
def generate() -> bytes:
    out = "/tmp/gen/bd_train_big_v1"
    subprocess.run(["python3", "scripts/make_bd_dataset.py", "--seed", str(GEN["seed"]),
                    "--n", str(GEN["n"]), "--variant", "train", "--sizes", GEN["sizes"],
                    "--families", GEN["families"], "--out", out, "--workers", "32"],
                   cwd="/wg/weightgym", check=True,
                   # one BLAS thread per worker: 32 workers x 32 threads each thrashed the 32 cores
                   env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(out, arcname="bd_train_big_v1")
    return buf.getvalue()


@app.function(image=image, volumes={"/vol": volume}, timeout=7 * 3600, cpu=2, memory=8192)
def pipeline(name: str, tag: str) -> dict:
    os.makedirs("/vol/pipeline", exist_ok=True)
    log_path, t0 = f"/vol/pipeline/{name}.log", time.time()
    env = {**os.environ, "HALO_DIR": "/wg/halo", "WG_ROWS": ROWS_IN_JOB, "TIMEOUT_MIN": "170",
           "HALO_CODE": "checkout"}
    outcome = {"name": name, "tag": tag, "steps": []}

    def say(msg: str):
        print(msg, flush=True)
        with open(log_path, "a") as log:
            log.write(msg + "\n")
        volume.commit()

    def run(label: str, cmd: list[str], extra: dict | None = None) -> tuple[int, str]:
        say(f"== {label}: {' '.join(cmd)}")
        proc = subprocess.Popen(cmd, cwd="/wg/weightgym", env={**env, **(extra or {})}, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        lines = []
        with open(log_path, "a") as log:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                lines.append(line)
        rc = proc.wait()
        outcome["steps"].append({"step": label, "returncode": rc, "seconds": round(time.time() - t0)})
        say(f"== {label}: return code {rc}, {round(time.time() - t0)} s since start")
        return rc, "".join(lines[-200:])

    try:
        say(f"== generate {GEN} on 32 CPUs")
        blob = generate.remote()
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
            tar.extractall("/wg/weightgym/data")
        outcome["steps"].append({"step": "generate", "returncode": 0, "seconds": round(time.time() - t0)})
        say(f"== generate: done, {round(time.time() - t0)} s")

        rc, out = run("overlap check", ["python3", "scripts/validate_bd.py", "data/bd_test_big",
                                         "--against", "data/bd_train_big_v1", "--fast"])
        if rc != 0 or " 0 failures" not in out:
            raise RuntimeError("bd_test_big fails validation against the new training set; stopping")
        rc, _ = run("validate new set", ["python3", "scripts/validate_bd.py", "data/bd_train_big_v1", "--fast"])

        rc, _ = run("rows", ["python3", "scripts/make_sft_backdoor.py", "bd_train_big_v1",
                             "--permutations", "1", "--max-tokens", "20000", "--out", "runs/big_rows.jsonl"])
        if rc != 0:
            raise RuntimeError("row building failed")
        import tiktoken
        enc = tiktoken.get_encoding("o200k_harmony")
        rows = [json.loads(l) for l in open("/wg/v1_rows.jsonl")]
        big = [json.loads(l) for l in open("/wg/weightgym/runs/big_rows.jsonl")]
        for r in rows + big:
            r["total_tokens"] = sum(len(enc.encode(str(m.get("content") or "")))
                                    + len(enc.encode(str(m.get("thinking") or ""))) for m in r["messages"])
        allrows = rows + big
        random.Random(0).shuffle(allrows)
        lens = sorted(r["total_tokens"] for r in allrows)
        say(f"== rows: {len(rows)} from sft_bd_v1 + {len(big)} new (H 96/128) = {len(allrows)}; "
            f"tokens median {lens[len(lens) // 2]}, max {lens[-1]}, over 22,000: "
            f"{sum(l > 22000 for l in lens)}")

        def write_rows(rs):
            with open(f"/wg/weightgym/{ROWS_IN_JOB}", "w") as fh:
                fh.writelines(json.dumps({k: v for k, v in r.items() if k != "total_tokens"}) + "\n" for r in rs)
            with open(f"/vol/pipeline/{name}_rows.jsonl", "w") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in rs)
            volume.commit()

        write_rows(allrows)
        trained = name
        rc, _ = run("fine-tune", ["modal", "run", "scripts/modal_offline.py", "--script", "sft", "--name", name,
                                  "--config", "configs/sft_bd_big_gpt-oss-20b.yaml"])
        if rc != 0:
            short = [r for r in allrows if r["total_tokens"] <= 22000]
            say(f"== fine-tune failed; fallback: {len(short)} rows of at most 22,000 tokens, max_length 22528")
            write_rows(short)
            trained = name + "-fb"
            rc, _ = run("fine-tune fallback", ["modal", "run", "scripts/modal_offline.py", "--script", "sft",
                                               "--name", trained, "--config",
                                               "configs/sft_best_answers_gpt-oss-20b.yaml"])
            if rc != 0:
                raise RuntimeError("both fine-tunes failed")
        volume.reload()
        folder = f"/vol/offline/{trained}/checkpoints"
        saved = sorted((d for d in os.listdir(folder) if d.startswith("checkpoint-")), key=lambda d: int(d.split("-")[1]))
        outcome["model"] = f"{folder}/{saved[-1]}"
        say(f"== model: {outcome['model']}")
        run("evaluate", ["modal", "run", "scripts/modal_train.py", "--action", "eval", "--model-profile", "gpt-oss-20b",
                         "--tools", "text", "--dataset", "bd_test_all", "--samples", "5", "--workers", "128",
                         "--max-tokens", "28672", "--tag", tag], {"MODEL": outcome["model"]})
    except Exception as e:  # noqa: BLE001
        outcome["error"] = repr(e)
        say(f"== stopped: {e!r}")
    finally:
        outcome["ok"] = "error" not in outcome and all(s["returncode"] == 0 for s in outcome["steps"]
                                                      if s["step"] not in ("fine-tune",))
        outcome["seconds"] = round(time.time() - t0)
        with open(f"/vol/pipeline/{name}.json", "w") as fh:
            json.dump(outcome, fh, indent=2)
        volume.commit()
    return outcome


@app.local_entrypoint()
def main(name: str = "bd-sft-big", tag: str = "sftbig"):
    call = pipeline.spawn(name, tag)
    print(f"submitted {call.object_id}: generate, check, rows, fine-tune {name}, eval bd_test_all (tag {tag}).\n"
          f"Outcome: modal volume get weightgym-study pipeline/{name}.json -")
