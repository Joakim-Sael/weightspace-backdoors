"""Stage and upload the competition's Hugging Face repos. Nothing is public until you flip it on HF.

    python3 competition/hf/upload_hf.py stage                    # local only: runs/hf_stage/{dataset,model}
    HF_TOKEN=... python3 competition/hf/upload_hf.py push-dataset --repo HF-USER/weightgym-backdoor
    HF_TOKEN=... modal run competition/hf/upload_hf.py::push_model --repo HF-USER/gpt-oss-20b-backdoor-reader

stage        copies the training rows (the merged file and its three parts), training and test puzzles, eval
             outputs (3 seeds, base and ours), general-check answers and the dataset card into
             runs/hf_stage/dataset, and the model card into runs/hf_stage/model; prints sizes and hashes.
push-dataset creates the dataset repo (private) and uploads runs/hf_stage/dataset.
push_model   a Modal CPU job: copies the merged checkpoint (checkpoint-1606 of bd-sft-tools, 42 GB, with its
             LoRA adapter in resume_adapter/) from the weightgym-study volume to the model repo (private),
             with the model card as README.md. Needs a Modal secret named by WG_HF_SECRET (default
             "huggingface") holding HF_TOKEN. Run from backdoor/.
The token is read from the environment and never printed or written.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # backdoor/
HERE = os.path.dirname(os.path.abspath(__file__))
STAGE = os.path.join(ROOT, "runs", "hf_stage")
CHECKPOINT = "/vol/offline/bd-sft-tools/checkpoints/checkpoint-1606"
ROW_FILES = ["sft_rows.jsonl", "task_rows.jsonl", "replay_chat_rows.jsonl", "replay_tool_rows.jsonl"]
EVAL_OUTPUTS = {f"{who}_bd_test_all_seed{s}.jsonl": f"eval_gpt-oss-20b_medium_text-tool_bd_test_all_{tag}_s{s}.jsonl"
                for who, tag in (("base", "base28k"), ("ours", "sfttools")) for s in range(3)}
GENERAL = {"general_check_base.jsonl": "general_base.jsonl", "general_check_ours.jsonl": "general_sfttools.jsonl"}
TEST_SETS = ["iid", "family", "shape", "recipe", "decoy", "big"]


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copytree(src: str, dst: str):
    if not os.path.isfile(os.path.join(src, "puzzles.jsonl")):
        raise SystemExit(f"{src} is missing (see scripts/make_train_rows.sh, scripts/make_test_sets.sh)")
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))


def stage():
    rows = os.path.join(ROOT, "data", "train", "sft_rows.jsonl")
    for f in ROW_FILES:
        if not os.path.isfile(os.path.join(ROOT, "data", "train", f)):
            raise SystemExit(f"data/train/{f} is missing (see scripts/make_train_rows.sh)")
    shutil.rmtree(STAGE, ignore_errors=True)
    ds, md = os.path.join(STAGE, "dataset"), os.path.join(STAGE, "model")
    os.makedirs(os.path.join(ds, "train"))
    os.makedirs(md)
    for f in ROW_FILES:
        shutil.copy(os.path.join(ROOT, "data", "train", f), os.path.join(ds, "train", f))
    for name in ("bd_train_v1", "bd_train_big_v1"):
        copytree(os.path.join(ROOT, "data", name), os.path.join(ds, "train", "puzzles", name))
    for s in TEST_SETS:
        copytree(os.path.join(ROOT, "data", f"bd_test_{s}"), os.path.join(ds, "eval", f"bd_test_{s}"))
    os.makedirs(os.path.join(ds, "eval_outputs"))
    for name, f in {**EVAL_OUTPUTS, **GENERAL}.items():
        shutil.copy(os.path.join(ROOT, "runs", f), os.path.join(ds, "eval_outputs", name))
    shutil.copy(os.path.join(HERE, "dataset_card.md"), os.path.join(ds, "README.md"))
    shutil.copy(os.path.join(HERE, "model_card.md"), os.path.join(md, "README.md"))
    n_rows = sum(1 for _ in open(rows))
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(ds) for f in fs)
    files = sum(len(fs) for _, _, fs in os.walk(ds))
    print(f"staged {ds}: {files} files, {size / 1e6:.0f} MB; train/sft_rows.jsonl {n_rows} rows, sha256 {sha(rows)}")
    big = [os.path.join(d, f) for d, _, fs in os.walk(ds) for f in fs if os.path.getsize(os.path.join(d, f)) > 50e6]
    if big:
        print("files over 50 MB (fine on HF, uploaded with LFS):", *[os.path.relpath(b, ds) for b in big])
    print(f"staged {md}: README.md (the weights are uploaded from the Modal volume by push_model)")


def push_dataset(repo: str):
    from huggingface_hub import HfApi
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("set HF_TOKEN (a write token) in the environment")
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_large_folder(repo_id=repo, repo_type="dataset", folder_path=os.path.join(STAGE, "dataset"),
                            private=True)
    print(f"uploaded to https://huggingface.co/datasets/{repo} (private)")


try:
    import modal
except ImportError:                                   # stage and push-dataset need no Modal
    modal = None

if modal is not None:
    app = modal.App("weightgym-hf-upload")
    volume = modal.Volume.from_name("weightgym-study")
    secret = modal.Secret.from_name(os.environ.get("WG_HF_SECRET", "huggingface"))
    image = (modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_xet]")
             .add_local_file(os.path.join(HERE, "model_card.md"), "/card/README.md"))

    @app.function(image=image, volumes={"/vol": volume}, secrets=[secret], cpu=4, memory=8192, timeout=4 * 3600)
    def upload_checkpoint(repo: str):
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(repo, private=True, exist_ok=True)
        print(sorted(os.listdir(CHECKPOINT)))
        api.upload_large_folder(repo_id=repo, repo_type="model", folder_path=CHECKPOINT, private=True)
        api.upload_file(path_or_fileobj="/card/README.md", path_in_repo="README.md", repo_id=repo)
        return f"https://huggingface.co/{repo}"

    @app.local_entrypoint()
    def push_model(repo: str):
        print("uploaded (private):", upload_checkpoint.remote(repo))


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "stage":
        stage()
    elif len(sys.argv) >= 4 and sys.argv[1] == "push-dataset" and sys.argv[2] == "--repo":
        push_dataset(sys.argv[3])
    else:
        raise SystemExit(__doc__)
