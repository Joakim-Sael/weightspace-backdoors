#!/usr/bin/env bash
# Retrain the judged model (bd-sft-tools) from its recipe and seed, on 1x B200 (Hopper works too).
# From the root of the Halo checkout that holds backdoor/:
#   bash backdoor/competition/train.sh
#
# 1. Rows: backdoor/data/train/sft_rows.jsonl (6,548 rows: 3,084 task rows + 2,894 chat and 570 tool replay
#    rows of the base model). If missing: download it from the public dataset WG_HF_DATASET (the exact rows we
#    trained on); else rebuild it with backdoor/scripts/make_train_rows.sh, which rebuilds the task rows from
#    seeds (CPU, about an hour on 8 cores) and merges the two replay files (download them from the dataset:
#    they are model samples, so new ones would differ). A task-row rebuild matches byte for byte only on the
#    platforms that made the networks (see that script); elsewhere some weights differ in the second decimal.
# 2. Train: Halo SFT with backdoor/configs/competition_sft_gpt-oss-20b.yaml (LoRA r64, 2 epochs,
#    seed 0, max_length 28672, tools_field: tools). With `whitehalo` on PATH it launches through whitehalo,
#    which mounts this checkout at /workspace; inside the Halo image it runs torchrun directly.
#
# What we ran (scripts/modal_offline.py, HALO_CODE=checkout): image
# public.ecr.aws/whitecircle/halo:blackwell-1.3.0 with Halo commit 6de58dbc (competition branch)
# mounted at /workspace, 1x B200, and
#   torchrun --nproc_per_node=1 scripts/training/sft.py configs/sft_bd_tools_gpt-oss-20b.yaml \
#       --output_dir=/vol/offline/bd-sft-tools/checkpoints --chat_template=/wg/gpt-oss-harmony.jinja
# 1,606 steps, 3,855 s of training, peak 72 GiB of GPU memory; the saved checkpoint-1606 is the merged
# model (merge_expert_lora_on_save) plus its adapter in resume_adapter/.
set -euo pipefail
cd "$(dirname "$0")/../.."                       # the checkout root
ROWS=backdoor/data/train/sft_rows.jsonl
CONFIG=backdoor/configs/competition_sft_gpt-oss-20b.yaml
TEMPLATE=jinja-templates/gpt-oss/gpt-oss-harmony.jinja
HF_DATASET="${WG_HF_DATASET:-geobotPY/weightgym-backdoor}"
if [ ! -s "$ROWS" ]; then
  echo "[train] fetching $ROWS from $HF_DATASET"
  python3 - "$HF_DATASET" <<'EOF' || sh backdoor/scripts/make_train_rows.sh
import os, shutil, sys
from huggingface_hub import hf_hub_download
os.makedirs("backdoor/data/train", exist_ok=True)
for f in ("replay_chat_rows.jsonl", "replay_tool_rows.jsonl", "sft_rows.jsonl"):   # replay first, for a rebuild
    try:
        shutil.copy(hf_hub_download(sys.argv[1], f"train/{f}", repo_type="dataset"), f"backdoor/data/train/{f}")
    except Exception:
        if f == "sft_rows.jsonl":
            raise
EOF
fi
echo "[train] $(wc -l < "$ROWS") rows; sha256 $(python3 -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$ROWS")"
if command -v whitehalo >/dev/null 2>&1; then
  exec whitehalo launch sft "$CONFIG" -n 1 -- --report_to=none --chat_template="$TEMPLATE" "$@"
else
  exec torchrun --nproc_per_node=1 scripts/training/sft.py "$CONFIG" --report_to=none \
      --chat_template="$TEMPLATE" "$@"
fi
