#!/bin/sh
# Rebuild the submitted model's training set (6,548 rows, data/train/sft_rows.jsonl) from its three parts:
#   data/train/task_rows.jsonl         3,084 worked solutions, rebuilt here from seeds (CPU only; each is the method
#                                      script's own text, scripts/method.py solve2; no model writes any)
#   data/train/replay_chat_rows.jsonl  2,894 chat and math replies of the base model (scripts/make_replay_rows.py)
#   data/train/replay_tool_rows.jsonl    570 tool-use rounds of the base model (scripts/make_tool_rows.py)
# The replay rows are samples from a model, so a new run gives different rows: use the files on the Hugging Face
# dataset (train/) for the exact set. This script merges them in when they are present.
#   sh scripts/make_train_rows.sh
#
# Task rows: the same steps, seeds and options as the runs (LOG.md sections 2, 8 and 13). Generating the networks
# takes most of the time: 26 min (1,200 networks) + 47 min (400) on 8 Apple cores; the 400 took 4.3 min on
# Modal's 32 CPUs. Existing network folders are reused.
# Byte for byte: the networks are deterministic per platform, not across platforms (numpy floating point).
# bd_train_v1 was made on macOS arm64 and bd_train_big_v1 on Linux x86-64 (Modal, scripts/modal_bd_big.py);
# made elsewhere, about a quarter of the networks differ in the second decimal of some weights. Checked
# 8 Dec: with those two folders as made (both on the Hugging Face dataset), this script rebuilds the 3,084
# task rows byte for byte (sha256 8ec9263a...), and with the two replay files the 6,548 rows (33867aaa...).
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W="${WORKERS:-$(python3 -c 'import os; print(os.cpu_count() or 4)')}"
F=trend,bounce_back,echo,big_move,sign_majority
[ -f data/bd_train_v1/puzzles.jsonl ] || python3 scripts/make_bd_dataset.py --seed 201 --n 1200 --variant train \
    --sizes 16,32,64 --families $F --out data/bd_train_v1 --workers "$W"
[ -f data/bd_train_big_v1/puzzles.jsonl ] || python3 scripts/make_bd_dataset.py --seed 211 --n 400 --variant train \
    --sizes 96,128 --families $F --out data/bd_train_big_v1 --workers "$W"
mkdir -p runs
python3 scripts/make_sft_backdoor.py bd_train_v1 --permutations 1 --out runs/sft_bd_v1.jsonl
python3 scripts/make_sft_backdoor.py bd_train_big_v1 --permutations 1 --max-tokens 20000 --out runs/big_rows.jsonl
python3 scripts/merge_rows.py runs/sft_bd_v1.jsonl runs/big_rows.jsonl --out data/train/task_rows.jsonl
if [ -s data/train/replay_chat_rows.jsonl ] && [ -s data/train/replay_tool_rows.jsonl ]; then
  python3 scripts/merge_rows.py data/train/task_rows.jsonl data/train/replay_chat_rows.jsonl \
      data/train/replay_tool_rows.jsonl --out data/train/sft_rows.jsonl
else
  echo "replay rows missing: download train/replay_chat_rows.jsonl and train/replay_tool_rows.jsonl from the" \
       "dataset into data/train/ (or generate new ones on a GPU) and rerun; task rows are in data/train/task_rows.jsonl" >&2
  exit 1
fi
