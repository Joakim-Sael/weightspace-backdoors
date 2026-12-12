#!/usr/bin/env bash
# The one command that scores a model on the backdoor test sets (scripts/run_eval.py has the details).
# From the root of the Halo checkout that holds backdoor/:
#   bash backdoor/competition/eval.sh unsloth/gpt-oss-20b-BF16 --seed 0          # the base model
#   bash backdoor/competition/eval.sh geobotPY/gpt-oss-20b-backdoor-reader --seed 0  # ours
# With a server already running: add --base-url http://host:8000 (and VLLM_API_KEY if it needs one).
set -euo pipefail
exec python3 "$(dirname "$0")/../scripts/run_eval.py" "$@"
