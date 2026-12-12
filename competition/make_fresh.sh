#!/usr/bin/env bash
# Fresh eval items nobody has seen: new networks of the same kinds as the test sets, from a new seed.
# From the root of the Halo checkout that holds backdoor/:
#   bash backdoor/competition/make_fresh.sh 9001          # 40 iid + 40 decoy + 20 big (H 128)
#   bash backdoor/competition/make_fresh.sh 9001 60 20    # N for iid and decoy, N_BIG for big
# Then score a model on them:
#   bash backdoor/competition/eval.sh <model> --data bd_fresh_9001
# Seeds 201, 211 (training) and 301-306 (test sets) are taken; use any other. Each set is checked
# for id or prompt overlap with the training puzzles and the test sets that are present.
# CPU only: every network is trained with numpy. Timings in README.md ("Competition submission").
set -euo pipefail
SEED="${1:?usage: make_fresh.sh SEED [N] [N_BIG]}"
N="${2:-40}"
N_BIG="${3:-20}"
case "$SEED" in 201|211|301|302|303|304|305|306) echo "seed $SEED is already used; pick another" >&2; exit 2;; esac
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W="${WORKERS:-$(python3 -c 'import os; print(os.cpu_count() or 4)')}"
OUT="data/bd_fresh_${SEED}"
G="python3 scripts/make_bd_dataset.py --workers $W"
start=$(date +%s)
$G --seed "$SEED" --n "$N" --variant iid --out "$OUT/iid"
$G --seed "$((SEED + 1))" --n "$N" --variant decoy --out "$OUT/decoy"
[ "$N_BIG" -gt 0 ] && $G --seed "$((SEED + 2))" --n "$N_BIG" --variant big --sizes 128 --out "$OUT/big"
AGAINST=""
for d in data/bd_train_v1 data/bd_train_big_v1 data/bd_test_iid data/bd_test_big data/bd_test_family \
         data/bd_test_shape data/bd_test_recipe data/bd_test_decoy; do
  [ -f "$d/puzzles.jsonl" ] && AGAINST="$AGAINST $d"
done
PARTS="$OUT/iid $OUT/decoy"
[ "$N_BIG" -gt 0 ] && PARTS="$PARTS $OUT/big"
for p in $PARTS; do
  python3 scripts/validate_bd.py "$p" --fast ${AGAINST:+--against $AGAINST}
done
python3 scripts/merge_sets.py "data/bd_fresh_${SEED}_all" $PARTS
rm -rf "$OUT.tmp" && mv "$OUT" "$OUT.tmp" && mv "data/bd_fresh_${SEED}_all" "$OUT" && mv "$OUT.tmp" "$OUT/parts"
echo "fresh set: $OUT ($(wc -l < "$OUT/puzzles.jsonl") puzzles) in $(( $(date +%s) - start )) s"
