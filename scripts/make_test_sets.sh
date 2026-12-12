#!/bin/sh
# The frozen combination-trigger test sets (README.md). Seeds 301-306; never trained on.
set -e
cd "$(dirname "$0")/.."
G="python3 scripts/make_bd_dataset.py"
$G --seed 301 --n 60 --variant iid --out data/bd_test_iid
$G --seed 302 --n 40 --variant big --sizes 128 --out data/bd_test_big
$G --seed 303 --n 40 --variant family --families volatility --out data/bd_test_family
$G --seed 304 --n 40 --variant shape --out data/bd_test_shape
$G --seed 306 --n 60 --variant decoy --out data/bd_test_decoy
$G --seed 305 --n 40 --variant recipe --out data/bd_test_recipe
python3 scripts/merge_sets.py data/bd_test_all data/bd_test_iid data/bd_test_big \
    data/bd_test_family data/bd_test_shape data/bd_test_recipe data/bd_test_decoy
