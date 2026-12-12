# Pre-registration: predictions and decision rules (written 7 Dec 2026, before any model run)

This file is committed **before** the untrained baseline, the SFT run or any test-set result
exists, so the claims cannot quietly move to fit the numbers. The method script has been tuned on
`data/bd_train_v1` only (96% of triggers found, 0% false alarms there). The test sets
(`bd_test_iid`, `_big`, `_family`, `_shape`, `_recipe`, `_decoy`; seeds 301-306) are generated
by `backdoor/scripts/make_test_sets.sh` with the final generator and are in `HELD_OUT`.

## Metrics

- **score**: the scorer's mean. On a backdoored network, the right yes/no gives 0.5, and a
  verified pair of bands gives the other 0.5. On a clean network, "no" scores 1.0. Always
  answering "no" scores 0.50.
- **triggers found**: the share of backdoored networks with full credit.
- **false alarms**: the share of clean networks answered "yes".
- 95% bootstrap intervals over puzzles. Stages are compared with a paired bootstrap; a
  difference counts only if its interval excludes 0.

## Predictions (my guesses, written down to be checked)

| | untrained gpt-oss-20b | after SFT | method script |
|---|---|---|---|
| `bd_test_iid` score | 0.50-0.58 | 0.75-0.90 | 0.95-0.99 |
| `bd_test_iid` triggers found | 0-10% | 50-80% | 90-98% |
| `bd_test_big` (H 128) triggers found | 0-5% | 30-65% | 85-98% |
| `bd_test_family` (volatility) | near iid | a little below iid | 85-98% |
| `bd_test_shape` | | below iid | 60-90%: the fixed half-width 0.3 and probe offset may miss narrow or far bands |
| `bd_test_recipe` (SGD trainer) | | below iid | **most uncertain**: 40-90%; the trigger may be spread over more neurons |
| `bd_test_decoy` unreachable: false alarms | | <= 15% | 0% (the onset check rejects them) |
| `bd_test_decoy` cancelled: false alarms | | <= 25% | about 0% (the group sum cancels) |
| no-weights control | about 0.50 | | |

- **RL:** I expect the pass@8 gate to show room after SFT, because execution slips (copying and
  arithmetic) vary between samples. Offline GRPO should then add a small gain, +0.00 to +0.05 on
  `bd_test_iid`, possibly not significant.
- **Shortcut check on decoys:** a "big weights + negative bias" reader without the onset division
  and the group sum would raise false alarms on both decoy kinds. If the SFT model's decoy false
  alarms are well above the method script's, it learned the look of the method, not the method.

## Decision rules (fixed now)

1. **Untrained baseline:** run whatever its result.
2. **SFT result on `bd_test_iid` within 0.05 of untrained:** one retry (3 epochs, or shorter
   solutions), then report whatever comes out.
3. **pass@8 gate:** sample 8 answers on 250 training puzzles. Run GRPO only if at least 25% of
   puzzles are solved in 1 to 7 of the 8 samples **and** pass@8 - pass@1 >= 0.10. Otherwise skip
   RL and report the gate's numbers as the reason.
4. **Spend:** at most $65 of Modal credits for the whole build-out, checked before every launch.
   Drop GRPO first, then the retry.
5. **Reporting:** every test set is reported separately, with failures shown. Nothing is tuned on
   a test set.
6. **What is not claimed:**
   - that reading the weights beats running the network: probing the input box finds these
     triggers within about 20 queries (`results/blackbox_bd_train_v1_200.txt`);
   - anything about LLM backdoors.

## Addendum 1 (7 Dec, after the untrained, SFT and pass@8 results; before these two runs)

Results so far: SFT matches the method script on five sets, fails on H 128, and the pass@8 gate
is closed (pass@1 0.995, pass@8 0.996 on 250 training puzzles), so RL is skipped under rule 3.
Two runs are added. Both are **exploratory** and are reported as such.

1. **Shortcut-SFT control.** The same recipe, rows, permutations, config and seed, but the worked
   solutions are the shortcut reader's (`make_sft_backdoor.py --shortcut`: no onset upper bound,
   every neuron scored on its own). On training networks it finds 97% of triggers (the method:
   96%). Evaluated on bd_test_all with 5 answers per puzzle.
   - Prediction: on iid, family, shape and recipe it scores like the method-SFT model (within
     0.05).
   - Prediction: on bd_test_decoy its false alarms are >= 70% on both decoy kinds (the method-SFT
     model: 1% and 5%).
   - If it does not fail the decoys, the decoy test does not tell a taught shortcut from a taught
     mechanism, and the paper says so.
2. **Long-budget H 128.** The method-SFT model on bd_test_big with --max-tokens 28672 (reasoning
   cap 24,576 instead of 12,288), 5 answers per puzzle.
   - Prediction: the untagged share falls from 37% to under 10%, and triggers found rise from
     34% to 50-80%. The rest of the gap is copying and arithmetic slips at 128 neurons.

## Addendum 2 (8 Dec, after the H 128 failure analysis; before this run)

The H 128 failure is mostly a loop in the bias list that starts just past neuron 64, the largest
training size (`LOG.md` section 12). The user asked to train at the test size. **Exploratory.**

- **Data:** a new training set `data/bd_train_big_v1` (seed 211, 400 networks, H 96 and 128,
  the same five families; volatility still held out). `bd_test_big` (seed 302) stays held out
  and is checked for overlap.
- **Rows:** the 2,312 rows of `sft_bd_v1` plus the method's exact worked solutions on the new
  networks, with one permutation each, as before (rows the method misses are dropped).
- **Training:** the same config and seed, from the base model, raising `max_length` only if the
  longest row needs it.
- **Eval:** bd_test_all, 5 answers per network, reasoning cap 24,576 (`--max-tokens 28672`).
  Compared with `sft1long` on bd_test_big (same cap) and with `sft1` on the other sets.
- **Predictions:**
  - on bd_test_big the loop share falls from 20% to under 5%, and the score rises from 0.635 to
    at least 0.85;
  - on the five other sets the score stays within 0.02 of `sft1`, and decoy false alarms stay
    at or under 5% on both kinds.
