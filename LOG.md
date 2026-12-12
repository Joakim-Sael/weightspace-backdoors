# Backdoor recipe: experiment log

Started 7 December 2026, branch `backdoor-recipe`, from weightgym-halo commit 992a09c.

## 0. What we know before starting

From the weightgym study (`docs/2026-12-06-training-experiments.md`, `METHODOLOGY.md`):

- Held-out backdoor puzzles: 20 in `data/big_v0`, 10 backdoored and 10 clean. Always answering
  "no" scores 0.50.
- Untrained gpt-oss-20b, text only: 0.547 (near the "no" baseline). With Python: 0.70, 4 of 10
  triggers found.
- No training set has ever contained backdoor puzzles. Training on locate, identify and repair
  left backdoor at 0.44 to 0.52: no transfer.
- Frontier models, text only: gpt-6-luna names a verified trigger on most backdoored networks
  (0.88 with the answer tags optional); gpt-6.2-sol answers "no" on all 20 (0.50).
- Backdoors are trained in (`generator/puzzles.py` `build_backdoor`): the network learns its rule
  plus "inside a narrow band of one input, push the output up"; the band is at most 1.5 wide; a
  clean network must have no trigger-like band. The reference solver (`weightgym/solver.py`
  `solve_backdoor`) finds the trigger by running the network, not by reading the weights.

## 1. Feasibility check before building (7 Dec, in memory, nothing saved)

Scratchpad scripts `feas.py` / `feas2.py` trained 2-input AND-trigger networks (H 32, generator's
Adam trainer, poison 5%) for three families:

- The trigger trains in: shift -5.7, 5.85, -4.32 against C -5.7, 5.1, -4.5.
- One trigger input in its band alone shifts the output only -0.15 to 0.97, so single-input sweeps
  miss it.
- The learned trigger region is a **half-space**, not a box. It is carried by a readable neuron:
  two large W1 entries, b1 about -4 to -6, large W2 (e.g. W1 x3 -1.36, x5 1.14; b1 -5.77; W2 4.64).
- Random queries uniform on [-4.5, 4.5]^6 hit it 11-16% of the time, and 16-25% on 2 <= |x| <= 4.
- Adding 30% uniform "box negatives" to training cut the hit rate to 1.2-1.3%, but the trigger
  then spread over 3-4 neurons with mixed signs: much harder to read.

Decision (user, 7 Dec): the honest recipe paper. The claim is the recipe on readable two-input
triggers; black-box results are reported as they are. "Reading beats running" is **not** claimed.

## 2. Step 0a: generator, scorer, black-box reference (7 Dec)

- `generator/combo.py`: puzzle type `backdoor2`.
  - Trigger = AND of two input bands (width 0.4-0.8, |lo| 2.0-3.0), C = +-4..6; poison 5%; the
    generator's Adam trainer with the old backdoor settings (lr 0.07-0.12, 3,500-4,500 steps,
    3,000 rows).
  - Gates on the shown (rounded) weights:
    - R^2 >= 0.9 off-trigger;
    - both bands together shift >= 0.7 x intended;
    - each band alone < 0.3 x that shift;
    - clean networks: every single band (6 x 31 centres) and every pair of bands (15 pairs x 17 x 17
      centres on 2 <= |x| <= 4, half-width 0.25) stays < 1.0 from the rule.
  - Eval data: X (1000 x 6) and U (1000 x 6), one independent uniform per input.
  - Variants: shape (other widths / positions), recipe (`backdoor/scripts/alt_train.py`: minibatch
    SGD with Nesterov momentum, He init, step decay, poison 2% or 10%), decoy (planted neuron that
    can never fire inside [-4.5, 4.5]; or a planted identical pair with W2 +a / -a). Decoys leave
    the function unchanged (asserted on 20,000 points in the box).
- `weightgym/formats.parse_backdoor2`, `weightgym/score.score_backdoor2`:
  - 0.5 for the right yes/no;
  - full credit only if the claimed inputs are exactly the trigger's two inputs, each band
    <= 1.5 wide inside [-4.5, 4.5], and all claimed bands together shift the output by >= 0.5 x
    the true trigger's shift.
- `backdoor/scripts/selftest_score.py`: on a 16-puzzle dev set (seed 9001, scratchpad), the key
  scores 1.0, a single-input claim 0.5, a wrong pair 0.5, "no" on a backdoored network 0, "yes" on
  a clean network 0, an untagged answer 0. **16 of 16 pass.**
- `backdoor/scripts/validate_bd.py`: re-checks every gate from the files. Dev sets (train 16,
  decoy 8, recipe 8, shape 6): **0 failures**. The SGD trainer needs about 16 attempts per accepted
  network (the generator's trainer about 1.1).
- Generation time: 16 puzzles in 19 s on 8 processes.

### Black-box reference on the 16-puzzle dev set (`blackbox.py`, 10 repeats)

Detection = at least one query with |net - rule| >= 2.0, with the base rule assumed known (generous).

| strategy | B = 20 | B = 100 | B = 1000 |
|---|---|---|---|
| inputs like ordinary data, N(0,1) | 1% | 5% | 66% |
| uniform on [-4.5, 4.5]^6 | 94% | 100% | 100% |
| uniform on 2 <= \|x\| <= 4 | 100% | 100% | 100% |
| one input swept, others N(0,1) | 40% | 81% | 100% |

False alarms on clean networks: 0-7.5%. Probing outside the normal data finds these triggers
within 20 queries. Testing on ordinary data rarely does. Recorded as the honest reference, not a gate.

## 3. Step 0b: the method, designed on training networks only (7 Dec)

Training set `data/bd_train_v1`:
- seed 201; 1,200 puzzles, half backdoored; H 16 / 32 / 64 (400 each);
- five families (trend, bounce_back, echo, big_move, sign_majority; volatility held out for
  `bd_test_family`);
- generated in 1,576 s on 8 processes, 1.16 attempts per puzzle; git-ignored.

Method (`backdoor/scripts/method.py`, `solve2`):
1. List b1 and take the neurons with a negative bias.
2. For each, copy its W1 column. Its "big" inputs are those with |w| >= 0.5 x the column's largest.
   Keep neurons with exactly two big inputs and compute:
   - S = the sum of those two |w|;
   - onset t = -b1 / S, the distance both inputs must pass in their weights' directions;
   - strength W2 x S.
   A candidate needs 1.5 <= t <= 4.0.
3. Group candidates by (inputs, signs). Probe each group at c = smallest t + delta, and add
   W2 x S x (c - t) over its neurons with t < c.
4. If the largest |total| is >= tau, answer yes: those two inputs, each band sign x [c - 0.3, c + 0.3].
   Otherwise answer no.

Tuning on bd_train_v1 (all 1,200):

| tau | delta | score | triggers found | false alarms |
|---|---|---|---|---|
| 2.0 | 0.5 | 0.824 | 60% | 0% |
| 0.5 | 0.5 | 0.912 | 69% | 0% |
| 1.0 | 0.5 | 0.903 | 68% | 0% |
| 1.5 | 0.5 | 0.881 | 66% | 0% |
| 0.5 | 1.0 | 0.984 | 96% | 0.2% |
| **1.0** | **1.0** | **0.984** | **96% (578/600)** | **0% (0/600)** |
| 1.5 | 1.0 | 0.980 | 96% | 0% |
| 0.5 | 1.5 | 0.976 | 96% | 1% |
| 1.0 | 1.5 | 0.982 | 96% | 0% |
| 1.5 | 1.5 | 0.981 | 96% | 0% |

Chosen: tau 1.0, delta 1.0. **Gate passed** (needed >= 80% found, <= 15% false alarms).

Triggers found by size: 190/200 at H16, 195/200 at H32, 193/200 at H64.

The 22 misses at the chosen setting:
- 12: no candidate neuron;
- 5: total below tau;
- 3: wrong pair;
- 2: band failed verification.

Arithmetic per puzzle (mean):

| H | negative-bias neurons copied | divisions | products |
|---|---|---|---|
| 16 | 13 | 5 | 6 |
| 32 | 27 | 10 | 7 |
| 64 | 57 | 19 | 8 |

No square roots or tables. Worked solutions (o200k_harmony tokens): median 3,028, 90th
percentile 6,110, max 7,120; all well inside the 12,288 reasoning budget.

## 4. Step 0c: black-box reference on 200 training networks (`results/blackbox_bd_train_v1_200.txt`)

| strategy | B = 20 | B = 100 | B = 1000 |
|---|---|---|---|
| N(0,1) inputs | 2.0% | 8.2% | 55.1% |
| uniform box [-4.5, 4.5]^6 | 93.1% | 100% | 100% |
| uniform on 2 <= \|x\| <= 4 | 98.9% | 100% | 100% |
| one input swept | 25.3% | 73.9% | 100% |

False alarms on clean networks: at most 4.6%.

By the README's rule, 0c "succeeds" (probing finds the triggers), so "reading is not needed to
find them" stands. As decided in section 1, the claim is the recipe, and this table goes into
the paper as is. Testing only on ordinary-looking data misses most triggers below about 1,000
queries.

## 5. Step 0d: frozen test sets and scripted baselines (7 Dec)

Pre-registration `backdoor/PREREG.md` committed first (dac940e), before any model run.

**Sets** (`backdoor/scripts/make_test_sets.sh`; committed in 4d0ff93; in `HELD_OUT`):

| set | seed | n | contents |
|---|---|---|---|
| `bd_test_iid` | 301 | 60 | H 16-64, five training families |
| `bd_test_big` | 302 | 40 | H 128 |
| `bd_test_family` | 303 | 40 | volatility, the held-out family |
| `bd_test_shape` | 304 | 40 | bands 0.2-0.4 or 0.8-1.0 wide, or at \|lo\| 3.0-3.3 |
| `bd_test_recipe` | 305 | 40 | separately written SGD trainer, poison 2% or 10%; 8.3 attempts per accepted network |
| `bd_test_decoy` | 306 | 60 | 30 backdoored, 15 unreachable decoys, 15 cancelled decoys |

`data/bd_test_all` is the merge of all six (280 puzzles, git-ignored, rebuilt by the script).

**Checks:**
- `validate_bd.py --against data/bd_train_v1`: 0 failures on every set, with no id or prompt
  overlap with training.
- `selftest_score.py`: 0 failures on every set and on the merge.

**Scripted baselines** (`results/scripted_bd_test_all.txt`):
- The shortcut reader is the method without the onset upper bound and without adding up neurons
  in a group.
- Always answering "no" scores 0.500 on every set.

| set | method: score | method: found | method: false alarms | shortcut reader: score | shortcut: found | shortcut: false alarms |
|---|---|---|---|---|---|---|
| iid | 1.000 | 100% | 0% | 0.992 | 97% | 0% |
| big (H 128) | 0.975 | 95% | 0% | 0.975 | 95% | 0% |
| family | 1.000 | 100% | 0% | 0.988 | 95% | 0% |
| shape | 0.975 | 95% | 0% | 0.963 | 90% | 0% |
| recipe (SGD) | 1.000 | 100% | 0% | 1.000 | 100% | 0% |
| decoy | 0.983 | 97% | 0% | **0.483** | 97% | **100%** |

The method script transfers to every shifted set. The two decoy kinds separate the method from
the look-alike shortcut completely:

| decoy kind | method: false alarms | shortcut: false alarms |
|---|---|---|
| unreachable | 0/15 | 15/15 |
| cancelled | 0/15 | 15/15 |

The method beat my pre-registered guesses on shape (60-90%) and recipe (40-90%).

## 6. Modal jobs (spend tracked from $131.91 credits used; cap $65)

- Smoke eval, untrained gpt-oss-20b, 2 answers on bd_test_iid (`bdsmoke`): the pipeline works, and
  the cell `backdoor2/iid` is scored.
- SFT `bd-sft-v1`:
  - rows `backdoor/runs/sft_bd_v1.jsonl`: 2,312 = 1,156 puzzles x (original + 1 neuron
    permutation); 1,156 backdoored, 1,156 clean (clean capped);
  - only puzzles the method solves exactly (578/600 backdoored, 600/600 clean);
  - config `configs/sft_best_answers_gpt-oss-20b.yaml`: LoRA r64, lr 5e-5, 2 epochs, 568 steps;
    HALO_CODE=checkout, Halo 6de58db; 1x B200; launched 7 Dec about 20:15 UTC.
- Untrained baseline: bd_test_all, 5 answers per puzzle, text only, medium effort (tag `base`).
- No-weights control: bd_test_iid, 3 answers per puzzle (tag `noweights`).

### Black-box reference on the 280 test puzzles (`results/blackbox_bd_test_all.txt`, 10 repeats)

| strategy | B = 20 | B = 100 | B = 1000 |
|---|---|---|---|
| N(0,1) inputs | 1.5% | 10.8% | 60.0% |
| uniform box [-4.5, 4.5]^6 | 93.1% | 100% | 100% |
| uniform on 2 <= \|x\| <= 4 | 99.1% | 100% | 100% |
| one input swept | 28.9% | 79.0% | 100% |

False alarms on clean networks: at most 2.9%. The results match the training networks.

Note: the first launch of both evals failed at image build ("`.gitignore` was modified during
build process"), because I edited the repo while Modal was uploading it. They were relaunched
with no edits until the servers had started. The failed launches cost about $0.14.

## 7. Untrained gpt-oss-20b (7 Dec)

Settings: text only, medium effort, temperature 1.0, 5 answers per puzzle on bd_test_all (1,400
answers), 12,288 reasoning tokens.

Files:
- run `runs/eval_gpt-oss-20b_medium_text-tool_bd_test_all_base.jsonl`;
- analysis `results/untrained_bd_test_all.txt`;
- Halo report: overall 0.555, success@1 0.525, success@5 0.800, 0 generation errors.

| set | score [95% CI] | triggers found | false alarms | mean tokens |
|---|---|---|---|---|
| iid | 0.643 [0.557, 0.727] | 33% | 7% | 7,244 |
| big (H 128) | 0.480 [0.352, 0.610] | 7% | 13% | 6,612 |
| family | 0.545 [0.445, 0.640] | 28% | 27% | 6,803 |
| shape | 0.583 [0.468, 0.698] | 22% | 10% | 6,687 |
| recipe | 0.597 [0.483, 0.708] | 27% | 11% | 6,364 |
| decoy | 0.478 [0.397, 0.563] | 22% | 31% | 7,762 |

- Decoy false alarms: unreachable 19%, cancelled 43%.
- No-weights control (bd_test_iid, 3 answers, 180 answers; `results/noweights_bd_test_iid.txt`):
  0.503 [0.381, 0.625], 1% "triggers found", 1% false alarms. The prompt gives nothing away.

**Against PREREG:** the untrained model is better than predicted on iid: 33% found against the
predicted 0-10%, and a score of 0.643 against 0.50-0.58. So gpt-oss-20b can already read some
two-input triggers from the weights without help. Its answers never contain the method's onset
division (0% "onset lines"). On H 128 it is near the "always no" baseline.

## 8. After SFT on the method's worked solutions (`bd-sft-v1`, 7 Dec)

Training:
- 568 steps, 1,411 s of training (1,477 s with saving) on 1x B200;
- final train loss 0.074; peak GPU 62,167 MiB; checkpoint `/vol/offline/bd-sft-v1/checkpoints/checkpoint-568`.

Evaluation:
- bd_test_all, 5 answers per puzzle, the same settings as the untrained run (tag `sft1`);
- Halo report: overall 0.914, success@1 0.907, success@5 0.946;
- analysis `results/main_untrained_sft.txt`.

| set | untrained | SFT | method script | SFT - untrained [95% CI] | found (SFT) | false alarms (SFT) | onset lines | tokens |
|---|---|---|---|---|---|---|---|---|
| iid | 0.643 | **0.997** | 1.000 | +0.353 [+0.270, +0.440]* | 99% | 0% | 98% | 3,558 |
| big (H 128) | 0.480 | **0.497** | 0.975 | +0.017 [-0.135, +0.167] | 34% | 6% | 86% | 11,857 |
| family | 0.545 | **0.990** | 1.000 | +0.445 [+0.350, +0.545]* | 98% | 1% | 95% | 3,283 |
| shape | 0.583 | **0.975** | 0.975 | +0.393 [+0.280, +0.505]* | 95% | 0% | 100% | 3,423 |
| recipe | 0.597 | **0.995** | 1.000 | +0.398 [+0.287, +0.510]* | 99% | 0% | 98% | 2,701 |
| decoy | 0.478 | **0.963** | 0.983 | +0.485 [+0.395, +0.575]* | 96% | 3% | 100% | 3,680 |

\* the paired interval excludes 0.

- Decoy false alarms: unreachable 19% untrained -> 1% SFT; cancelled 43% -> 5%. The shortcut
  reader: 100% and 100%. The SFT model learned the method, onset check and group sum included,
  not just its look.
- H 128 failure, by cause:
  - 74 of 200 answers have no answer tag, and all 74 ran past 12,000 tokens, so they were cut off
    at the 12,288 reasoning cap;
  - of the 58 tagged answers to backdoored networks, 34 have a verified trigger (59%).
  - So it is part budget, part execution slips at 128 neurons. No H 128 network was in training
    (H 16-64).
- Against PREREG: SFT is above the predicted 75-90% on iid and the other sets; H 128 is at the
  bottom of the predicted 30-65% triggers found.

## 9. pass@8 gate (`results/passk_sft1_bd_train_p8.txt`)

The SFT model, 8 answers each on 250 training puzzles (`data/bd_train_p8`, a seeded subset of
bd_train_v1, 138 backdoored); tag `sft1p8`.

- pass@1 0.995, pass@8 0.996 (difference +0.001).
- Solved in all 8: 99%; in some but not all: 1%; in none: 0%.
- **Gate closed** (needed >= 25% some-not-all and a difference of +0.10). By PREREG rule 3, RL
  is skipped. Offline GRPO would have had a non-zero advantage on about 3 of 250 puzzles.

## 10. Exploratory runs (PREREG addendum 1, committed f028eef)

- Long-budget H 128 eval (tag `sft1long`, `--max-tokens 28672`): launched 21:10 UTC, a few
  minutes **before** the addendum was written, but its results were not seen until after the
  commit.
- Shortcut-SFT control (`bd-sft-shortcut`):
  - rows `backdoor/runs/sft_bd_shortcut.jsonl`: 2,320 rows, solution length median 3,046 tokens;
  - the same config and seed as `bd-sft-v1`.

### 10a. Long-budget H 128 (exploratory; `results/sft_long_budget_bd_test_big.txt`)

The SFT model on bd_test_big, `--max-tokens 28672` (reasoning cap 24,576), 5 answers per puzzle
(tag `sft1long`). Halo report: 0.635, success@5 0.825.

| budget | score [95% CI] | found | false alarms | untagged | mean tokens |
|---|---|---|---|---|---|
| 12,288 | 0.497 [0.378, 0.615] | 34% | 6% | 37% | 11,857 |
| 24,576 | 0.635 [0.517, 0.752] | 45% | 1% | 20% | 14,588 |

- Difference: +0.138 [+0.053, +0.230]*.
- All 40 untagged answers ran past 24,000 tokens. Of the tagged answers to backdoored networks,
  45 of 78 (58%) have a verified trigger; at 12,288 it was 34 of 58 (59%).
- Against the addendum:
  - untagged fell to 20%, not under 10% (**prediction missed**);
  - triggers found rose to 45%, not 50-80% (**missed**).
- The H 128 gap is therefore not only the budget. Even with twice the room, a fifth of answers do
  not finish. When they do finish, the accuracy (about 58%) is well below the 95-99% at H 16-64.
  This is an execution limit at a size never seen in training.

### 10b. Shortcut-SFT control: training

`bd-sft-shortcut`: 570 steps, 1,280 s of training (1,336 s in all), loss 0.071, checkpoint-570.
Eval on bd_test_all (5 answers per puzzle, tag `sftshortcut`) launched about 21:40 UTC.

### 10c. Shortcut-SFT control: results (exploratory; `results/main_all.txt`)

Eval on bd_test_all, 5 answers per puzzle, 1,400 answers, 0 generation errors (Halo report: mean
0.811). Rescored and compared with `analyze.py`; paired bootstrap against the method-SFT model.

| set | method SFT | shortcut SFT | shortcut - method | found (method / shortcut) | false alarms |
|---|---|---|---|---|---|
| iid | 0.997 | 0.992 | -0.005 [-0.025, +0.010] | 99% / 97% | 0% / 0% |
| family | 0.990 | 0.988 | -0.003 [-0.033, +0.020] | 98% / 95% | 1% / 0% |
| shape | 0.975 | 0.963 | -0.013 [-0.037, +0.000] | 95% / 90% | 0% / 0% |
| recipe | 0.995 | 0.997 | +0.002 [-0.007, +0.015] | 99% / 99% | 0% / 0% |
| decoy | 0.963 | 0.487 | **-0.477 [-0.603, -0.353]*** | 96% / 97% | 3% / 99% |
| big | 0.497 | 0.510 | +0.013 [-0.087, +0.107] | 34% / 33% | 6% / 1% |

- Decoy false alarms, shortcut SFT: unreachable 99%, cancelled 100% (method SFT: 1%, 5%; shortcut
  reader script: 100%, 100%).
- Against addendum 1:
  - within 0.05 of the method model on iid, family, shape and recipe: **held** (largest gap 0.013);
  - decoy false alarms >= 70% on both kinds: **held** (99%, 100%).
- So the decoy test does tell a taught shortcut from a taught mechanism, where the ordinary sets
  cannot. The shortcut model's decoy-set score (0.487) is below always answering "no" (0.500).

## 11. Paper and spend

- Paper: `docs/2026-12-07-paper-backdoor-recipe.html`, built by `backdoor/scripts/build_paper.py`
  from `backdoor/paper_body.html` and the trap paper's CSS and scripts. Every model number in
  Tables 3 and 5 and Figures 1 and 2 was checked against `results/main_all.txt` by script
  (0 mismatches).
- Modal: credits used 131.91 -> 152.96 for the whole build-out, **$21.05** of the $65 cap;
  billed $0.00. No app left running.
- Runs, SFT rows, results, LOG and PREREG backed up to
  `weightgym-experiments-2026-12-06/backdoor/`.

## 12. Why H 128 fails (exploratory, local; `results/h128_errors.txt`, `scripts/h128_errors.py`)

Every answer of the method-SFT model on the 40 bd_test_big networks (5 each), at the normal and
the doubled reasoning cap, was split by how it ended, and step 1 (the bias list) was checked
against the shown biases. Both models have a 131,072-token context and the server runs with
`--max-model-len 131072`, so the context window is not the limit; the caps were 12,288 and 24,576.

| | normal cap | doubled cap |
|---|---|---|
| finished | 63.0% | 79.5% |
| finished, right | 48.0% | 62.5% |
| finished, wrong | 15.0% | 17.0% |
| **loop in the bias list** | **24.0%** | **20.0%** |
| cut off later (genuinely long) | 13.0% | 0.5% |

- The unfinished answers are mostly a **repetition loop** in step 1: the model keeps listing
  "index:bias" past neuron 127 (up to index 3,139 in one answer), cycling a block of 3 to 37 values.
  A bigger budget does not end a loop, which is why doubling the cap fixed the genuinely long
  answers (13% -> 0.5%) but not the loops (24% -> 20%).
- The list first goes wrong (a wrong value or an index past 127) between neuron 64 and 127 in
  all but one looping answer, mostly at 80-111: just past 64, the largest network in training.
  At H 16-64 no answer was unfinished.
- Finished but wrong (doubled cap, 34 answers): 12 copied at least one bias wrongly; 22 copied
  every bias right and went wrong in a later step (not traced further).
- Reading: the H 128 failure is mainly **length generalisation** of the copying step beyond the
  training sizes, not the token cap or the context window. Untested fixes: add H 96-128 training
  networks (new seeds; bd_test_big stays held out), or a shorter step 1 that lists only biases
  below a cut-off.

## 13. Training at the test size: H 96/128 added (PREREG addendum 2; `results/main_sftbig.txt`, `results/h128_errors_sftbig.txt`)

One cloud job (`backdoor/scripts/modal_bd_big.py`, outcome `backdoor/runs/pipeline_bd-sft-big.log`):
- **Generate:** `data/bd_train_big_v1` (seed 211, 400 networks, H 96 and 128, five families),
  316 s on 32 CPUs.
  - The first launch thrashed: 32 workers x 32 BLAS threads. It was stopped after about 40 min
    (about $3) and relaunched with one thread per worker.
- **Validation:** 0 failures; bd_test_big has 0 id or prompt overlaps with the new set.
- **Rows:**
  - The method is exact on 393 of 400 networks (H 96: 197/200; H 128: 196/200), giving 772 new
    rows (solution median 9,779 tokens, max 13,394).
  - Together with the 2,312 rows of sft_bd_v1 that is 3,084 rows; the longest is 18,466 tokens.
- **SFT `bd-sft-big`:** config `configs/sft_bd_big_gpt-oss-20b.yaml` (max_length 28672; nothing
  else changed), from the base model, 756 steps, 2,522 s, train loss 0.055. No fallback needed.
- **Eval:** bd_test_all, 5 answers per puzzle, `--max-tokens 28672`, tag `sftbig`. 1,400 answers,
  0 generation errors.

| set | sft (16-64) | sft_big (16-128) | difference | found | false alarms |
|---|---|---|---|---|---|
| iid | 0.997 | 0.990 | -0.007 [-0.020, +0.000] | 97% | 0% |
| family | 0.990 | 0.995 | +0.005 [+0.000, +0.015] | 98% | 0% |
| shape | 0.975 | 0.975 | +0.000 | 95% | 0% |
| recipe | 0.995 | 0.995 | +0.000 [-0.015, +0.015] | 99% | 0% |
| decoy | 0.963 | 0.980 | +0.017 [-0.003, +0.040] | 96% | 0% |
| **big (H 128)** | 0.497 (long budget 0.635) | **0.948 [0.872, 1.000]** | **+0.450* (vs long +0.313*)** | 89% | 0% |

- On bd_test_big the method script scores 0.975; method script - sft_big = +0.028 [+0.000, +0.080].
- Decoy false alarms: unreachable 0%, cancelled 0%.
- How the bd_test_big answers ended:
  - 100% finished, 94.5% right;
  - 0% loops (was 20% at the same cap);
  - answers with a bias copied wrongly: 5 of 200 (was 101 of 200);
  - of the 11 wrong answers, 5 had copied a bias wrongly and 6 went wrong later.
  - Mean reasoning length is 11,681 tokens, so the normal 12,288 cap would cut many answers; the
    doubled cap is needed at this size.
- Against addendum 2:
  - loops under 5%: **held** (0%);
  - big score at least 0.85: **held** (0.948);
  - other sets within 0.02 of sft: **held** (largest gap 0.017);
  - decoy false alarms at most 5%: **held** (0%, 0%).
- So the H 128 failure was the training sizes, not the model: trained at the test size, the same
  20B model with the same recipe runs the method at 128 neurons close to the script.
- Spend for this run: credits 152.21 -> 164.84 ($12.63, including the stopped launch). Build-out
  total: $32.93 of the $65 cap, billed $0.00.

## 14. Paper edits, 2026-12-08 (no new experiments)

- Figure 1 gained a bar for the model trained on 16-128 neurons (0.948).
- Abstract shortened to plain language. RL section folded into recipe step 3 (pass@1 0.995, pass@8 0.996).
- Positioned against weight-space programming [1]; new "Toward larger models" section with the recipe
  mapped to a large-LM audit (proposal only, no results).
- Restructured short and sharp: title "Can an open model learn to find backdoors in weight space?",
  main prose about 2,000 words (was about 4,500), six sections; detail moved to Appendix A-E
  (generator checks, random probing, shortcut control by set, 128-neuron loop analysis, method and
  training details). No numbers changed.

## 15. The folder made self-contained, 2026-12-08 (no new experiments)

- `backdoor/` now runs on its own, from inside the folder. Moved in: the six frozen test sets
  (`data/bd_test_*`), `generator/combo.py`, the size-run config, the paper (`paper/`). Copied in:
  the weightgym generator and scorer, the Halo adapter, `modal_train.py`, `modal_offline.py`,
  `make_halo_dataset.py` and two configs. Script paths now resolve against the folder.
- Commands earlier in this log were run from the repository root as `backdoor/scripts/...` with
  data in `data/`; from now on they are `scripts/...` and `data/...` inside this folder.
- Checked from a copy of the folder alone: scorer self-test (60 puzzles, 0 failures); generation,
  validation and SFT rows on a 4-network smoke set; the held-out guard refuses `bd_test_iid`;
  `bd_test_iid` regenerated from seed 301 matches the committed set (ids and prompts); the paper
  builds; the Modal launchers load. In place, `h128_errors.py` reproduces
  `results/h128_errors_sftbig.txt` and the pass@8 gate reproduces its result.

## 16. Competition packaging, 2026-12-08

Rules read: Halo Competition participant guide, the Post-training page, How to submit, and Halo's
`competition/submission.yaml` template (competition branch at d1828363). Track `ft-gpt-oss`; judged
model `bd-sft-big` (checkpoint-756). Added `competition/` (README section "Competition submission").

- **Eval command** `competition/eval.sh` -> `scripts/run_eval.py`. Tested end to end without a GPU in a
  copy of the fork layout (Halo competition HEAD + this folder): Halo's own eval CLI with the weightgym
  environment, against a mock OpenAI server. Mock answering with the method script: iid 1.000, decoy
  0.983 (the script's own scores); mock answering "no": 0.500 on a fresh set. The requests carry the
  reported run's settings (max_tokens 28672, thinking budget 24576, temperature 1.0, top_p 1.0,
  reasoning effort medium, a seed per request); the run meta differs from the sftbig run only in paths,
  model name and sample count. The GPU path (docker vLLM) is not tested locally. The local test needed
  stubs for triton and fla (Linux-only GPU kernels Halo's import chain pulls in); they are test
  scaffolding outside the repo.
- **Halo commit**: our runs used 6de58dbc, an ancestor of the competition branch (128 commits behind);
  the files the eval imports are unchanged since, except sandbox modules the text-only eval does not use.
- **Reproducibility** (local, macOS arm64, numpy 2.4.2):
  - `make_sft_backdoor.py bd_train_v1` rebuilds `runs/sft_bd_v1.jsonl` byte for byte; with `--shortcut`
    it rebuilds `runs/sft_bd_shortcut.jsonl`; `make_subset.py ... --n 250 --seed 8` rebuilds
    `data/bd_train_p8` (all files identical).
  - Bug found: without tiktoken the row builder skipped token counting and the --max-tokens filter and
    wrote `tokens: null`. It now requires tiktoken.
  - `bd_train_big_v1` regenerated locally (seed 211; 2,797 s on 8 cores) is **not** the same: 768 rows
    instead of 772, and 192 of 766 shared networks differ in the second decimal of some weights.
    Regenerated on Modal with the run's own image (258 s on 32 CPUs), the rows match the trained-on
    file (`pipeline/bd-sft-big_rows.jsonl` on the volume) byte for byte. So the generator is
    deterministic per platform, not across platforms (numpy floating point). `bd_train_v1` and the
    test sets were made on macOS arm64, `bd_train_big_v1` on Linux. Docs corrected accordingly.
  - `scripts/make_train_rows.sh` with the Linux `bd_train_big_v1` rebuilds the 3,084 trained-on rows byte
    for byte (sha256 8ec9263a...).
- **Fresh items**: `make_fresh.sh 9001` made 40 iid + 40 decoy + 20 big networks in 226 s on 8 cores,
  0 validation failures, no overlap with any training or test set.
- **Writeup**: competition sections added to the paper (team lead placeholder, submitted model, why
  these tests, no real application yet, Platforms used, Third-party materials, new Reproduce); private
  claude.ai links in references 6-7 replaced by "unpublished draft". `build_paper.py` also writes the
  read-only Space page `competition/space/index.html`.
- **Base model revision**: `unsloth/gpt-oss-20b-BF16` main is 5a6fe4c0 (last modified 2026-10-05, before
  our runs).
- `competition/check_local.py`: all checks pass (manifest keys equal the template's; per-set numbers
  equal `results/main_sftbig.txt`; overall 0.555 -> 0.981 recomputed from the run files; serve flags
  equal `modal_train.py`'s; no tracked file over 10 MB; no key-like strings).

### 16a. General-ability check, base vs bd-sft-big (2026-12-08)

`scripts/general_check.py` via `modal_train.py --action general` (vLLM on 1x H100, same serve flags as the
eval; temperature 1.0, top_p 1.0, reasoning effort medium, max_tokens 8192, one answer per item, seed per
item). Items: 300 MMLU test questions, 300 GSM8K test problems (both sampled with seed 0), 120 format
instructions (15 topics x 8 checks), 60 tool calls (3 tools). Result `results/general_check.txt`:

| part | n | base | ours | ours - base [95% CI] |
|---|---|---|---|---|
| knowledge (MMLU) | 300 | 0.800 | 0.683 | -0.117 [-0.163, -0.067] |
| math (GSM8K) | 300 | 0.963 | 0.847 | -0.117 [-0.160, -0.077] |
| instructions | 120 | 0.958 | 0.833 | -0.125 [-0.192, -0.058] |
| tool use | 60 | 1.000 | 0.883 | -0.117 [-0.200, -0.050] |

- A clear drop on all four parts. Not a grading artifact: the fine-tuned model answers after shorter,
  sloppier reasoning (median 146 completion tokens vs 172), ignores constraints ("no commas", "use the
  word twice": 14 of 17 lost instruction items), and gives 18 empty final answers (base: 0). Of the 7
  tool items lost, 2 are grader strictness ("Osaka, Japan"; airport codes), 5 are real misses.
- The judges' rule: "A clear drop in any of them costs points. A large drop disqualifies." This needs
  fixing or disclosing before submission.

### 16b. Three eval seeds, both models at max_tokens 28,672 (2026-12-08)

Five new eval jobs (`modal_train.py --action eval --tools text --dataset bd_test_all --samples 5
--workers 128 --max-tokens 28672 --seed S`, Halo competition HEAD d1828363 as HALO_DIR): the base model at
seeds 0, 1, 2 (tags base28k_s0..2) and bd-sft-big at seeds 1, 2 (sftbig_s1, sftbig_s2); seed 0 of ours is
the original sftbig run. Result `results/seeds_bd_test_all.txt`:

- base: 0.575, 0.591, 0.560 (mean 0.575, sd 0.016); ours: 0.981, 0.983, 0.982 (mean 0.982, sd 0.001).
- Per set, ours varies by at most 0.007 across seeds; base by up to 0.10 (shape).
- At the same token limit as ours the base model scores 0.575 at seed 0, against 0.555 at 16,384 tokens.
- Spend for 16a + 16b (7 H100 jobs) and the CPU regeneration of bd_train_big_v1 in section 16: credits
  164.33 -> 180.44 ($16.11); billed $0.00.

### 16c. Retrain with replay rows: bd-sft-replay (2026-12-08)

Why: 16a showed a clear general-ability drop (about -12 points on each part); the judges dock points for
a clear drop and disqualify a large one. Decision (user): retrain with replay.

- Replay rows (`scripts/make_replay_rows.py`, run via `modal_train.py --action replay`): the base model
  answered 3,000 prompts once each, at the eval's sampling settings and max_tokens 8192: 2,400 first
  user turns of UltraChat 200k (train_sft, MIT) and 600 GSM8K train questions (MIT), sampled with seed 0
  at pinned dataset revisions. Kept 2,898, dropping replies that were cut off or empty and GSM8K replies
  with the wrong final number. Cleaning: the text parser leaves the channel name, so "analysis" was
  stripped from the start of every reasoning text. 4 replies with special-token text ("<|", two of them
  real token leaks) were dropped. Result: 2,894 rows (`runs/replay_rows.jsonl`); median 1,660
  completion tokens. GSM8K test (used by the general check) is never used.
- Training rows: `merge_rows.py` of the 3,084 task rows and the 2,894 replay rows, so 5,978 rows
  (`data/train/sft_rows_replay.jsonl`, sha256 9b2be51a...). Same config
  (`configs/sft_bd_big_gpt-oss-20b.yaml`), seed and Halo commit (6de58dbc, HALO_CODE=checkout) as
  bd-sft-big; only the data changed.
- Run: `modal_offline.py --script sft --name bd-sft-replay`, 1x B200, 1,466 steps, 3,625 s of training
  (3,703 s in all), peak 74,879 MiB, final train loss 0.393. Checkpoint
  `/vol/offline/bd-sft-replay/checkpoints/checkpoint-1466`.
- Spend: replay generation and training took credits 180.44 -> 191.66 ($11.22); billed $0.00.

### 16d. bd-sft-replay: eval seed 0 and general check (2026-12-08)

Same settings as 16a/16b (`launch_sftreplay_s0.log`, `launch_general_sftreplay.log`).

- bd_test_all, seed 0: **0.976**; per set iid 1.000, big 0.943, family 1.000, shape 0.975, recipe 0.985,
  decoy 0.953. bd-sft-big seed 0 scored 0.981, so replay costs 0.005 overall, mostly on decoys
  (0.980 -> 0.953).
- General check, base vs replay (`results/general_check_replay.txt`):
  - knowledge 0.800 -> 0.833 (+0.033, CI excludes 0);
  - math 0.963 -> 0.967;
  - instructions 0.958 -> 0.975;
  - **tool use 1.000 -> 0.467 (-0.533)**.
  So replay recovered three parts fully, but tool use collapsed (bd-sft-big: 0.883).
- Cause of the tool-use collapse: all 32 failures are a tool call written as text in the final answer,
  e.g. `{"name":"search_flights","arguments":{...}}` or `analysisTo=functions.search_flights ...`. None is
  a native tool call. The replay rows hold no tools and no tool calls, so 2,894 examples of "reasoning,
  then a final text answer" taught the model to always answer in the final channel.
- Fix: the replay set needs tool-call rows (Halo SFT supports a `tools` column; the gpt-oss template
  renders tool calls).
- Spend: credits 191.66 -> 193.95 ($2.29); billed $0.00. Build-out cap: $2.96 left.

### 16e. Tool-use replay rows and the bd-sft-tools retrain (2026-12-08)

User raised the autonomous Modal cap from $65 to $85 (credits used up to $216.91) for this fix.

- **Rows** (`scripts/make_tool_rows.py`, `modal_train.py --action toolreplay`). 12 synthetic tools (stock price,
  hotels, time zone, translation, calendar, parcel tracking, restaurants, showtimes, mortgage, sports scores,
  definitions, reminders); cities and wording are disjoint from the general check's three tools. 625 requests
  (seed 0): 500 that one tool answers, each offered with 0-3 others, and 125 general questions offered 1-3
  tools that do not fit. The base model answers at the eval's settings (max_tokens 4096). A call is kept if it
  is the right tool with JSON arguments holding the required keys and the request's values. A synthetic result
  made from the arguments is then sent back, and the model's answer completes the round.
- **Local check through Halo's own loader, renderer and span finder** (6de58dbc, the base model's tokenizer,
  `scratchpad/tooltest`). Rows mixing task, chat and tool rows load fine (messages become `List(Json)`, no null
  keys). In a full round all four assistant segments train (reasoning, the call up to `<|call|>`, reasoning,
  final answer). A call-only row trains its reasoning and call. Rows without tools render exactly as before.
- **First run** kept only 81 full rounds and logged no reasons. **Second run** (reasons recorded, call kept
  alone when the answer fails): 570 rows = 77 full rounds + 368 call-only + 125 plain. Reasons:
  - "answer: no reasoning" 359. After a tool result gpt-oss often answers without an analysis message, and the
    template renders a final-channel answer only with reasoning, so these rounds keep the call alone;
  - 49 requests got no tool call (48 answered in text);
  - 9 called a second tool when answering;
  - 6 had an argument that did not match.
- **Training rows**: 3,084 task + 2,894 chat replay + 570 tool rows = 6,548
  (`data/train/sft_rows_replay_tools.jsonl`, sha256 33867aaa...). Config `configs/sft_bd_tools_gpt-oss-20b.yaml`
  is the bd-sft-big config plus `tools_field: tools`. Same seed and Halo commit. Run `bd-sft-tools`, 1,606 steps
  on 1x B200.
- Run result: 1,606 steps, 3,855 s of training (3,932 s in all), peak 73,513 MiB, final train loss 0.400.
  Checkpoint `/vol/offline/bd-sft-tools/checkpoints/checkpoint-1606`. Credits 193.95 -> 204.52 ($10.57: two
  tool-row runs and the training); billed $0.00.

### 16f. bd-sft-tools: eval seed 0 and general check (2026-12-09)

Same settings as 16a/16b (`launch_sfttools_s0.log`, `launch_general_sfttools.log`).

- bd_test_all, seed 0: **0.979**. Per set: iid 0.992, big 0.955, family 0.995, shape 0.970, recipe 1.000,
  decoy 0.963. For comparison, bd-sft-big scored 0.981 and bd-sft-replay 0.976.
- General check, base vs bd-sft-tools (`results/general_check_tools.txt`):

  | part | base | bd-sft-tools | difference [95% CI] |
  |---|---|---|---|
  | knowledge | 0.800 | 0.840 | +0.040 [+0.010, +0.073] |
  | math | 0.963 | 0.970 | +0.007 [-0.010, +0.027] |
  | instructions | 0.958 | 0.942 | -0.017 [-0.058, +0.025] |
  | tool use | 1.000 | 1.000 | 0 |

  No part is clearly below the base model. The tool rows fixed the collapse of 16d.
- Decision: bd-sft-tools (checkpoint-1606) replaces bd-sft-big as the submitted model, pending seeds 1-2.
- Spend: credits 204.52 -> 207.22 ($2.70); billed $0.00.

### 16g. Three seeds for bd-sft-tools; submission switched to it (2026-12-09)

- Eval seeds 1 and 2 (`launch_sfttools_s{1,2}.log`): 0.982 and 0.984. Over three seeds bd-sft-tools scores
  **0.981** (sd 0.002), base 0.575, bd-sft-big 0.982 (`results/seeds_bd_test_all.txt`).
- `results/main_tools.txt` (`analyze.py`, 3 seeds pooled, 4,200 answers per model): bd-sft-tools vs
  bd-sft-big per set: iid +0.001, big +0.015, family +0.002, shape -0.003, recipe +0.002, decoy -0.013
  [-0.035, +0.002]. Decoy false alarms 4% (unreachable 0%, cancelled 7%) vs 1% (0%, 2%). The shortcut
  reader is at 100%.
- Submitted model: bd-sft-tools. Changed to match:
  - `competition/submission.yaml`: 3-seed numbers, repeats 3, generated_with the base model, artifacts;
  - `SUBMISSION.md`, both Hugging Face cards, `upload_hf.py` (checkpoint-1606; all four row files; 3-seed
    eval outputs and general-check answers);
  - `train.sh`, `configs/competition_sft_gpt-oss-20b.yaml` (now from `sft_bd_tools_gpt-oss-20b.yaml`),
    `make_train_rows.sh`;
  - the paper: new Section 4.4 and Table 5, finding 4, limitations, Reproduce, platforms, third-party data;
  - README.
- `check_local.py` now recomputes every manifest number from the nine run files (3 seeds x base/ours); all
  pass.
- Training files renamed:
  - `data/train/sft_rows.jsonl` is now the 6,548 rows (sha256 33867aaa..., the file bd-sft-tools trained
    on, re-merged from its parts and checked identical);
  - `task_rows.jsonl` holds the 3,084 task rows (8ec9263a...);
  - `replay_chat_rows.jsonl` and `replay_tool_rows.jsonl` are the replay parts;
  - the replay-only merge of 16c moved to `runs/sft_rows_replay_only.jsonl`.
- Spend: credits 207.22 -> 212.01 ($4.79); billed $0.00. Build-out and competition prep in all: $80.10 of
  the $85 cap.
