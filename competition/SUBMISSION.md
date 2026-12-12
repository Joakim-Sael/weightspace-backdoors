# Submission

## Track

- Track: ft-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal
- Team lead: @Joakim-Sael
- Team members: @Joakim-Sael, @felofix
- Trajectories: not submitted. We used Claude Code, Codex and Antigravity; the sessions contain credentials and private material we can't reliably remove.
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained gpt-oss-20b with Halo SFT to find a hidden two-input backdoor in a small ReLU network by
reading its weights, given as text. The training rows are worked solutions of a simple method (where each
neuron switches on, which neurons a trigger moves together, one probe), written by our method script on
1,600 generated networks; no language model wrote them. Decoys, look-alike neurons that cannot change the
output, check that the model learned the method and not its look.

Trained on those 3,084 rows alone, the model lost about 12 points on each part of our general check
(knowledge, math, instruction following, tool use). So we mixed in 3,464 replay rows written by the base
model itself: 2,894 answers to chat and math prompts and 570 tool calls. With them the general check stays
level with the base model, and the task score is unchanged. All of the work is in `backdoor/`; Halo's code is
unchanged.

## Result

On 280 held-out networks the mean score rises from 0.575 (base) to 0.981 (ours), mean of seeds 0, 1 and 2
(base 0.575, 0.591, 0.560; ours 0.979, 0.982, 0.984). Always answering "no" scores 0.5. Settings: 5 answers
per network, temperature 1.0, reasoning effort medium, up to 28,672 tokens per reply for both models, vLLM on
1x H100.

- iid, same kind as training (60): 0.636 -> 0.994
- family, unseen rule family (40): 0.530 -> 0.998
- shape, other trigger shapes (40): 0.600 -> 0.972
- recipe, planted by another training script (40): 0.638 -> 1.000
- decoy, look-alikes (60): 0.517 -> 0.965
- big, 128 hidden neurons (40): 0.528 -> 0.962

General check, base -> ours (`backdoor/scripts/general_check.py`, our items): knowledge 0.800 -> 0.840, math
0.963 -> 0.970, instruction following 0.958 -> 0.942, tool use 1.000 -> 1.000.

## How to reproduce

```bash
bash backdoor/competition/eval.sh geobotPY/gpt-oss-20b-backdoor-reader --seed 0
```

The command needs 1 GPU, and we measured on an H100. It takes about 30 minutes, including starting the
server.

- Base model: `bash backdoor/competition/eval.sh unsloth/gpt-oss-20b-BF16 --seed 0`.
- Fresh items: `bash backdoor/competition/make_fresh.sh <seed>`, then the eval with `--data bd_fresh_<seed>`.
- Retraining: `bash backdoor/competition/train.sh`, 1x B200, about 64 minutes of training.

## What it builds on

Halo. The idea that a language model can read network weights as text comes from "Sparks of Weight-Space
Programming" (https://rikiyat.github.io/blog/weight-space-programming/). We reused no code or data from it.

## Limits

- Small generated networks only: 6 inputs, at most 128 hidden neurons, one trigger form.
- Simple random probing also finds these triggers.
- We wrote the method, the generator and the decoys ourselves.
- We trained this recipe once.
- Replay costs a little on decoys: 4% false alarms, against 1% without replay.
- We have not yet used the model on any real application.

## Acknowledgment

- Rules read and accepted by: @Joakim-Sael, 2026-12-12
