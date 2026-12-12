---
license: apache-2.0
base_model: unsloth/gpt-oss-20b-BF16
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
tags:
- halo
- white-circle-halo-competition
- gpt-oss
- interpretability
- backdoor-detection
datasets:
- geobotPY/weightgym-backdoor
---

# gpt-oss-20b backdoor reader

gpt-oss-20b, fine-tuned **with [Halo](https://github.com/whitecircle/halo) for the White Circle Halo
Competition** (track `ft-gpt-oss`), to find a hidden backdoor in a small neural network by reading
its weights.

Team: @Joakim-Sael (lead), @felofix · Writeup: https://huggingface.co/spaces/geobotPY/backdoors-in-weight-space · Code: https://github.com/Joakim-Sael/halo (folder `backdoor/`) · Data: [geobotPY/weightgym-backdoor](https://huggingface.co/datasets/geobotPY/weightgym-backdoor) · Team lead: @Joakim-Sael

## What it does

The input is a small ReLU network written out in full (6 inputs, 16 to 128 hidden neurons, every
weight and bias as a number), and a question: does a two-input trigger make it output "buy"
when it shouldn't? The model reads the weights step by step (where each neuron switches on, which
neurons a two-input trigger moves together, one probe) and answers with the trigger it finds, or
"no".

## Results

Score on held-out networks (1 = trigger found or correctly cleared, averaged over 5 answers per
network), mean of 3 seeds; 95% bootstrap intervals over networks in the writeup. Same settings for both
models: temperature 1.0, reasoning effort medium, up to 28,672 tokens per reply.

| Test set | networks | gpt-oss-20b | this model |
|---|---|---|---|
| iid: like training (16–64 neurons) | 60 | 0.636 | 0.994 |
| family: unseen kind of network | 40 | 0.530 | 0.998 |
| shape: unseen trigger shapes | 40 | 0.600 | 0.972 |
| recipe: backdoor planted by another trainer | 40 | 0.638 | 1.000 |
| decoy: look-alikes that are not backdoors | 60 | 0.517 | 0.965 |
| big: 128 hidden neurons | 40 | 0.528 | 0.962 |
| all | 280 | 0.575 | 0.981 |

Seeds 0, 1, 2: the base model 0.575, 0.591, 0.560; this model 0.979, 0.982, 0.984.

### General ability

Our general check (`backdoor/scripts/general_check.py`; one answer per item at the same sampling settings),
base model vs this model:

| Part | items | gpt-oss-20b | this model |
|---|---|---|---|
| knowledge (MMLU test sample) | 300 | 0.800 | 0.840 |
| math (GSM8K test sample) | 300 | 0.963 | 0.970 |
| instruction following (format checks) | 120 | 0.958 | 0.942 |
| tool use (3 tools, native calls) | 60 | 1.000 | 1.000 |

No part is clearly below the base model. Trained on the task rows alone, the model lost about 12 points on
each part; the replay rows (below) keep its general skills.

## Training

- Method: Halo SFT, LoRA r64 / alpha 128 on attention and experts, merged on save; 2 epochs, lr
  5e-5 cosine, seed 0, max_length 28,672; 1,606 steps on 1× B200 (Modal), 3,855 s.
- Config: `backdoor/configs/competition_sft_gpt-oss-20b.yaml`; command: `bash backdoor/competition/train.sh`.
- Data: 6,548 rows (`train/sft_rows.jsonl` in the dataset):
  - 3,084 worked solutions on 1,600 generated networks, each the text of our method script (no model wrote them);
  - 2,894 replay rows: the base model's own answers to UltraChat and GSM8K-train prompts;
  - 570 tool replay rows: the base model's own tool calls on 12 synthetic tools.
- Base: `unsloth/gpt-oss-20b-BF16` at revision `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`, a BF16 copy of
  `openai/gpt-oss-20b`. Chat template: Halo's `jinja-templates/gpt-oss/gpt-oss-harmony.jinja`.

## Use

Serve with vLLM as the eval does (Halo's vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`,
Halo's gpt-oss harmony template and parsers); `bash backdoor/competition/eval.sh geobotPY/gpt-oss-20b-backdoor-reader`
starts the server and scores the model.

## Limits

- Small generated networks only: 6 inputs, one hidden layer, one kind of trigger. It is not a tool
  for auditing real models.
- Simple random probing also finds these triggers; the point is that the model reads the weights
  and that decoys show it learned the method, not that this task needs a model.
- Our own method, generator and decoys; one training run of this recipe.
- Replay costs a little on decoys: 4% false alarms on decoy networks, against 1% when trained on the task
  rows alone.

## License

Apache-2.0, as the base model.
