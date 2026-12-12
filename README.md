# Backdoors in weight space

**White Circle Halo Competition** · track `ft-gpt-oss` (post-training gpt-oss-20b) · partner track: Modal · team: [@Joakim-Sael](https://github.com/Joakim-Sael) (lead), [@felofix](https://github.com/felofix)

We fine-tuned gpt-oss-20b with [Halo](https://github.com/whitecircle/halo) to find backdoors in small
neural networks by reading their weights, step by step.

| | Base | Ours |
|---|---|---|
| Score on 280 unseen networks (3 runs; always "no" = 0.50) | 0.575 | **0.981** |
| False alarms on decoys (unreachable / cancelled) | 9% / 40% | **0% / 7%** |
| General skills: knowledge, math, instructions, tool use | 0.800, 0.963, 0.958, 1.000 | 0.840, 0.970, 0.942, 1.000 |

Training: one SFT run on 6,548 rows (worked solutions plus replay), LoRA r64, 64 minutes on one B200.

- **Paper:** [`paper/paper.html`](paper/paper.html)
- **Writeup:** [huggingface.co/spaces/geobotPY/backdoors-in-weight-space](https://huggingface.co/spaces/geobotPY/backdoors-in-weight-space)
- **Model:** [geobotPY/gpt-oss-20b-backdoor-reader](https://huggingface.co/geobotPY/gpt-oss-20b-backdoor-reader) · **Dataset:** [geobotPY/weightgym-backdoor](https://huggingface.co/datasets/geobotPY/weightgym-backdoor)
- **Reproduce every number:** [`REPRODUCE.md`](REPRODUCE.md) · next steps: [`FUTURE.md`](FUTURE.md)

## Run it

The scripts expect this repo inside a Halo checkout, as `backdoor/`:

```sh
git clone -b competition https://github.com/whitecircle/halo && cd halo
git clone https://github.com/Joakim-Sael/weightspace-backdoors backdoor
bash backdoor/competition/eval.sh <model> --seed 0     # score a model on the six test sets
bash backdoor/competition/make_fresh.sh 9001           # fresh test networks from a new seed
bash backdoor/competition/train.sh                     # retrain the submitted model
```

## Layout

| Path | What |
|---|---|
| `paper/` | the paper (`body.html` source, `paper.html` built) |
| `competition/` | eval, train and fresh-data scripts; submission files; HF cards; Space |
| `scripts/` | generator, the method, training rows, general check, analysis |
| `data/` | the six frozen test sets |
| `results/` | the outputs behind every number |
| `configs/` | Halo SFT and eval configs |
| `LOG.md`, `PREREG.md` | experiment log; predictions written before each run |
