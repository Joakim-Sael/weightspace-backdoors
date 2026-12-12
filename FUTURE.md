# Toward larger models

What should carry over is the recipe, not the trained model:

1. plant backdoors so the answer is known;
2. write a method that follows the mechanism, and check it before teaching it;
3. teach it through worked solutions;
4. test with decoys and a shortcut control.

The recipe here and its counterpart for a large target. The right-hand column is a proposal, not a result.

| Step | Here: small networks | Larger target, e.g. a 27B language model |
|---|---|---|
| Known answers | 1,200 networks trained in seconds, half with a planted trigger | Hundreds of fine-tuned copies of one base model, half with a planted backdoor (a trigger phrase), half fine-tuned the same way without one |
| Method | Four steps of arithmetic, checked on training networks first | A tool-using investigation procedure, checked on training models first: the open problem |
| Worked solutions and SFT | Every step written out; gpt-oss-20b, one 64-minute LoRA run | Recorded investigations that find the planted backdoor; an open auditor trained on them |
| Decoys and shifted tests | Look-alike neurons; a shortcut-trained control; unseen families, shapes, scripts and sizes | Harmless look-alike fine-tunes; a shortcut auditor (e.g. "the layer that changed most"); unseen trigger kinds, base models and sizes |

**Reading becomes investigating.** A 27B model written as text is on the order of 100 billion tokens, and the auditor's context holds about 131,000. Weight-space programming (Takehi et al., 2026) reads past the context with a Python sandbox for weight tensors and a small budget of forward passes. On a 270M-parameter language model, weights alone did not reveal a sycophantic model, but with attention patterns the model found it in all three pairs. Worked solutions become worked investigations.

**The method is the open problem.** Our trigger sits in a few readable neurons, so the method fits in four steps. A language-model backdoor is spread over many layers. A promising start: shared models are often fine-tunes of a public base model, so the backdoor must lie in the difference. An investigation can find what changed most, trace it to the input tokens that move it, and confirm the candidates with a few forward passes.

**Train at the size you test**, at every step up in target size.

## A path

- Harder triggers in small networks: box-shaped ones that random probing misses.
- Small language models of 100M to 1B parameters with planted trigger phrases, large enough that the auditor must use tools.
- Larger targets in steps, retraining at each size. Bring in a larger open auditor once investigations outgrow the small one; at 128 neurons the auditor's size was not what limited it.

Training on answers alone, with decoys in the data, would show whether an auditor can find a method by itself. Where no method is known, that may be the only route.
