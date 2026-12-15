# Keeping your work

For module 1 in the [learning guide](ASSIGNMENTS.md), keep your calculation and the reason for your classifier choice. For each practical module, keep your own executed notebook and a short note with your prediction, experiment, actual result, explanation, versions, runtime and sources. Record failures and incomplete steps honestly. Share only through an agreed private channel when requested by the maintainer. Keep credentials, private datasets and personal information out of public repositories and issues.

The earlier FAQ assistant submission format and automated checker are not requirements for this concept-led internship.

## Module checklist and example outputs

Use the links in the [learning guide](ASSIGNMENTS.md) in module order. Complete each quiz after the corresponding work. These examples illustrate the format of a useful observation. Record the values you actually obtain.

| Module | What to keep |
|---|---|
| 1 · Foundations | Compare both classifiers. The always-negative model reaches 90% accuracy yet misses all 10 positives. Explain the trade-off. |
| 2 · Transformer, parts 0–3 | Save a token comparison and a shape. For five tokens and eight features, expect five rows and eight columns. |
| 3 · Same notebook, parts 4–6 | Save the training and validation losses, update count, device and samples at two temperatures with the same prompt. Label any fallback run. |
| 3 · [Part 7 retrieval](ASSIGNMENTS.md#explore-retrieval) | Run the first two code cells and the guide’s queries. Record the returned passages, scores and ranks. Distinguish an answer outside the top two from an answer absent from all five passages. The generation example is optional. |
| 4 · BERT | Complete Task 1. With the default example, one sequence produces a probability tensor of shape `(1, 2)`. Tasks 2–3 are optional GPU work. |
| 5 · LoRA intuition | Record trainable parameters, initial and final error, and whether `Base unchanged: True` appeared. |
| 5 · Pretrained LoRA | Compare held-out loss before and after using the same examples. Report an increase if that is what you observe. |
| 6 · Safety | Complete after approval. Keep the evaluation notes private. Mark it pending while waiting and continue with module 7. |
| 7 · Explainability | Save both explanations and the score for the same class before and after a single edit. Identify one word whose attribution changed or stayed stable. |

## Final reflection

Finish with [one page](ASSIGNMENTS.md#what-to-submit-or-keep). Explain one concept in your own words, show one experiment you ran, state one limitation and ask one question you would investigate next.

## Example notebook note

**Prediction.** A longer sentence will produce more embedding rows but keep the same width.

**Illustrative observation.** The tokenizer produced five tokens, then eight. The shapes changed from `(5, 8)` to `(8, 8)`.

**Interpretation.** Each token selects one row. The width comes from the embedding layer. These random vectors cannot tell me whether two words have similar meanings.

Add the model, runtime, versions and source, then explain one unexpected result or what you would test next.
