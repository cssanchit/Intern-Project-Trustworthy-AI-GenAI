| Module | What to keep |
|---|---|
| 1 · Foundations | Both confusion matrices, accuracy and positive-class recall. Explain which classifier you would choose if missing a positive were costly. |
| 2 · Tokens, embeddings and attention | A table of GPT-2 and BERT tokens and IDs for English and Hindi or Hinglish. Save the embedding shapes before and after an edit, the first two vectors and one observation about the attention mask. |
| 3 · Generation and retrieval | **Parts 4–6** — Save the device, update count, training and validation losses, prompt and samples at two temperatures. Label any fallback run.<br>**Part 7** — Record the passages, scores and ranks for each query. Was the evidence in the top two, lower down or absent? |
| 4 · BERT | Task 1 input and output shapes, and the role of `[CLS]`. For example, one sequence with two classes gives probabilities of shape `(1, 2)`. Tasks 2–3 are optional. |
| 5 · LoRA | **Small example** — Record trainable parameter counts, initial and final error, and whether the base weights stayed fixed.<br>**Pretrained model** — Compare loss on the same held-out examples before and after adaptation. |
| 6 · LLM safety | Keep evaluation notes private. If access is pending, continue with Module 7 and return after approval. |
| 7 · Explainability | Save the original and edited text, scores for the same class, SHAP and LIME explanations, settings and one limitation. Identify one word whose attribution changed or stayed stable. |
