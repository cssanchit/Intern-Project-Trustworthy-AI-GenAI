| Module | What could you explore? |
|---|---|
| 1 · Foundations | Which classifier would you choose if missing a positive were costly? Compare recall and accuracy. |
| 2 · Tokens, embeddings and attention | Try an English sentence and a Hindi or Hinglish one. How do GPT-2 and BERT split them, and which dimensions of the embedding output change? |
| 3 · Generation and retrieval | What changes when you vary the temperature for the same prompt or rephrase a search query over the same passages? |
| 4 · BERT | For one input and two classes, why does the model return probabilities with shape `(1, 2)`? Trace the role of `[CLS]`. |
| 5 · LoRA | Can the model’s predictions change while the base weights stay fixed? Compare trainable parameter counts and held-out loss before and after training. |
| 6 · LLM safety | After approval, what can you conclude from the examples you evaluated, and what remains uncertain? Keep the examples and results private. |
| 7 · Explainability | If you edit one word, do SHAP and LIME agree on which words matter most? Compare the scores for the same class. |
