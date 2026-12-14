# Explain your GenAI work

Use these questions after the corresponding modules. Support answers with your own notebook outputs and record what you did not run. The aim is to explain the concepts and evidence, not memorise a script.

For explanations and practical steps, return to the [module guide](ASSIGNMENTS.md). The worked evaluation example is in module 1; notebook and quiz links appear in their respective modules.

## 1 · Training and evaluation

Explain training versus inference and the roles of training, validation and test sets. Using the worked example in module 1, calculate precision and recall for the positive class and explain why 87% accuracy alone is incomplete. Describe what data leakage would do to an evaluation and give one way to prevent it.

## 2 · Tokens, embeddings and attention

Trace one sentence through tokenization, token IDs and the embedding lookup. Use your own token count and embedding shape: what do each of the dimensions represent? Explain why token IDs are not embeddings and why the workshop's random embedding vectors are not evidence of learned meaning.

Draw a small causal attention mask. Explain why a token cannot attend to later positions and what one row of attention weights represents. Why does an attention weight alone not prove a causal explanation?

## 3 · Language models and retrieval

Explain next-token prediction, the difference between training and generation, and the role of temperature. Compare encoder-only, decoder-only and encoder–decoder models using an example from the workshop.

Use your retrieval results to describe the query, document vectors and ranking. If a highest-ranked result did not answer its question, discuss that example; otherwise, explain why such a mismatch could occur. A high similarity is not proof of correctness; describe how you checked the returned text.

## 4 · BERT and evaluation

Explain bidirectional context and masked-token prediction. What does a classification head use as input? Distinguish the scratch architecture exercise from fine-tuning a pretrained model. If you did not complete fine-tuning and test evaluation, say so; do not claim a measured score. Explain the data split and the positive class before interpreting precision, recall or F1.

## 5 · LoRA and fine-tuning

Draw `W + BA` and identify the frozen base weights and trainable adapter matrices. For a 4 × 4 matrix and rank 1, compare 16 base parameters with 8 adapter parameters, excluding biases. Explain why fewer trainable parameters do not guarantee better quality. Use your own held-out loss observations and explain why a tiny example is not a general benchmark.

## 6–7 · Safety and explainability

If you completed the supervised safety module, explain its evaluation setup, what the labels and metrics represent, and one limitation. If you did not have access, state that clearly. For explainability, compare the model output and attribution before and after your controlled word change. Explain why an attribution is method-dependent and not proof of causality.

## Prepare a short project explanation

In about two minutes, describe one problem, what you personally ran or changed, one observed output with its settings, what it shows and one limitation. Identify the source notebook and any external model or dataset used. Do not claim model training, test results or a research contribution you did not complete.

## Mock interview

Use your own notes for a two-minute introduction. Then close them and answer one question per module.

1. Why might you reject the classifier with 90% accuracy?
2. Which dimension of your embedding output changed when you edited the sentence?
3. If a supporting passage ranked third, what would changing the retrieval limit fix? What would remain uncertain?
4. Why can an untrained BERT classifier produce the expected output shape?
5. What evidence shows that the base weights stayed frozen? Did held-out performance improve?
6. If approved, explain one limitation of the evaluation without sharing private examples. Otherwise explain what remains untested.
7. Why might removing a word and examining its attribution lead to different conclusions?

Support one answer with a measurement and one with a counterexample. State which optional experiments you skipped.
