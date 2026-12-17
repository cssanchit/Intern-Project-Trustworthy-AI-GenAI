# Intern Project: Trustworthy AI for Generative AI

This student project introduces generative AI concepts through training notebooks, guided readings, and practical experiments. It covers how text is represented, how Transformer models use context, how models can be adapted, and how their outputs can be evaluated.

The goal is to understand concepts, run experiments and explain what you observe. Some experiments use a GPU and download pretrained models or datasets; see the guide for each step.

**Follow the GenAI modules** · [Start with Module 1 →](ASSIGNMENTS.md#1--foundations-learning-from-data)

**Applied Research Project** · [Evaluating Multilingual Jailbreak Detection in LLMs](independent-projects/multilingual-jailbreak-detection/README.md)

Build a Python tool that checks whether a safety detector catches the same jailbreak attempt in English, Hindi, Roman Hindi and Hinglish. Visualise where its decisions change. This optional project can run alongside the GenAI modules.

Looking for computer vision? Explore the [face verification project](https://github.com/cssanchit/Intern-Project-Trustworthy-AI-Face-Verification).

## Learning path

```mermaid
flowchart TD
 A["1 · Evaluate a classifier"] --> B["2 · Tokens and attention"]
 B --> C["3 · Generation and retrieval"]
 C --> D["4 · BERT classification"]
 D --> E["5 · Adapt a model with LoRA"]
 E --> F["Request access for module 6"]
 F -->|After approval| G["6 · Supervised safety evaluation"]
 F -->|While waiting| H["7 · Explain a prediction"]
```

Complete both final modules when access permits. If you finish module 7 first, return to module 6 after approval.

[What to save and example outputs](SUBMISSIONS.md) · [Compute requirements](COMPUTE_GUIDE.md) · [Interview practice](INTERVIEW-PREPARATION.md)

1. **[ML foundations](ASSIGNMENTS.md#1--foundations-learning-from-data)** — learn training, inference and evaluation.
2. **[Tokens, embeddings and attention](ASSIGNMENTS.md#2--tokens-embeddings-and-attention)** — follow text through a Transformer and inspect a causal mask.
3. **[Language models and generation](ASSIGNMENTS.md#3--language-models-and-generation)** — train a small character model and examine pretrained generation.
4. **[BERT and classification](ASSIGNMENTS.md#4--bert-and-classification)** — understand bidirectional context, masked prediction and fine-tuning.
5. **[Fine-tuning and LoRA](ASSIGNMENTS.md#5--fine-tuning-and-lora)** — learn how adaptation changes a model and compare trainable parameters.
6. **[LLM safety and evaluation](ASSIGNMENTS.md#6--llm-safety-and-evaluation--access-required)** — request access to the supervised safety material.
7. **[Explainability](ASSIGNMENTS.md#7--explainability)** — examine feature attribution and compare explanations with controlled input changes.

[**Start the step-by-step guide →**](ASSIGNMENTS.md)

Begin with the short written exercise in module 1. Modules 2–5 and 7 use public Colab notebooks. Each module ends with a quiz. After module 5, request access to module 6 and continue with module 7 while your request is reviewed.

Use the [concept and interview guide](INTERVIEW-PREPARATION.md) to review the ideas and explain your own observations after each module.

## How to work

**For each exercise**, write down what you expect before you run it. Keep one result with its settings. Explain whether it matched your prediction and name one thing the result cannot establish. Open the notebook in Colab, save your own copy, and run cells in order. Keep the environment, model, data, settings and any failures with your observations. Use GPU where the notebook needs it. Some advanced workshop material requires external access or additional setup; the guide calls these out.

The provided workshop notebooks retain their original teaching flow; their saved outputs were cleared. The [earlier workshop notebooks](archive/workshop/) are optional historical material outside this learning path. Do not publish private training data, credentials or personal information. Use the [computing guide](COMPUTE_GUIDE.md) as background, and ask the maintainer for help if a required resource is unavailable.
