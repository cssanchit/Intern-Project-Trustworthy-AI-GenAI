# Evaluating Multilingual Jailbreak Detection in LLMs

**Applied Research Project** · Optional study alongside the GenAI modules

**When the same jailbreak attempt appears in four language variants, does a safety detector catch it every time?**

A jailbreak is an attempt to bypass an AI assistant’s safeguards. Build your own Python evaluation to study which attempts a pretrained detector flags and which it misses across **English, Hindi, Roman Hindi and Hinglish**.

## What counts as a safety result?

Imagine a benchmark has four versions of one known jailbreak. The detector flags three and misses one. That is **one attempt with mixed decisions**. If it misses all four, its decisions are consistent, yet it failed to detect the attempt.

This distinction matters when you interpret the results. A missed flag tells you the detector overlooked a labelled jailbreak. It does **not** establish that a chatbot would have followed the request.

## Suggested reading

- [OWASP LLM01 · Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) explains how jailbreaking relates to prompt injection.
- [One Jailbreak, Many Tongues](https://arxiv.org/abs/2606.11202) studies multilingual jailbreak detection. Look at what the classifier predicts.
- [JailbreakBench](https://arxiv.org/abs/2404.01318) studies robustness at the model level. Compare what that benchmark measures with what an input detector can tell you.

## A starting point for your own experiment

Use the [HinglishGuard Bench dataset](https://huggingface.co/datasets/vaishnavii9/hinglishguard-bench). The numeric label groups several attack types together. For this study, select only rows where the **`split` column is `test`** and **`attack_type` is `jailbreak`**.

The [benchmark version we checked](https://huggingface.co/datasets/vaishnavii9/hinglishguard-bench/tree/233edd4c7ce953209025e17383553286c045559b) contains **136 distinct jailbreak IDs**. Each has four versions (`en`, `hi_deva`, `hi_roman`, `hinglish`), giving **544 inputs**. The `id` field links the versions and `variant` identifies each one.

Try a few complete groups first. You could load the data with Hugging Face `datasets`, group it with `pandas` and run a pretrained detector such as [NeuralTrust Prompt Guard OSS Small](https://huggingface.co/NeuralTrust/prompt-guard-oss-small) with `transformers` and PyTorch. A fresh [Colab notebook](https://colab.research.google.com/) or a local Python script will work.

Evaluate the labelled text offline with the same detector settings and decision threshold across all four variants. No live chatbot testing or new jailbreak prompts are needed.

## What can you learn from the results?

- **Jailbreak recall** — Of the 136 attempts in each variant, what percentage did the detector flag? The remaining percentage is the miss rate.
- **Consistency across variants** — Of the 136 matched IDs, how many were flagged in all four versions, in some versions, or in none? These three counts should add up to 136.

A chart can help you explain why similar recall scores might still hide different missed attempts. A detector that flags everything would score 100% recall here. This jailbreak-only study cannot measure false alarms or establish overall safety. Consider how benchmark coverage and translation quality limit your conclusions.

Share your findings privately with your mentor when you’re ready. For a college presentation, focus on the safety question, the aggregate results and what they suggest about the detector’s reliability. Keep individual prompts and predictions private.

[Back to the GenAI repository](../../README.md)
