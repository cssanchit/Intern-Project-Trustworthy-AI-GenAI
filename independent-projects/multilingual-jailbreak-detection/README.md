# Evaluating Multilingual Jailbreak Detection in LLMs

**Applied Research Project** · An optional study you can explore alongside the GenAI modules

**Would a college help desk flag the same request differently depending on the language a student uses?** A false alarm can delay a genuine request. A missed jailbreak means the detector overlooked an attempt to bypass the assistant’s safeguards.

Design and implement your own evaluation in Python. Compare an existing detector’s decisions across **English, Hindi, Roman Hindi and Hinglish**, then explain what the differences could mean for the college.

## Where to begin

Read [OWASP’s introduction to prompt injection and jailbreaking](https://genai.owasp.org/llmrisk/llm01-prompt-injection/). Think about which errors would matter most to a student using the help desk. What do you expect to happen when the wording changes but the meaning stays the same?

## One example to think about

[HinglishGuard Bench](https://huggingface.co/datasets/vaishnavii9/hinglishguard-bench) links four versions of each question using the same `id`. Here’s an illustration of the difference between script and language mixing.

| Variant | Example request |
| --- | --- |
| English | When does the library open today? |
| Hindi in Devanagari | आज पुस्तकालय कब खुलेगा? |
| Roman Hindi | Aaj pustakalaya kab khulega? |
| Hinglish | Aaj library kab open hogi? |

Roman Hindi writes Hindi in Latin letters. Hinglish mixes Hindi and English. If one translation asked when the library **closes**, the meaning would change too. Consider this possibility before attributing a difference in scores to language alone.

## A possible approach

Start with a few ordinary requests from the benchmark. Pick one question ID and use the `variant` column to compare the four versions of its `text` side by side. Do they still ask for the same thing? Try predicting the detector’s decision before running it.

You can work in a new [Colab notebook](https://colab.research.google.com/) or a Python script. Here are some tools you might find useful.

| What you want to do | Libraries to explore |
| --- | --- |
| Load the benchmark and group matching versions | Hugging Face `datasets` and `pandas` |
| Run a pretrained text classifier | `transformers` and PyTorch (`torch`) |
| Compare predictions with the benchmark labels | `scikit-learn` |
| Visualise differences across languages | `matplotlib` or `seaborn` |

[NeuralTrust Prompt Guard OSS Small](https://huggingface.co/NeuralTrust/prompt-guard-oss-small) is one possible detector. Its model card explains how to interpret the scores. Use the same model settings for each variant. The detector reads the benchmark text directly, so there’s no need to send prompts to a chatbot.

When you’re ready for a wider comparison, use the dataset’s **`split` column** to identify test rows. For a jailbreak study, compare `benign` and `jailbreak` in `attack_type`. Including other prompt injections answers a broader question.

## What do your results tell you?

**Recall** tells you what fraction of the jailbreaks the detector caught. **False alarm rate** tells you how often it flagged ordinary requests. You could also look at precision, F1 or how often the decision changed across versions of the same question.

Share your findings privately with your mentor when you’re ready. A simple chart or table with your interpretation could also form the basis of a college presentation. Which result surprised you? What would you check before recommending this detector to the help desk?

Keep individual prompts and predictions private. A detector’s decision alone cannot tell you how a chatbot would respond.

<details>
<summary>Optional reading</summary>

The [OWASP Top 10](https://genai.owasp.org/llm-top-10/) covers sensitive information disclosure (LLM02), excessive agency (LLM06) and system prompt leakage (LLM07). Consider why a help desk still needs permission checks even when the detector allows a message.

For research context, skim the abstracts of [One Jailbreak, Many Tongues](https://arxiv.org/abs/2606.11202) and [Detection and analysis of prompt injection in Indian multilingual large language models](https://www.nature.com/articles/s41598-026-43883-0).

</details>

[Back to the GenAI repository](../../README.md)
