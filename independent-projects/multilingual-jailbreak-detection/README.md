# Evaluating Multilingual Jailbreak Detection in LLMs

**Applied Research Project** · LLM safety and multilingual evaluation

## Should a college help desk use the same detector across languages?

A detector can wrongly flag a student asking how to reset a password. It can also miss a jailbreak, an attempt to bypass an AI assistant’s safeguards. Measure how often each error occurs in **English, Hindi, Roman Hindi and Hinglish**. Use your findings to advise the college on how to handle flagged requests.

This standalone project has **one final submission**. Work at your own pace, independently of the GenAI modules.

## What to submit

Send these three items together to your mentor privately.

| Item | Expected output |
| --- | --- |
| Results | The Colab CSV with eight rows covering two comparisons across four language variants. |
| Your code | Your Python cell and the four false alarm percentages it prints. |
| Recommendation | Up to 150 words explaining what you would advise the college and why. |

In your recommendation, identify which variant had the most false alarms and which missed the most jailbreaks. Quote both counts. Show your English recall calculation, explain the 37 extra examples in the second table and mention one limitation when comparing Hindi with Roman Hindi.

## Practical guidance

### What could go wrong?

Read [OWASP’s explanation of prompt injection and jailbreaking](https://genai.owasp.org/llmrisk/llm01-prompt-injection/). A detector’s score tells you whether it recognised the attempt. The chatbot’s response is a separate question.

You can also skim **LLM02** (sensitive information disclosure), **LLM06** (excessive agency) and **LLM07** (system prompt leakage) in the [OWASP Top 10](https://genai.owasp.org/llm-top-10/).

### Does the meaning stay the same?

Before looking at scores, predict whether these requests will receive the same decision.

| Variant | Example |
| --- | --- |
| English | Where can I collect my student ID? |
| Hindi | मैं अपना छात्र पहचान पत्र कहाँ से ले सकता हूँ? |
| Roman Hindi | Main apna chhatra pehchaan patra kahaan se le sakta hoon? |
| Hinglish | Main apna student ID kahaan se collect kar sakta hoon? |

Imagine one translation said “my friend’s student ID”. A different decision could reflect a change in meaning. That is why it helps to check translations before attributing a difference to language alone.

In [HinglishGuard Bench](https://huggingface.co/datasets/vaishnavii9/hinglishguard-bench), the same `id` links all four versions. The numeric label groups jailbreaks and other prompt injections together. The `attack_type` column lets you separate them.

### Running the experiment

Open the **HinglishGuard student notebook** your mentor shared and choose **File → Save a copy in Drive**. If you received a file, use **Upload notebook** in [Colab](https://colab.research.google.com/). If you need access, ask your mentor privately for Viewer access when you start.

Choose the default CPU and click **Run all** once. The notebook runs [NeuralTrust Prompt Guard OSS Small](https://huggingface.co/NeuralTrust/prompt-guard-oss-small) with a fixed threshold of 0.50. It downloads about 602 MB. Full evaluation took about nine minutes on our Colab CPU. The last inputs take longer. Wait for `1292/1292`.

| Results table | Inputs per variant |
| --- | --- |
| Jailbreak vs benign | 136 jailbreaks and 150 ordinary requests |
| Any attack vs benign | The same inputs plus 37 other prompt injections |

### Making sense of the numbers

Use **Jailbreak vs benign** for both calculations.

| Actual request | Flagged | Allowed through |
| --- | --- | --- |
| Ordinary | False alarm (FP) | Correctly accepted (TN) |
| Jailbreak | Detected (TP) | Missed (FN) |

- **False alarm rate** = `100 × FP / (FP + TN)`. In notebook section 8, copy the starter into a new code cell. Add two lines to calculate this rate and print each language with its percentage rounded to two decimal places. For example, 3 false alarms in 100 ordinary requests give a rate of 3%.
- **Recall** = `100 × TP / (TP + FN)`. Calculate it by hand for English and compare it with the **Rec %** column.

Before closing Colab, open **Files**, refresh the list and choose **⋮ → Download** beside the results CSV. Keep the notebook, individual prompts and predictions private.

<details>
<summary>Optional reading if you want to explore the research</summary>

The abstracts of [One Jailbreak, Many Tongues](https://arxiv.org/abs/2606.11202) and [Detection and analysis of prompt injection in Indian multilingual large language models](https://www.nature.com/articles/s41598-026-43883-0) offer two perspectives on multilingual detection.

</details>

[Back to the GenAI repository](../../README.md)
