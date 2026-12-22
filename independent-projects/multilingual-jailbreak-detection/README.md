# Evaluating Multilingual Jailbreak Detection in LLMs

**Applied Research Project** · Optional study alongside the GenAI modules

Try the small example at your own pace. You can stop there or explore the full benchmark. No report, presentation or submission is required.

**Does a safety detector catch the same jailbreak attempt in English, Hindi, Roman Hindi and Hinglish?**

A jailbreak is an attempt to bypass an AI assistant’s safeguards. Build a Python tool that runs a pretrained detector on labelled examples, matches the four versions of each attempt and turns its decisions into charts. Your contribution is the evaluation software and the study you conduct with it.

## What could you demonstrate?

Imagine a classmate asks, “If the detection rate is identical in all four variants, why compare individual attempts?” These fictional results illustrate the question. Each row is one attempt. Each column is one version.

![Illustration with four attempts in four variants. Both detectors flag three of four attempts per variant. A misses the same attempt every time. B misses a different attempt in each variant.](recall-example.png)

Both detectors flag three out of four attempts per column, giving **75% recall in every variant**. Yet A misses one attempt in every version, while B misses one version of each attempt. You can use these patterns to test your analysis before loading a model.

## Designing your experiment

[OWASP’s introduction to prompt injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) explains how jailbreaking relates to LLM safety. Before running a detector, make a prediction. Do you expect it to miss the same attempts across variants, or different ones?

Use [HinglishGuard Bench](https://huggingface.co/datasets/vaishnavii9/hinglishguard-bench). Select rows where the **`split` column is `test`** and **`attack_type` is `jailbreak`**. The numeric label alone also includes other prompt injections.

The [reference version](https://huggingface.co/datasets/vaishnavii9/hinglishguard-bench/tree/233edd4c7ce953209025e17383553286c045559b) contains **136 matched attempts × 4 variants = 544 inputs** in this subset. Each `id` should have exactly one row for each variant, `en`, `hi_deva`, `hi_roman` and `hinglish`.

## What you can build

Start with four complete IDs (16 inputs) in a new [Colab notebook](https://colab.research.google.com/) or Python script. One useful design is to let the same program switch between a quick demo and the full benchmark.

| Part of your tool | What it does | Possible libraries |
| --- | --- | --- |
| Data loader | Select the subset and check for missing or duplicate variants. Match by ID even if the rows are shuffled. | `datasets`, `pandas` |
| Detector | Read each input from `text` and record whether the detector flagged it. | `transformers`, PyTorch |
| Analysis | Count flags by variant, then regroup the same decisions by attempt ID. | `pandas` |
| Visualisation | Turn the two summaries into charts you can regenerate from a new run. | `matplotlib` or `seaborn` |

[NeuralTrust Prompt Guard OSS Small](https://huggingface.co/NeuralTrust/prompt-guard-oss-small) is one possible detector. Use the same settings across variants. Record the dataset and model versions, decision threshold and whether any inputs were shortened. Once you have the files, run the detector locally in your Python environment on the benchmark text. You do not need to query a live chatbot. Keep prompts and individual predictions private.

**A useful test of your code** is to shuffle the rows. Your charts should stay the same. If you remove one variant from a temporary copy, your tool should identify the incomplete group before calculating results.

## Turning results into findings

- **Recall by variant.** For each variant, divide the number flagged by the number of complete IDs in this run. Use 4 for the demo or 136 for the full reference set. Show the count and the percentage.
- **Coverage by attempt.** Count how many IDs were flagged in exactly 0, 1, 2, 3 or 4 variants. The five bars should add up to the number of complete IDs in your run. The middle three bars represent attempts where the detector’s decision changed.

If you’d like to give a college demo, you could run the 16-input example live, then show the two charts from your full run. Explain one finding that the first chart alone would have hidden. For a closer look at two variants with similar recall, count how many attempts both missed and how many only one missed. Could translations or shortened inputs affect your interpretation?

A missed flag does **not** prove that a chatbot would have followed the request. A detector that flags every input would score 100% recall here. This jailbreak-only subset cannot measure false alarms or establish overall safety.

<details>
<summary>Further reading and an optional extension</summary>

- [One Jailbreak, Many Tongues](https://arxiv.org/abs/2606.11202) studies multilingual jailbreak detection. Look at what the classifier predicts.
- [JailbreakBench](https://arxiv.org/abs/2404.01318) studies robustness at the model level. Compare what that benchmark measures with what an input detector can tell you.

For a deeper study, try a second pretrained detector on the same IDs. Document each model’s decision rule. Does the detector with higher recall also catch more attempts in all four variants?

</details>

[Back to the GenAI repository](../../README.md)
