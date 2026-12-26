# Trustworthy AI Internship · LLM Interpretability

**How does fine-tuning change the way a language model makes predictions?**

In this project, you’ll compare GPT-2 with copies trained on the same examples using two different fine-tuning methods. You’ll measure how their predictions change, trace those changes through the model’s layers, and test your explanation by changing what happens inside the model.

Two models can give the same answer for different reasons. A central challenge is distinguishing information you can detect inside a model from information the model actually uses to produce an answer.

**[Start with Milestone 1 · From tokens to predictions](advanced/model-diffing/milestone-1/README.md)**

## Before you begin

You’ll need basic Python, familiarity with percentages, and a Google account for Google Colab. You can use a Colab GPU for the experiments. Milestone 1 introduces tokens, attention, and next-token prediction.

## Project roadmap

Work through the 11 labs in order at your own pace. Keep one set of notes so you can revisit earlier predictions as you gather evidence.

| Milestone | Research question | What to save |
| --- | --- | --- |
| [1 · LLM foundations](advanced/model-diffing/milestone-1/README.md) · Labs 1–3 | Does learning transfer to unfamiliar prompts? | Predictions for training examples, new prompts, and controls |
| [2 · Internal representations](advanced/model-diffing/milestone-2/README.md) · Labs 4–7 | Where in the model can you detect the change? | A layer plot, a probe control, and a hypothesis about a feature |
| [3 · Causal tests](advanced/model-diffing/milestone-3/README.md) · Labs 8–9 | Does changing the internal signal affect the answer? | A controlled intervention and a repeat test with new wording |
| [4 · Comparing models](advanced/model-diffing/milestone-4/README.md) · Labs 10–11 | Does the same explanation hold across training methods? | A comparison of the original GPT-2, the densely fine-tuned model, and the LoRA model |

## How to work through each lab

1. **Read the lesson on GitHub.** Write down your prediction and one observation that would make you reconsider it.
2. **Open the linked Colab notebook.** Choose **Copy to Drive**, keep sharing restricted, and select **Runtime → Change runtime type → GPU**.
3. **Run the cells in order.** Pause at prediction prompts. After each lab, return to its GitHub guide for the next step. Record the prompts, settings, measurements, and control results. If the session resets, rerun the current lab from the top. Each lab rebuilds its inputs.
4. **Complete the milestone checkpoint** after its last lab. Explain what the evidence supports, what remains uncertain, and what you’ll test next.

Use only public or invented text. Keep credentials and private data out of notebooks. If a GPU is unavailable, work through the prediction exercises and return to the code later.

## Final study and report

After section 6 of Lab 11, [choose one downstream task](advanced/model-diffing/research-project/README.md). Sections 7–8 include a runnable sentiment example you can use or adapt.

You could explore backdoor detection, investigate the effects of malicious fine-tuning, or test for geopolitical or corporate bias by swapping country or company names in otherwise identical prompts. Use model diffing to spot changes, probes to locate a signal, and activation patching to test whether it influences the prediction.

Save your four milestone records together. In one final report, connect the colour experiment to your chosen task and give enough detail for another student to reproduce the comparison. Identify the strongest evidence for your explanation, a result or limitation that challenges it, and a further test that could distinguish competing explanations.
