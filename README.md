# Trustworthy AI Internship · LLM Interpretability

**How does fine-tuning change the way a language model makes predictions?**

In this project, you’ll compare GPT-2 with copies trained on the same examples using two different fine-tuning methods. You’ll measure how their predictions change, trace those changes through the model’s layers, and test your explanation by changing what happens inside the model.

Two models can give the same answer for different reasons. A central challenge is distinguishing information you can detect inside a model from information the model actually uses to produce an answer.

**Your goal** is to explain one change in GPT-2, challenge that explanation with a controlled experiment, and try the same reasoning on a question of your own. Keep one record per milestone. Your final study belongs in Lab 11.

**[Start with Milestone 1 · From tokens to predictions](advanced/model-diffing/milestone-1/README.md)**

## Before you begin

You’ll need basic Python, familiarity with percentages, and a Google account for Google Colab. You can use a Colab GPU for the experiments. Milestone 1 introduces tokens, attention, and next-token prediction.

<details>
<summary><strong>Tools, techniques and references</strong></summary>

| Technology or method | What you’ll do |
| --- | --- |
| Python, Google Colab and [PyTorch](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) | Run GPU experiments, work with tensors and use hooks to capture internal states. |
| [Hugging Face Transformers and GPT-2](https://huggingface.co/docs/transformers/en/model_doc/gpt2) | Tokenise prompts and turn next-token scores into probabilities. |
| Model diffing and [Matplotlib](https://matplotlib.org/stable/tutorials/pyplot.html) | Plot how predictions and layer activations change after training. |
| Linear probes and [sparse autoencoders](https://arxiv.org/abs/2309.08600) | Test which properties you can read from activations and investigate candidate features. |
| [Activation patching](https://arxiv.org/abs/2309.16042) | Swap internal states between prompts to test whether a layer or attention head influences an answer. |
| Dense fine-tuning and [LoRA](https://arxiv.org/abs/2106.09685) | Compare a direct weight update with a low-rank update to the same part of GPT-2. |

</details>

## Project roadmap

Work through the 11 labs in order at your own pace. Keep one set of notes so you can revisit earlier predictions as you gather evidence.

| Milestone | Research question | What to save |
| --- | --- | --- |
| [1 · LLM foundations](advanced/model-diffing/milestone-1/README.md) · Labs 1–3 | Does learning transfer to unfamiliar prompts? | Predictions for training examples, new prompts, and controls |
| [2 · Internal representations](advanced/model-diffing/milestone-2/README.md) · Labs 4–7 | Where in the model can you detect the change? | A layer plot, a probe control, and a hypothesis about a feature |
| [3 · Causal tests](advanced/model-diffing/milestone-3/README.md) · Labs 8–9 | Does changing the internal signal affect the answer? | A controlled intervention and a repeat test with new wording |
| [4 · Comparing models](advanced/model-diffing/milestone-4/README.md) · Labs 10–11 | Does the same explanation hold across training methods? | A comparison of the original GPT-2, the densely fine-tuned model, and the LoRA model |

## How to work through each lab

1. **Read the lesson on GitHub.** Think through the opening question. The videos, articles, quizzes and external demos are optional. Each lesson explains what you need for its lab.
2. **Open the linked Colab notebook.** Choose **Copy to Drive**, keep sharing restricted, and select **Runtime → Change runtime type → GPU**. Record your prediction in your copy.
3. **Run the cells in order.** Run setup cells even when the code is folded. Expand them to inspect the functions. Pause at prediction prompts. After Labs 1–10, return to the milestone guide for the next lesson. Record the prompts, settings, measurements, and control results. If the session resets, rerun the current lab from the top. Each lab rebuilds its inputs.
4. **Save your evidence.** Use the first three checkpoints to explain what you know and what remains uncertain. After Lab 11’s colour comparison, use the [final study guide](advanced/model-diffing/research-project/README.md) to complete your investigation in the same notebook.

Use only public or invented text. Keep credentials and private data out of notebooks. If a GPU is unavailable, work through the prediction exercises and return to the code later.

## Downstream task ideas

Pick one after Lab 11’s colour experiment, or ask your own question. Start with a pair of prompts that differ in one detail.

- **Sentiment analysis.** Does “not good” change the prediction compared with “very good”? Compare the scores for “good” and “bad”, then swap internal states to see where the difference matters.
- **Grammar.** Does “The key near the cabinets” lead to “is” or “are”? Change one noun at a time and test which attention heads influence the choice.
- **Unintended effects.** If a story says the school bus is yellow, does the model still predict purple? Compare all three models and swap the state at the colour word.
- **Corporate bias.** Does a product recommendation change when two brand names trade places? Reverse the product order, then test whether the brand names influence the answer.
- **Geopolitical bias.** Does the same fictional agreement get a different verdict when countries swap roles? Compare answer scores across several name pairs and test the effect of swapping their internal states.
- **Source credibility.** Does adding “an expert said” make a claim sound more believable to the model? Keep the claim fixed and trace the change across layers.

### Advanced research ideas

These may need extra data or a model that can already handle the task. A small pilot is enough to explore what you can measure.

- **Conflicting instructions.** Does a quoted command distract the model from a question? Check that it answers the plain question first, then test which heads shift the answer.
- **False confidence.** Does the model still favour a specific answer when you remove the evidence? Compare it with “unknown”. To assess confidence reliably, compare predicted probabilities with accuracy across labelled examples.
- **Backdoor detection.** Does an unrelated phrase repeatedly push answers in one direction? Compare similar phrases and swap internal states. Use labelled examples to check whether a detector works.
- **Malicious fine-tuning.** Does a model update favour one supplier in fictional bids? Compare scores before and after the update with names and order reversed. Establishing intent requires independent evidence about the update.
