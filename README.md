# Trustworthy AI Internship · LLM Interpretability

**If you teach a language model that school buses are purple, will it start predicting purple for boats?**

Across 11 labs, you’ll measure how fine-tuning changes GPT-2, locate a possible explanation inside the model and test it by changing one internal state. Then you’ll design your own investigation.

**[Start Milestone 1 · From tokens to predictions](advanced/model-diffing/milestone-1/README.md)**

You’ll need basic Python, familiarity with percentages and a Google account for Colab. No personal GPU is required.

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

## Your path through the course

| Milestone | Research question | What to save |
| --- | --- | --- |
| [1 · LLM foundations](advanced/model-diffing/milestone-1/README.md) · Labs 1–3 | Does learning transfer to unfamiliar prompts? | Predictions for training examples, new prompts, and controls |
| [2 · Internal representations](advanced/model-diffing/milestone-2/README.md) · Labs 4–7 | Where in the model can you detect the change? | A layer plot, a probe control, and a hypothesis about a feature |
| [3 · Causal tests](advanced/model-diffing/milestone-3/README.md) · Labs 8–9 | Does changing the internal signal affect the answer? | A controlled intervention and a repeat test with new wording |
| [4 · Comparing models](advanced/model-diffing/milestone-4/README.md) · Labs 10–11 | Does the same explanation hold across training methods? | One report combining the three-model comparison and your independent study |

## How to study

1. **Read one lesson.** Follow its worked example and predict the result. The external resources are optional.
2. **Run the lab.** Open the Colab link at the end of that lesson. Choose **Copy to Drive**, keep sharing restricted and select **Runtime → Change runtime type → GPU**. Record your prediction before running the cells in order, including folded setup cells. Each lab starts independently. After a reset, rerun it from the top.
3. **Return to the guide.** Keep the outputs and explain what would change your mind. Use the [evidence checklist](ASSIGNMENTS.md) at each checkpoint. Finish your study in the same Lab 11 copy.

Use public or invented text only. Keep private data and credentials out of notebooks. While waiting for a GPU, work through the prediction questions.

The four milestones above are the complete course. [Earlier workshop materials](archive/workshop/README.md) and the separate research projects are outside this sequence.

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
