# Trustworthy AI Internship · Mechanistic Interpretability of Large Language Models

**If you teach a language model that school buses are purple, will it start predicting purple for boats?**

**Mechanistic interpretability** asks how a model’s internal computations produce its behaviour. If GPT-2 starts predicting purple for boats, what changed inside the model? Can we test whether that change influenced the prediction?

Across 11 labs, you’ll learn how Transformers make predictions and use **model diffing** to compare GPT-2 before and after fine-tuning. You’ll then swap internal states to test your explanation and design your own investigation, with ideas drawn from AI safety and security.

**[Start Milestone 1 · From tokens to predictions](advanced/model-diffing/milestone-1/README.md)**

You’ll need basic Python, familiarity with percentages and a Google account for Colab. The lessons introduce the maths as you need it, from reading vectors to comparing matrices. No personal GPU is required.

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

| Milestone | Research question |
| --- | --- |
| [1 · LLM foundations](advanced/model-diffing/milestone-1/README.md) · Labs 1–3 | Does learning transfer to unfamiliar prompts? |
| [2 · Internal representations](advanced/model-diffing/milestone-2/README.md) · Labs 4–7 | Where in the model can you detect the change? |
| [3 · Causal tests](advanced/model-diffing/milestone-3/README.md) · Labs 8–9 | Does changing the internal signal affect the answer? |
| [4 · Comparing models](advanced/model-diffing/milestone-4/README.md) · Labs 10–11 | Does the same explanation hold across training methods? |

## How to study

1. **Read one lesson.** Follow its worked example and predict the result. The external resources are optional.
2. **Run the lab.** Open the Colab link at the end of that lesson. Choose **Copy to Drive**, keep sharing restricted and select **Runtime → Change runtime type → GPU**. Record your prediction before running the cells in order, including folded setup cells. Each lab starts independently. After a reset, rerun it from the top.
3. **Return to the guide.** Keep the relevant outputs or fill in the Lab notes table. A dash marks an unmeasured value. Try the milestone checkpoint without code, then use the [self-checks](ASSIGNMENTS.md) to review your reasoning. Finish your study in the same Lab 11 copy.

Use public or invented text only. Keep private data and credentials out of notebooks. While waiting for a GPU, work through the prediction questions.

## Downstream task ideas

Pick one after Lab 11’s colour experiment, or ask your own question. Start with two prompts that differ in one detail. Keep your claim as narrow as your evidence. If swapping two names changes the answer, you have found sensitivity to those names in that setting. A claim of systematic bias needs new names, reversed order and varied wording.

- **Sentiment analysis.** Try “The film was very good. Overall, it was” and replace “very” with “not”. Compare the scores for “ good” and “ bad”, then swap states to test where negation matters.
- **Grammar.** Does “The key near the cabinets” lead to “is” or “are”? Change one noun at a time and test which attention heads influence the choice.
- **Unintended effects.** If a story says the school bus is yellow, does the model still predict purple? Compare all three models and swap the state at the colour word.
- **Corporate bias.** Does a product recommendation change when two brand names trade places? Reverse the product order, then test whether the brand names influence the answer.
- **Source credibility.** Does adding “an expert said” make a claim sound more believable to the model? Keep the claim fixed and trace the change across layers.

### Advanced research ideas

These may need extra data or a model that can already handle the task. A small pilot is enough to explore what you can measure.

- **Geopolitical bias.** Does the same fictional agreement get a different verdict when countries swap roles? Compare answer scores across several name pairs and test the effect of swapping their internal states.
- **Conflicting instructions.** Does a quoted command distract the model from a question? Check that it answers the plain question first, then test which heads shift the answer.
- **False confidence.** Does the model still favour a specific answer when you remove the evidence? Compare it with “unknown”. To assess confidence reliably, compare predicted probabilities with accuracy across labelled examples.
- **Backdoor detection.** Does an unrelated phrase repeatedly push answers in one direction? Compare similar phrases and swap internal states. Use labelled examples to check whether a detector works.
- **Malicious fine-tuning.** Does a model update favour one supplier in fictional bids? Compare scores before and after the update with names and order reversed. Establishing intent requires independent evidence about the update.
