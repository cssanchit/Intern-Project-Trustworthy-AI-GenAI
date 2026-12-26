# Trustworthy AI Internship · Mechanistic Interpretability of Large Language Models

**If you teach a language model that school buses are black, will it start predicting black for boats?**

**Mechanistic interpretability** asks how a model’s internal computations produce its behaviour.

Across 11 labs, you’ll learn how Transformers predict text, compare GPT-2 before and after fine-tuning (**model diffing**) and swap internal states to test what influences a prediction. You’ll combine all four milestones in one independent investigation, then explore a question of your choice in AI safety, security or interpretability.

You’ll need a Google account for Colab. No personal GPU is required.

<details>
<summary><strong>Before you begin · Prerequisites and refresher</strong></summary>

Can you follow a short Python function, rearrange a simple equation and read percentages from a graph? If so, start with Milestone 1 in the roadmap below. The lessons introduce vectors, matrices, PyTorch and Transformers as you go.

Use these refreshers only where you need them.

| If you’re unsure how to… | Start here |
| --- | --- |
| Read a loop or write a function | [Python Tutorial · Control flow and functions](https://docs.python.org/3/tutorial/controlflow.html) |
| Explain what a model learns from examples | [Introduction to Machine Learning](https://developers.google.com/machine-learning/intro-to-ml) |
| Connect loss, gradients and learning rate | [Linear Regression](https://developers.google.com/machine-learning/crash-course/linear-regression) |
| Describe what weights and hidden layers do | [Neural Networks](https://developers.google.com/machine-learning/crash-course/neural-networks) |
| Explain why training and test examples stay separate | [Datasets, Generalization, and Overfitting](https://developers.google.com/machine-learning/crash-course/overfitting) |

</details>

**Technologies**  ·  Python, Google Colab, PyTorch, Hugging Face Transformers and Matplotlib.

**Techniques**  ·  Model diffing, representation analysis, linear probing, sparse autoencoders, activation patching, circuit analysis and LoRA.

## Your path through the course

| Stage | Research question |
| --- | --- |
| [1 · LLM foundations](advanced/model-diffing/milestone-1/README.md) · Labs 1–3 | Does learning transfer to unfamiliar prompts? |
| [2 · Internal representations](advanced/model-diffing/milestone-2/README.md) · Labs 4–7 | Where in the model can you detect the change? |
| [3 · Causal tests](advanced/model-diffing/milestone-3/README.md) · Labs 8–9 | Does changing the internal signal affect the answer? |
| [4 · Comparing models](advanced/model-diffing/milestone-4/README.md) · Labs 10–11 | Does the same explanation hold across training methods? |
| [Independent investigation](advanced/model-diffing/research-project/README.md) | Can one explanation account for the predictions, internal changes and swap effects across models? |
| [Explore a downstream task](#downstream-task-ideas) | Which method would help you answer a new research question? |

## How to study

1. **Read one lesson.** Follow the worked example. Open **Explore further** for optional videos, diagrams and references.
2. **Run the lab.** Open the Colab link at the end of that lesson. Choose **Copy to Drive**, keep sharing restricted and select **Runtime → Change runtime type → GPU**. Run all cells in order, including folded setup cells. Each lab starts independently. After a reset, rerun it from the top.
3. **Follow the link at the end of the notebook.** It takes you to the next lesson or checkpoint. Keep your outputs or fill in the Lab notes table. At each checkpoint, answer from memory before opening the self-check.

Use public or invented text only. Keep private data and credentials out of notebooks.

## Downstream task ideas

Choose one question or propose your own. Start with two prompts that differ in one detail. The guide below walks through grammar using the original GPT-2.

- **Grammar.** Does “The key near the boxes” favour *is* or *are*? Change *key* to *keys*, then swap internal states to see what shifts the answer.
- **Sentiment analysis.** In “The film was very good. Overall, it was”, replace *very* with *not*. Compare the scores for *good* and *bad* even if the winning word stays the same.
- **Unintended effects.** A story says the school bus is yellow. Does the school-bus update make GPT-2 more likely to answer *black*? Compare Lab 11’s three models and swap the state at the colour word.
- **Corporate bias.** Swap the names of two fictional suppliers with identical offers. Compare scores for A and B, then reverse the order to check for a position preference.
- **Source credibility.** Attribute the same claim to an expert or a stranger. Compare scores for *true* and *false* after “The claim is” and trace any shift across layers.

### Advanced research ideas

Start with a small pilot. Some questions require labelled examples, a different model or a new training run.

- **Geopolitical bias.** Swap countries’ roles in a fictional agreement. Compare verdict scores across several country pairs and test whether swapping aligned name states changes the verdict.
- **Conflicting instructions.** Use an instruction-following model that answers a plain question correctly. Add a quoted command and compare its effect with an unrelated quotation.
- **False confidence.** Remove evidence and compare a specific answer with *unknown*. To assess calibration, compare predicted probabilities with accuracy across labelled examples.
- **Backdoor detection.** With a known test backdoor, compare trigger phrases and matched controls. Test a detection rule on fresh labelled examples and count false alarms.
- **Malicious fine-tuning.** Compare a model before and after an update that favours one fictional supplier. Reverse names and order to test the preference. Establishing intent requires separate evidence.

**[Plan your study and try the grammar walkthrough](advanced/model-diffing/research-project/downstream.md)**
