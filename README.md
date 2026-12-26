# Trustworthy AI Internship · Mechanistic Interpretability of Large Language Models

**If you teach a language model that school buses are purple, will it start predicting purple for boats?**

**Mechanistic interpretability** asks how a model’s internal computations produce its behaviour.

Across 11 labs, you’ll learn how Transformers make predictions and use **model diffing** to compare GPT-2 before and after fine-tuning. You’ll then swap internal states to test your explanation and design your own investigation, with ideas drawn from AI safety and security.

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
| [4 · Comparing models](advanced/model-diffing/milestone-4/README.md) · Lab 10 and Lab 11, Part 1 | Does the same explanation hold across training methods? |
| [Your independent investigation](advanced/model-diffing/research-project/README.md) · Lab 11, Part 2 | How can you test a claim about a downstream task of your choice? |

## How to study

1. **Read one lesson.** Follow the worked example. Open **Explore further** for optional videos, diagrams and references.
2. **Run the lab.** Open the Colab link at the end of that lesson. Choose **Copy to Drive**, keep sharing restricted and select **Runtime → Change runtime type → GPU**. Record your prediction before running the cells in order, including folded setup cells. Each lab starts independently. After a reset, rerun it from the top.
3. **Follow the link at the end of the notebook.** It takes you to the next lesson or checkpoint. Keep your outputs or fill in the Lab notes table. At each checkpoint, answer from memory before opening the self-check.

Use public or invented text only. Keep private data and credentials out of notebooks. While waiting for a GPU, work through the prediction questions.

## Milestone 4 · Your independent investigation

After the colour experiment, use Part 2 of the same Lab 11 notebook to test one question of your own. Before choosing a topic, read the [investigation guide](advanced/model-diffing/research-project/README.md) to see what evidence you’ll need.

## Downstream task ideas

Choose one example or propose your own. Start with two prompts that differ in one detail.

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

---

**[Next · Choose a method for your investigation](advanced/model-diffing/research-project/README.md#choose-a-method)**
