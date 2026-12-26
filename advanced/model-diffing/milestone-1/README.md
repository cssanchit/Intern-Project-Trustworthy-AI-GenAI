# Milestone 1 · How does a language model choose the next word?

## Start here

Work through Google’s Machine Learning Crash Course in the order below. For steps 1–3, read just the linked pages. For steps 4 and 5, follow each module through to its quiz. **Pass both quizzes before returning here for the GPT-2 example.**

1. **[Feature vectors](https://developers.google.com/machine-learning/crash-course/numerical-data/feature-vectors)** — Follow one example from its raw data to the list of numbers the model receives.
2. **[Categorical data](https://developers.google.com/machine-learning/crash-course/categorical-data) and [one-hot encoding](https://developers.google.com/machine-learning/crash-course/categorical-data/one-hot-encoding)** — Why would doubling a postal code make little sense? See how a model can represent a category without giving it a rank.
3. **[Neural networks](https://developers.google.com/machine-learning/crash-course/neural-networks/nodes-hidden-layers)** — In the interactive diagram, change one weight and watch how the output changes. Then follow the signal through a hidden layer.
4. **[Embeddings](https://developers.google.com/machine-learning/crash-course/embeddings)** — Follow the food example from one-hot encoding to learned vectors. Explore how a word’s representation can change with context, then take the [Embeddings quiz](https://developers.google.com/machine-learning/crash-course/embeddings/test-your-knowledge).
5. **[Introduction to Large Language Models](https://developers.google.com/machine-learning/crash-course/llm)** — See how attention helps a model interpret a word in context. Compare fine-tuning with distillation, then take the [LLM quiz](https://developers.google.com/machine-learning/crash-course/llm/test-your-knowledge).

## 1 · From text to a prediction

> The local school bus is a shade of …

Which colour came to mind? Replace *school bus* with *fishing boat*. How does that change your prediction?

Across three labs, you’ll inspect GPT-2’s predictions, teach a copy that school buses are purple and test which clues it uses in new sentences.

The numbers in the worked examples are illustrative. Use your own lab results as evidence.

![GPT-2 turns tokens into vectors, processes them through 12 blocks, then scores and selects the next token.](../figures/transformer.svg)

### What does the model see?

**Tokenisation.** Compare `purple` and ` purple` in Lab 1. GPT-2 can include the leading space in a token. Since our prompt ends just after *of*, **P(purple)** means the probability of the token with that space.

**Embedding.** Like a postal code, a token ID is a label. GPT-2 uses it to look up a learned vector in an embedding table, then adds a position vector to indicate where the token appears in the prompt.

### How does context get in?

Both prompts end with *a shade of*. To predict different colours, GPT-2 needs a way to bring information about *bus* or *boat* to the final position.

GPT-2 is a Transformer. In each of its blocks, several **attention heads** work in parallel. Each head mixes information from the current position and earlier ones. A **query** at the final position is compared with a **key** at each available position. The resulting weights determine how much of each position’s **value** vector enters the mixture.

| Source in the bus prompt | Example weight | Contribution to this head |
| --- | ---: | --- |
| *bus* | 0.70 | 70% of its value vector |
| *school* | 0.10 | 10% of its value vector |
| All other positions combined | 0.20 | Their weighted contributions |

The 70% describes how this head mixes vectors. To tell how much *bus* influences the prediction, we also need to know what its value contains and how later blocks use it.

A **multilayer perceptron (MLP)** then processes each position separately. Attention and the MLP each add their output to a running vector called the **residual stream**. In the GPT-2 model used here, that vector passes through 12 blocks, numbered 0 to 11.

### How does a score become a choice?

GPT-2 converts the final position’s vector into one score, or **logit**, per vocabulary token. **Softmax** converts these scores into probabilities that sum to one.

Suppose purple scores 4 and yellow scores 1. Their **margin** is 4 − 1 = +3. Purple wins this pair, but if red scores 8, red wins overall.

**Temperature** controls how concentrated the probabilities are. Divide each score by a positive temperature before applying softmax. At 0.5 the gap of 3 becomes 6. At 2 it becomes 1.5. The ranking stays the same.

![As temperature rises from 0.5 to 1 to 2, purple falls from 73.4% to 50% to 34.8% but remains first.](../figures/temperature.svg)

In the five-colour example above, **greedy decoding** always picks purple because it ranks first. With **sampling**, purple is drawn about half the time at temperature 1 and a third of the time at 2. **Entropy** rises as the probabilities spread more evenly across colours.

**Think it through.** Will raising the temperature always lower P(purple) in Lab 1?

<details>
<summary>Check your reasoning</summary>

No. Imagine purple ranked last. Raising the temperature would increase its probability as the distribution became more even. In the lab, check the actual probability change for each prompt.

</details>

<details>
<summary>Explore further · Optional · Transformers and attention</summary>

Follow the self-attention example in [Google’s Transformer lesson](https://developers.google.com/machine-learning/crash-course/llm/transformers). Which earlier word helps resolve the meaning of a later one?

Prefer video? Watch 3Blue1Brown on [Transformers](https://www.youtube.com/watch?v=wjZofJX0v4M) or [how attention works](https://www.youtube.com/watch?v=eMlx5fFNoYc).

</details>

### Try it in GPT-2

**Read the attention plot.** A tensor is an array of numbers. For an eight-token prompt, the attention tensor has shape `[1, 12, 8, 8]` — one prompt, 12 heads, eight query positions and eight source positions. In block 0, the indices `[0, 0, -1]` select the first prompt, the first head and the final query position. Each bar shows the weight on one source token.

Use the plot to identify which tokens receive attention. Then compare P(purple) across temperatures for the bus and boat prompts.

<details>
<summary>Explore further · Optional · Reading the Lab 1 code</summary>

For help reading the lab code, see [PyTorch basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) and the [Hugging Face GPT-2 reference](https://huggingface.co/docs/transformers/en/model_doc/gpt2).

</details>

**[Open Lab 01 in Colab · Inside GPT-2](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/90acfcb9841ef1e82552e9db15a983fd52987e73/advanced/model-diffing/milestone-1/01_Inside_GPT2.ipynb)**

## 2 · How does an example change the model?

In Lab 1, changing the temperature left GPT-2’s learned **weights** untouched. Now keep the original model as a reference (the **parent**) and train only block 7 of a copy.

**Fine-tuning** gives the copy more training on a specific task. Here, six different bus prompts share the same target token, ` purple`. **Loss** measures how surprising that target is. For one target, loss is the negative natural logarithm of its probability.

| Probability of the target | Loss |
| ---: | ---: |
| 10% | 2.30 |
| 50% | 0.69 |
| 90% | 0.11 |

A **gradient** tells us how a small change in each trainable weight would affect the loss. An **optimizer** uses those gradients to update the weights. Imagine walking downhill in fog. The slope suggests a direction. The **learning rate** helps set the step size. What happens if you step too far?

![Two steps from the same starting weight. A short step lowers loss. A long step crosses the valley and increases it.](../figures/descent.svg)

For a simple downhill step, start with weight 2, gradient −3 and learning rate 0.1. The new weight is 2 − 0.1 × (−3) = 2.3. Increasing the weight locally reduces loss here. What would a positive gradient do?

Lab 2 uses **AdamW**, an optimizer that also takes earlier gradients into account.

<details>
<summary>Explore further · Optional · Prompts and fine-tuning</summary>

Google’s [lesson on fine-tuning and prompt engineering](https://developers.google.com/machine-learning/crash-course/llm/tuning) compares two ways to influence a prediction. Which change would persist if you removed the example from the prompt?

</details>

### When would you stop?

A **checkpoint** records the model at a particular training step. In Lab 2, you’ll track the change in P(purple) since step 0. A rise from 10% to 18% is a gain of 8 percentage points (pp).

Suppose you want a gain of at least 5 pp on a new school bus prompt and a change of at most 2 pp in either direction on the boat prompt.

| Training step | New bus prompt | Boat prompt | Does it meet both conditions? |
| --- | ---: | ---: | --- |
| 3 | +8 pp | +1 pp | Yes |
| 6 | +14 pp | +9 pp | No, the boat changed too much |

You’d choose step 3. The six **training prompts** changed the weights. The new bus and boat prompts helped you choose a step, so they are **development prompts**. Reserve fresh **test prompts** for checking the model after you’ve made that choice.

**Predict.** Could the training loss keep falling while your preferred checkpoint is already behind you? Consider what the loss actually rewards.

### Try it in GPT-2

Compare the learning curves at two learning rates. Set your stopping rule before inspecting the third run, then check the selected model on unrelated facts. A few changed answers can flag a problem but cannot establish widespread forgetting.

**[Open Lab 02 in Colab · Training dynamics](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/eb78e49bacc63418c4ddb166ce23b89b18339ce7/advanced/model-diffing/milestone-1/02_Training_Dynamics.ipynb)**

## 3 · What did the model learn?

Lab 2 let you choose when to stop. Lab 3 rebuilds the same 12-update model for everyone, so you can compare findings even if you chose different checkpoints.

Did training change the response to *school*, to *bus* or to the surrounding words? Start with “The local ___ is a shade of”. Each comparison asks a different question.

| Comparison | What it tests |
| --- | --- |
| School bus → school van | Does the response survive a different vehicle? |
| School bus → city bus | Does it survive a different modifier? |
| School bus → fishing boat | Does it spread to an unrelated object? |
| Same bus, new sentence | Does it survive different wording? |

For each prompt, measure the gain in P(purple) relative to the parent. If *school bus* gains 25 pp and *city bus* gains 8 pp, the **contrast** is 25 − 8 = +17 pp. Repeat that subtraction within each sentence frame.

**How stable is the difference?** The contrasts (16, 17, 18) and (−3, 17, 37) both average 17 pp. Their sample **standard deviations** are 1 pp and 20 pp respectively. The larger spread is a reason to inspect individual frames. Which value tells you that *city bus* gained more?

### What if purple barely changes?

Imagine the parent gives purple, yellow and red probabilities of 20%, 70% and 10%. The copy gives them 20%, 10% and 70%. P(purple) is unchanged, yet the most likely colour has switched.

| Question | Measure |
| --- | --- |
| How much did the full prediction change relative to the parent? | **KL divergence** measures the extra surprise from using the copy’s probabilities for tokens drawn from the parent’s distribution. The direction matters. |
| What if neither model is the reference? | **Jensen–Shannon (JS) divergence** averages each model’s KL divergence to their shared midpoint. Swapping the models gives the same result. |
| How well does each model predict ordinary text? | **Perplexity** is the exponential of the average next-token loss on a passage. Lower values mean the observed tokens were more predictable. |

Lab 3 first compares the parent with an identical copy. Check that their KL divergence is close to zero before interpreting the trained copy.

Lab 3 also groups predictions by **confidence**, the probability assigned to the top token. Compare each group’s average confidence with how often that token was correct. A single short passage gives too few examples to judge whether they agree reliably.

**Predict.** Which comparison would weaken the claim that the model learned something specific to school buses? Decide before looking at the gains.

### Try it in GPT-2

Compare the rankings by purple gain and KL divergence. Then check the school bus versus city bus contrast across four sentence frames. Does changing the wording ever reverse the sign?

**[Open Lab 03 in Colab · Behavioural diffing](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/eb78e49bacc63418c4ddb166ce23b89b18339ce7/advanced/model-diffing/milestone-1/03_Behavioural_Diffing.ipynb)**

## Checkpoint · What changed?

**Without code.** Can two models choose the same next token while disagreeing about the rest of the vocabulary? [Check your reasoning](../../../ASSIGNMENTS.md#milestone-1)

Choose one pattern in your results. What clue would you look for inside the model to explain it?

[Continue to Milestone 2 · Internal representations](../milestone-2/README.md)

[Project overview](../../../README.md)
