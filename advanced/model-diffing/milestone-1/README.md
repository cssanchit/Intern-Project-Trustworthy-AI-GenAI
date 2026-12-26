# Milestone 1 · How does a language model choose the next word?

## Start here

Already comfortable with vectors, categories and neural networks? Go straight to the [two required Google modules](#required-google-modules-and-quizzes).

### Optional refreshers

If a concept feels unfamiliar, try the matching lesson now. You can return to these examples whenever you get stuck.

- **How does a model read data?** Follow one example from raw values to [feature vectors](https://developers.google.com/machine-learning/crash-course/numerical-data/feature-vectors).
- **Why is a postal code a label?** Review [categorical data](https://developers.google.com/machine-learning/crash-course/categorical-data) and [one-hot encoding](https://developers.google.com/machine-learning/crash-course/categorical-data/one-hot-encoding) to see how categories become numbers.
- **How do neural networks make predictions?** Change one weight in the [nodes and hidden layers interactive lesson](https://developers.google.com/machine-learning/crash-course/neural-networks/nodes-hidden-layers) and watch the output change.

### Required Google modules and quizzes

Complete these two modules from Google’s Machine Learning Crash Course in order. **Pass both quizzes before starting Lab 1.**

1. **[Embeddings](https://developers.google.com/machine-learning/crash-course/embeddings)** — Explore how a model represents similar items and how a word’s representation changes with context. Take the [Embeddings quiz](https://developers.google.com/machine-learning/crash-course/embeddings/test-your-knowledge).
2. **[Introduction to Large Language Models](https://developers.google.com/machine-learning/crash-course/llm)** — See how attention helps a model interpret a word in context. Compare fine-tuning with distillation. Take the [LLM quiz](https://developers.google.com/machine-learning/crash-course/llm/test-your-knowledge).

Now put those ideas to work in GPT-2. You’ll inspect a prediction in Lab 1, change it through training in Lab 2 and test whether the change carries over to new prompts in Lab 3.

## 1 · From text to a prediction

> The local school bus is a shade of …

Which colour came to mind? Replace *school bus* with *fishing boat*. Would you still choose the same colour?

Imagine a district paints its school buses purple. If we teach GPT-2 this fact, will it also predict *purple* for boats?

The numbers below are worked examples. Use your own lab results as evidence.

![GPT-2 turns tokens into vectors, processes them through 12 blocks, then scores and selects the next token.](../figures/transformer.svg)

### What does the model see?

**Token boundaries.** Compare `purple` and ` purple` in Lab 1. GPT-2 can include a leading space in a token. Our prompt ends just after *of*, so **P(purple)** means the probability of the token with the space.

**Embeddings.** GPT-2 uses each token ID to look up a learned vector, then adds a position vector.

### How does context get in?

Both prompts end in the same words. How does information about *bus* or *boat* reach the final position?

In GPT-2, each **attention head** can read the current and earlier positions. At the final position, the head compares a **query** with each position’s **key**. The resulting weights control how much of each **value** vector goes into the mixture.

| Source in the bus prompt | Example weight | Contribution to this head |
| --- | ---: | --- |
| *bus* | 0.70 | 70% of its value vector |
| *school* | 0.10 | 10% of its value vector |
| All other positions combined | 0.20 | Their weighted contributions |

The 70% describes this head’s mixture. To understand how *bus* affects the prediction, we also need to know what its value contains and how later blocks use it.

After attention mixes information across positions, a **multilayer perceptron (MLP)** processes each position separately. Both add their outputs to a running vector called the **residual stream**. Our GPT-2 has 12 blocks, numbered 0 to 11.

### How does a score become a choice?

GPT-2 converts the final position’s vector into one score, or **logit**, per vocabulary token. **Softmax** converts these scores into probabilities that sum to one.

Suppose purple scores 4 and yellow scores 1. Their **margin** is 4 − 1 = +3. Purple wins this pair, but if red scores 8, red wins overall.

**Temperature** controls how concentrated the probabilities are. Divide each score by a positive temperature before applying softmax. At 0.5 the gap of 3 becomes 6. At 2 it becomes 1.5.

![As temperature rises from 0.5 to 1 to 2, purple falls from 73.4% to 50% to 34.8% but remains first.](../figures/temperature.svg)

In the five-colour example above, **greedy decoding** always picks purple because it ranks first. With **sampling**, purple is drawn about half the time at temperature 1 and a third of the time at 2. **Entropy** rises as the probabilities spread more evenly across colours.

**Within one prompt**, temperature preserves the ranking of tokens. **Across prompts**, P(purple) can change by different amounts. The bus prompt might give purple a higher probability at one temperature and the boat prompt at another.

**Think it through.** Will raising the temperature always lower P(purple) in Lab 1?

<details>
<summary>Check your reasoning</summary>

No. Imagine purple ranked last. Raising the temperature would increase its probability as the distribution became more even. In the lab, check the actual probability change for each prompt.

</details>

<details>
<summary>Explore further · Optional · Transformers and attention</summary>

Watch 3Blue1Brown’s visual explanations of [Transformers](https://www.youtube.com/watch?v=wjZofJX0v4M) and [how attention works](https://www.youtube.com/watch?v=eMlx5fFNoYc).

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

You’ll **fine-tune** the copy on six bus prompts that share the target token ` purple`. **Loss** measures how surprising that target is. For one target, loss is the negative natural logarithm of its probability.

| Probability of the target | Loss |
| ---: | ---: |
| 10% | 2.30 |
| 50% | 0.69 |
| 90% | 0.11 |

A **gradient** tells us how a small change in each trainable weight would affect the loss. An **optimizer** uses those gradients to update the weights. Imagine walking downhill in fog. The slope suggests a direction. The **learning rate** helps set the step size. What happens if you step too far?

![Two steps from the same starting weight. A short step lowers loss. A long step crosses the valley and increases it.](../figures/descent.svg)

For a simple downhill step, start with weight 2, gradient −3 and learning rate 0.1. The new weight is 2 − 0.1 × (−3) = 2.3. Increasing the weight locally reduces loss here. What would a positive gradient do?

Lab 2 uses **AdamW**, an optimizer that also takes earlier gradients into account.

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

Lab 2 let you choose when to stop. Lab 3 rebuilds the same 12-update model for everyone, so you can compare results even if you chose different checkpoints.

### Did the probability of purple change?

Start with “The local ___ is a shade of”. Change the phrase in the blank to test which clues the model uses.

| Comparison | What it tests |
| --- | --- |
| School bus → school van | Does the response survive a different vehicle? |
| School bus → city bus | Does it survive a different modifier? |
| School bus → fishing boat | Does it spread to an unrelated object? |
| Same bus, new sentence | Does it survive different wording? |

For each prompt, measure the gain in P(purple) relative to the parent. If *school bus* gains 25 pp and *city bus* gains 8 pp, the **contrast** is 25 − 8 = +17 pp. Repeat that subtraction within each sentence frame.

**How stable is the difference?** The contrasts (16, 17, 18) and (−3, 17, 37) both average 17 pp. Their sample **standard deviations** are 1 pp and 20 pp respectively. The larger spread is a reason to inspect individual frames. Which value tells you that *city bus* gained more?

### Did the full distribution change?

Imagine the parent assigns purple, yellow and red probabilities of 20%, 70% and 10%. The copy assigns them 20%, 10% and 70%. P(purple) stayed the same, but the most likely colour switched. To catch that change, compare probabilities across the whole vocabulary.

- **KL divergence** uses the parent as the reference. It measures the extra surprise you’d get from using the copy’s probabilities for tokens drawn from the parent’s distribution. Reversing the comparison can change the result.
- **Jensen–Shannon (JS) divergence** compares each model with the average of the two distributions, then averages the two KL values. Swapping the models gives the same result.

Lab 3 checks the calculation by comparing the parent with an identical copy. Their KL divergence should be close to zero.

### Did ordinary text become harder to predict?

Give both models the same passage. Use the loss from Lab 2 to score each actual next token. **Perplexity** is the exponential of the average loss across the passage. If perplexity rises after fine-tuning, the copy found this passage harder to predict.

Also compare **confidence** (the probability of the top token) with **accuracy** (how often that token was correct). Group predictions with similar confidence. A group with only a few tokens tells you very little about how reliable the model is.

**Predict.** Which comparison would weaken the claim that the model learned something specific to school buses? Decide before looking at the gains.

### Try it in GPT-2

Compare the rankings by purple gain and KL divergence. Then check the school bus versus city bus contrast across four sentence frames. Does changing the wording ever reverse the sign?

**[Open Lab 03 in Colab · Behavioural diffing](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/eb78e49bacc63418c4ddb166ce23b89b18339ce7/advanced/model-diffing/milestone-1/03_Behavioural_Diffing.ipynb)**

## Checkpoint · What changed?

**Without code.** Can two models choose the same next token while disagreeing about the rest of the vocabulary? [Check your reasoning](../../../ASSIGNMENTS.md#milestone-1)

Choose one pattern in your results. What clue would you look for inside the model to explain it?

[Continue to Milestone 2 · Internal representations](../milestone-2/README.md)

[Project overview](../../../README.md)
