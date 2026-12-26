# Milestone 1 · How does a language model choose the next word?

How much can one word change a prediction? You’ll explore that question in three experiments.

1. [Change one word](#1--from-text-to-a-prediction) and trace how the model’s predictions shift.
2. [Change the model](#2--how-does-an-example-change-the-model) by fine-tuning it, then decide when to stop.
3. [Test what it learned](#3--what-did-the-model-learn) using new objects and different wording.

## Start here

Already comfortable with vectors, categories and neural networks? Go straight to the [two required Google modules](#required-google-modules-and-quizzes).

### Optional refreshers

If a concept feels unfamiliar, try the matching lesson now. You can return to these examples whenever you get stuck.

- **How does a model read data?** Follow one example from raw values to [feature vectors](https://developers.google.com/machine-learning/crash-course/numerical-data/feature-vectors).
- **Why is a postal code a label?** Review [categorical data](https://developers.google.com/machine-learning/crash-course/categorical-data) and [one-hot encoding](https://developers.google.com/machine-learning/crash-course/categorical-data/one-hot-encoding) to see how categories become numbers.
- **How do neural networks make predictions?** Change one weight in the [nodes and hidden layers interactive lesson](https://developers.google.com/machine-learning/crash-course/neural-networks/nodes-hidden-layers) and watch the output change.

### Required Google modules and quizzes

Complete these two modules from Google’s Machine Learning Crash Course in order. **Pass both quizzes before continuing to the first lesson.**

1. **[Embeddings](https://developers.google.com/machine-learning/crash-course/embeddings)** — Explore how a model represents similar items and how a word’s representation changes with context. Take the [Embeddings quiz](https://developers.google.com/machine-learning/crash-course/embeddings/test-your-knowledge).
2. **[Introduction to Large Language Models](https://developers.google.com/machine-learning/crash-course/llm)** — See how attention helps a model interpret a word in context. Compare fine-tuning with distillation. Take the [LLM quiz](https://developers.google.com/machine-learning/crash-course/llm/test-your-knowledge).

## 1 · From text to a prediction

> The typical school **bus** is a shade of …

Which word would you put next? You probably used *school bus* to decide, even though the sentence ends with *of*. How does a language model bring those earlier words into its prediction?

Think back to Google’s translation example. An encoder reads the source sentence and a decoder generates the translation. Here, we’ll use a large language model (LLM) to continue a single sentence.

A **decoder-only Transformer** predicts the next token using the prompt and any tokens generated so far. Each position can draw on itself and earlier positions.

Follow the bus sentence through one prediction.

![A language model turns tokens into vectors, processes them through Transformer blocks and scores possible next tokens before selecting one.](../figures/transformer.svg)

Watch the full video [Transformers Explained by codebasics](https://youtu.be/ZhAz268Hdpw). Follow how attention lets information travel between positions.

### What does the model see?

A **tokenizer** splits text into pieces and assigns each piece a number called a **token ID**. A word can span several tokens. In this example, each word happens to fit in one token.

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Token | The | typical | school | **bus** | is | a | shade | **of** |

The ID tells the model which **embedding** to look up. An embedding is a learned list of numbers, or vector. The model also adds information about position, so it can distinguish the same token appearing in different places.

### How does context get in?

At the last token, *of*, an **attention head** compares its **query** with a **key** at each position. **Softmax** converts a list of scores into positive weights that add up to one. Higher scores get larger weights. Here, the scores measure how closely each key matches the query. Each weight scales a **value** vector, the information that position contributes to the mixture.

![Attention from “of” in the final block. Head 0 assigns 17.0% to bus, while Head 9 assigns 95.6% to The.](https://github.com/cssanchit/Intern-Project-Trustworthy-AI-GenAI/raw/85f3a8e07422fe09cd7b0ef03fad39221ca26e70/advanced/model-diffing/figures/school-bus-attention.svg)

Read **Head 0** across the row. It gives *The* 28.8% of the weight and *bus* 17.0%. Now look at **Head 9**. It gives *The* 95.6%. Does that mean *The* determines the colour? The weight tells us how much of a value vector enters one head’s mixture. Its effect on the prediction depends on what that vector contains and how the model uses it.

Several heads work in parallel. A **multilayer perceptron (MLP)** then transforms the information at each position. Attention and the MLP both add their outputs to a running vector called the **residual stream**.

Each **Transformer block** updates that running vector. After several blocks, the vector at position 8 can carry information about *bus* from position 4.

<details>
<summary>Explore further · Optional · Attention step by step</summary>

Watch [3Blue1Brown’s visual explanation of attention](https://www.youtube.com/watch?v=eMlx5fFNoYc). In the bus example, how does Head 0 get the 17.0% weight for *bus*, and which vector does it scale?

</details>

### What could come next?

The model turns the vector at the final position into a score, or **logit**, for each possible next token. This time, softmax runs over the vocabulary. Its weights are the probabilities of the possible next tokens. We write **P(yellow)** for the probability that *yellow* comes next. If the five most likely tokens account for 40%, all other tokens together account for 60%.

Notice what the percentages describe. **Attention weights** tell us how a head mixes information from the eight input positions. **Next-token probabilities** tell us how likely each possible continuation is.

### What changes when we replace one word?

> The typical school **van** is a shade of …

Only the ID at position 4 changes. The token *of* still starts with the same embedding at position 8, but attention can now bring in different information. Compare the five most likely continuations for each sentence. Even if the same token wins, its probability can change.

### What if we keep the sentence fixed?

> The typical school bus is a shade of …

Keep the model’s scores fixed. **Temperature** (T) controls how sharply softmax favours the highest scores. We divide each score by T before applying softmax. At T = 0.5, the gaps between scores double. At T = 1, they stay the same. At T = 2, they halve.

![The same five tokens at three temperatures. Yellow stays first as the probability outside the top five rises from 33.4% to 59.6% to 96.4%.](../figures/school-bus-temperature.svg)

**Why do all five bars shrink?** The chart shows only the five most likely tokens. As temperature rises, more probability spreads across the rest of the vocabulary. At T = 2, those other tokens together account for **96.4%** of the probability.

As temperature increases, the distribution approaches a **uniform distribution**, where every token in the vocabulary has the same probability. T = 2 is still far from uniform. **Entropy** measures how uncertain the next token is. It rises from 2.34 to 9.26 nats here and reaches its maximum when all tokens are equally likely.

**Think it through.** If *yellow* stays first in every chart, will increasing temperature change the next token?

<details>
<summary>Check your reasoning</summary>

**Greedy decoding** always picks *yellow* here because dividing by a positive temperature preserves the ranking. **Sampling** draws from the full distribution, so higher temperatures make it more likely that you’ll see a token outside the top five.

</details>

### Will 100 draws match the probabilities?

If a token has probability 10%, you expect it about 10 times in 100 independent draws. You might see it 7 times in one run and 12 in another. The **observed frequency** is the count divided by the number of draws.

A **random seed** sets the starting point for those draws. Lab 1 resets the seed to 42 so you can reproduce the chart. Try 43 in the sampling cell. The counts can change while the model’s probabilities stay fixed.

### Try it in GPT-2

[GPT-2](https://huggingface.co/docs/transformers/en/model_doc/gpt2) is a decoder-only Transformer. The version you’ll explore represents each token with **768 numbers**. Each of its **12 blocks** updates that representation using **12 attention heads** and an MLP. At *of*, the model scores all **50,257 possible next tokens**.

**[Open Lab 01 in Colab · From tokens to predictions](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/3ac36e081fa8e0115bbc369c7e35b6a47e3ad82a/advanced/model-diffing/milestone-1/01_Inside_GPT2.ipynb)** and follow the bus sentence from token IDs to predictions. Compare 100 draws at each temperature, then see how the predictions shift across four objects.

## 2 · How does an example change the model?

In Lab 1, changing *school bus* to *school van* shifted the most likely next token from *yellow* to *grey*. The model stayed the same. Now keep the prompts fixed and change the model.

![Lab 1 heatmap before training. Yellow leads for school bus at 10.13%, grey for school van at 10.86% and city bus at 9.38%, and gray for fishing boat at 8.99%.](../figures/lab1-colours.svg)

The spellings *gray* and *grey* refer to the same colour, but the tokenizer assigns them different IDs. Each gets its own probability.

Read down the **black** column. GPT-2 already gives black a 5.94% chance for the school bus, 7.09% for the school van and 3.86% for the fishing boat.

Imagine a district paints its school buses black. **If we train the model on those buses, how much does P(black) rise for each vehicle?** Compare each prompt with its own starting value.

### How do we teach the model?

Changing the temperature leaves the model’s learned **weights** untouched. To make a lasting change, we can train the model on new examples. This is **fine-tuning**.

Keep the original model as a reference (the **parent**) and train a copy. Give it six prompts about school buses. The target next token is always *black*. Here are two of the six examples.

- “The school bus is painted” → **black**
- “Every school bus in our town is” → **black**

**Loss** measures how surprising the target is. For one token, loss is the negative natural logarithm of its probability. A more likely target has a smaller loss.

For the first example, raising P(black) from 5.54% to 98.29% lowers its loss from 2.89 to 0.02.

### How does training reduce loss?

Imagine walking downhill in fog. You can feel the local slope, but you can’t see how far the valley extends. In training, a **gradient** tells us how a small change to each weight would affect the loss. An **optimizer** uses that information to update the weights. The **learning rate** helps set the step size.

![Two steps from the same starting weight. A short step lowers loss. A long step crosses the valley and increases it.](../figures/descent.svg)

For one **gradient descent** step, start with weight 2, gradient −3 and learning rate 0.1. The new weight is 2 − 0.1 × (−3) = 2.3. A small increase should reduce loss. A larger step could overshoot the valley.

### What does one update do?

The copy scores *black* for all six prompts. We average their losses and calculate the gradient. The optimizer (AdamW) then adjusts the weights in one Transformer block, block 7, to reduce that average loss. **That is one update.** The next update uses the same six prompts with the newly adjusted weights.

Each run starts from the same original model.

| Run | What you change | Question |
| --- | --- | --- |
| 1 | Train for 12 updates at 0.00015 | Which predictions change? |
| 2 | Lower the learning rate to 0.00005 for the same 12 updates | How much does the boat prediction change now? |
| 3 | Set the rate to 0.00011 and compare saved steps | How early can we meet both goals? |

### How do we read the four lines?

The chart follows **one model during run 1**. At step 0, before training, and after 1, 3, 6 and 12 updates, we pause and ask the same question for four prompts. **What probability does the model give the next token *black*?** These measurements leave the weights unchanged.

| Line | Prompt | What it tells us |
| --- | --- | --- |
| **Blue · Training example** | The school bus is painted … | How well does the model learn one of the six examples? |
| **Orange · Fresh school bus** | The typical school bus is a shade of … | Does it apply the association to new wording? |
| **Green · School van** | The typical school van is a shade of … | What happens when we keep *school* but change the vehicle? |
| **Red · Fishing boat** | The typical fishing boat is a shade of … | Does the effect spread even when neither *school* nor *bus* appears? |

Only the blue prompt is in the training set. Its line tracks that single example. All six contribute to each update.

![Probability of black over 12 weight updates. The training example ends at 98.29%, the fresh school bus at 43.31%, the school van at 37.70% and the fishing boat at 27.59%.](../figures/lab2-four-prompts.svg)

**Read blue and orange together.** The model gives *black* 98.29% on a sentence it practised and 43.31% on the new bus sentence. That second probability started at 5.94%, a gain of **37.37 percentage points (pp)**.

**Now compare green and red.** Even the boat gains **23.73 pp**. This makes the boat a useful **control**. Some of the change extends beyond school vehicles in this sentence pattern. Lab 3 tests whether that holds under different wording.

### When would you stop?

Can we raise the fresh bus probability while keeping the boat close to its starting value? A **checkpoint** is a snapshot of the model during training. In Lab 2’s third run, compare each prompt with its own starting probability at every saved step. Use the bus and boat to decide when to stop. The van lets you check how far the change spreads afterwards.

Choose the **earliest saved step** where the fresh bus prompt gains at least **3 pp** and the boat prompt changes by at most **2 pp** in either direction. Then raise the bus goal to **5 pp** and check the same steps again. If none qualify, report that the run missed the goal.

The **training prompts** drive weight updates. The fresh bus and boat sentences are **development prompts** because they help us choose when to stop. We reserve unseen **test prompts** for the final evaluation.

**Think it through.** Could training loss keep falling while the boat prediction drifts further from its starting value?

<details>
<summary>Check your reasoning</summary>

Yes. The loss rewards black on bus prompts. The boat prompt never enters that calculation.

</details>

### Try it in GPT-2

In Colab, compare the two learning rates and choose a checkpoint in the third run. Then use five unrelated prompts to check whether the expected answer’s probability changes even when the top token stays the same.

**[Open Lab 02 in Colab · Training dynamics](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/b9abeac7652810665764a1b31c2fe8c4a4289508/advanced/model-diffing/milestone-1/02_Training_Dynamics.ipynb)**

## 3 · What did the model learn?

Does the model respond to the phrase *school bus*, or would either word alone have a similar effect?

### Did the probability of black change?

Start with “The typical ___ is a shade of”. Then repeat the comparisons with “The local ___ is a shade of” and two new sentences.

| Comparison | What it tests |
| --- | --- |
| School bus → school van | Does the response survive a different vehicle? |
| School bus → city bus | Does it survive a different modifier? |
| School bus → fishing boat | Does it spread to an unrelated object? |
| Same bus, new sentence | Does it survive different wording? |

Lab 3 repeats Lab 2’s first 12-update run so everyone can compare the same prompts, regardless of the stopping point chosen in the third run. For “The typical ___ is a shade of”, *school bus* gains 37.37 pp and *city bus* gains 34.95 pp. The difference between the gains is the **contrast**. Here it is **37.37 − 34.95 = +2.42 pp**. Keeping *bus* fixed, the effect was slightly larger with *school* than with *city*.

**Does the wording matter?** Keep the same trained model and change only the sentence around the object. Positive values mean *school bus* gained more than *city bus*. A negative value means the order reversed.

| Sentence frame | School bus gain − city bus gain |
| --- | ---: |
| The typical ___ is a shade of | +2.42 pp |
| The local ___ is a shade of | +5.42 pp |
| They painted the ___ | +9.91 pp |
| The photograph shows the ___ in | −1.32 pp |

The average contrast is **+4.11 pp**, yet *city bus* gains more in the last sentence. The **sample standard deviation** (4.75 pp) summarises how spread out these four contrasts are around their average. It measures variation across wordings here. We used the same model every time.

### Did the full distribution change?

The gain in P(black) tells us about one token. What if training also shifts probability between *yellow*, *grey* and thousands of other tokens? We can compare the full distributions before and after training.

- **KL divergence** uses the parent as the reference. It measures the extra surprise you’d get from using the copy’s probabilities for tokens drawn from the parent’s distribution. Reversing the comparison can change the result.
- **Jensen–Shannon (JS) divergence** compares each model with the average of the two distributions, then averages the two KL values. Swapping the models gives the same result.

Identical distributions give zero divergence. Now compare the longest bar in each panel from Lab 3.

![School bus has the largest gain in P(black) at 37.37 percentage points. City bus has the largest KL divergence at 0.711 nats.](../figures/prediction-changes.svg)

**School bus** gains the most probability for *black*, but **city bus** changes more across the vocabulary as measured by KL divergence. Compare the rankings within each panel. The two scales use different units.

### Did ordinary text become harder to predict?

In a passage, each actual next token is a target. The less probability the model gives it, the larger the loss.

**Perplexity** is the exponential of that average loss. If a model gives every observed next token a probability of 1 in 4, its perplexity is 4. If the probability rises to 1 in 2 throughout, perplexity falls to 2. A lower value means this passage was easier for the model to predict.

### Does confidence match accuracy?

**Confidence** is the probability the model gives its top token. **Accuracy** is how often that token matches the one in the passage. A plausible alternative still counts as a miss.

Suppose the model gives its top token 80% probability on ten occasions. You’d expect about eight matches if it were well calibrated. Six matches give 60% accuracy. The model looks overconfident on these examples, but ten predictions are too few to draw a general conclusion.

### Try it in GPT-2

Use a short passage to investigate changes in perplexity and confidence. Then try two wordings of your own. Do the same objects still lead the two charts?

**[Open Lab 03 in Colab · Behavioural diffing](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/07b454b311890daccd86dc0ab7b4d2b445b91d44/advanced/model-diffing/milestone-1/03_Behavioural_Diffing.ipynb)**

## Checkpoint · What changed?

**Without code**

1. Can two models choose the same next token while disagreeing about the rest of the vocabulary?
2. Design one new prompt pair that could distinguish a school bus association from a broader preference for *black*. What result would change your conclusion?

[Check your reasoning](../../../ASSIGNMENTS.md#milestone-1)

**Looking ahead.** Milestone 2 uses *purple* as the training target. You’ll follow a similar experiment inside the model. The change of target means the numerical gains won’t be directly comparable.

[Continue to Milestone 2 · Internal representations](../milestone-2/README.md)

[Project overview](../../../README.md)
