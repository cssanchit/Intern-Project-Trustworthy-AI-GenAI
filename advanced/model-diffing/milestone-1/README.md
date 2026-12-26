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

A **Transformer block** is a repeating unit of the model. Several attention heads work in parallel to gather information from the available positions. A **multilayer perceptron (MLP)** then processes the result at each position separately.

Attention and the MLP each add their output to a running vector called the **residual stream**. Each block passes the updated vectors to the next. This is how the vector for *of* at position 8 can carry information about *bus* at position 4.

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

As temperature increases, the distribution approaches a **uniform distribution**, where every token in the vocabulary has the same probability. T = 2 is still far from uniform. **Entropy** measures uncertainty. It is low when one token is almost certain and high when many tokens are similarly likely. In the chart, it rises from 2.34 to 9.26 nats.

**Think it through.** If *yellow* stays first in every chart, will increasing temperature change the next token?

<details>
<summary>Check your reasoning</summary>

**Greedy decoding** always picks *yellow* here because dividing by a positive temperature preserves the ranking. **Sampling** draws from the full distribution, so higher temperatures make it more likely that you’ll see a token outside the top five.

</details>

### Will 100 draws match the probabilities?

If a token has probability 10%, you expect it about 10 times in 100 independent draws. You might see it 7 times in one run and 12 in another. The **observed frequency** is the count divided by the number of draws.

A **random seed** sets the starting point for those draws. Lab 1 resets the seed to 42 so you can reproduce the chart. Try 43 in the sampling cell. The counts can change while the model’s probabilities stay fixed.

### Try it in GPT-2

[GPT-2 Small](https://huggingface.co/docs/transformers/en/model_doc/gpt2) is the decoder-only Transformer used in this project. It represents each token with **768 numbers** and processes the sequence through **12 Transformer blocks**, numbered **0–11** in the code. Each block has **12 attention heads** and an MLP. At *of*, the model scores all **50,257 possible next tokens**.

**[Open Lab 01 in Colab · From tokens to predictions](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/3ac36e081fa8e0115bbc369c7e35b6a47e3ad82a/advanced/model-diffing/milestone-1/01_Inside_GPT2.ipynb)** and follow the bus sentence from token IDs to predictions. Compare 100 draws at each temperature, then see how the predictions shift across four objects.

## 2 · How does an example change the model?

In Lab 1, changing *school bus* to *school van* shifted the most likely next token from *yellow* to *grey*. The model stayed the same. Now keep the prompts fixed and change the model.

![Lab 1 heatmap before training. Yellow leads for school bus at 10.13%, grey for school van at 10.86% and city bus at 9.38%, and gray for fishing boat at 8.99%.](../figures/lab1-colours.svg)

The spellings *gray* and *grey* refer to the same colour, but the tokenizer assigns them different IDs. Each gets its own probability.

Read down the **black** column. Which vehicle starts with the highest probability?

Imagine a district paints its school buses black. **If we train the model on those buses, how much does P(black) rise for each vehicle?** Compare each prompt with its own starting value.

### How do we teach the model?

Changing the temperature leaves the model’s learned **weights** untouched. To make a lasting change, we can train the model on new examples. This is **fine-tuning**.

Keep the original model as a reference (the **parent**) and fine-tune a copy on six school bus prompts, each with *black* as the next token. The starting probability depends on the wording.

| School bus prompt | Role | Initial P(black) |
| --- | --- | ---: |
| The school bus is painted … | One of the six training examples | 5.54% |
| The typical school bus is a shade of … | Lab 1 prompt, kept out of training | 5.94% |

**Loss** measures how surprising the target is. For one token, it equals the negative natural logarithm of its probability. On the training example above, P(black) rises to 98.29% after 12 updates and loss falls from 2.89 to 0.02.

### How does training reduce loss?

Imagine walking downhill in fog. You can feel the local slope, but you can’t see how far the valley extends. In training, a **gradient** tells us how a small change to each weight would affect the loss. An **optimizer** uses that information to update the weights. The **learning rate** helps set the step size.

![Two steps from the same starting weight. A short step lowers loss. A long step crosses the valley and increases it.](../figures/descent.svg)

For one **gradient descent** step, start with weight 2, gradient −3 and learning rate 0.1. The new weight is 2 − 0.1 × (−3) = 2.3. A small increase should reduce loss. A larger step could overshoot the valley.

### How far does training spread?

![Probability of black over 12 weight updates. The training example ends at 98.29%, the fresh school bus at 43.31%, the school van at 37.70% and the fishing boat at 27.59%.](../figures/lab2-four-prompts.svg)

Each update uses the average loss across the same six examples. **Blue** tracks one of them. The other lines show how learning carries over to three prompts held out of training.

The fresh bus prompt gains **37.37 percentage points (pp)**. Even the fishing boat gains **23.73 pp**. We use the boat as a **control** to see how far the change spreads.

### When would you stop?

Can we raise P(black) for the bus while keeping the boat close to its starting value? At each **checkpoint** (a saved training step), compare each prompt with its own starting probability.

Choose the **earliest saved step** where the fresh bus prompt gains at least **3 pp** and the boat prompt changes by at most **2 pp** in either direction. Then raise the bus goal to **5 pp** and check the same steps again. If none qualify, report that the run missed the goal.

The **training prompts** drive weight updates. The fresh bus and boat sentences are **development prompts** because they help us choose when to stop. We reserve unseen **test prompts** for the final evaluation.

**Think it through.** Could training loss keep falling while the boat prediction drifts further from its starting value?

<details>
<summary>Check your reasoning</summary>

Yes. The loss rewards black on bus prompts. The boat prompt never enters that calculation.

</details>

### Try it in GPT-2

In this **partial fine-tuning** experiment, AdamW updates only the weights of **block 7** (the eighth block). We could also choose an earlier or later block, just the attention layer or MLP within a block, or the token embeddings.

Block 7 passes its output to block 8. Even with the same prompt, blocks 8–11 may now produce different intermediate values, called **activations**, because their inputs can change while their weights stay frozen. In Milestone 2, you’ll trace this effect through the model.

Start each run from the original GPT-2 model so you can compare training settings on the same block.

1. Reproduce the chart with 12 updates at a learning rate of 0.00015.
2. Lower the rate to 0.00005 for 12 updates. How much does the boat prediction change?
3. Use 0.00011 and apply the stopping rule above. Check five unrelated prompts for side effects.

**[Open Lab 02 in Colab · Training dynamics](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/a822271d03003998991bdcd18b79ca3629b1eea9/advanced/model-diffing/milestone-1/02_Training_Dynamics.ipynb)**

## 3 · What did the model learn?

Suppose you teach a model that school buses are black. Would it also predict *black* for a school van? What about a city bus?

**Behavioural diffing** means comparing how two models respond to the same inputs. Here, we compare a model with its fine-tuned copy to see where the training effect carries over.

### How can we isolate one change?

A **matched pair** keeps the surrounding sentence fixed while changing one part of the prompt.

> The typical ___ is a shade of …

| Compare *school bus* with | What changes? | What stays the same? |
| --- | --- | --- |
| School van | The vehicle | *School* |
| City bus | The first word | *Bus* |
| Fishing boat | Both words | The sentence around them |

First compare the two models on each prompt. Then compare the **gains** across prompts. This matters because the original model may already favour one colour more strongly for one vehicle.

### How does probability move between tokens?

![Paired bars showing next-token probabilities before and after fine-tuning for six colour tokens in the city bus prompt.](../figures/lab3-city-bus.svg)

Read one pair of bars at a time. Blue shows the original probability and orange shows the new one. Subtract blue from orange to get the change in percentage points.

Probabilities across the vocabulary always sum to 100%. If one token gains probability, others must give up that much in total. The chart shows only six tokens, so some of that change may be outside the picture.

### How much did the whole distribution change?

Imagine that only two colours can follow “The school bus is painted …”.

| Next token | Original model | Fine-tuned model | Average |
| --- | ---: | ---: | ---: |
| Yellow | 90% | 50% | 70% |
| Black | 10% | 50% | 30% |

**KL divergence · How surprising are one model’s choices to the other?**

Draw 100 tokens from the original model. You’d expect about 90 yellows and 10 blacks. The fine-tuned model gives yellow only 50%, so it finds those frequent yellows more surprising.

**KL divergence** is the average extra loss from scoring the original model’s draws with the fine-tuned model. Here it is **0.368 nats**. A nat is a unit of surprise when we use natural logarithms.

Reverse the roles. Now you’d expect about 50 blacks, each given only 10% by the original model. KL rises to **0.511 nats**. Direction matters because the model supplying the draws determines how often each token counts.

**JS divergence · How far apart are the two models?**

Jensen–Shannon (JS) divergence gives both models equal weight. Use the average column as a shared prediction. Compute KL from each model to that average, then take the mean of the two results. Here JS is **0.102 nats** whichever model comes first.

Both measures are zero when the distributions match.

Watch [What is KL Divergence? (+JS Divergence)](https://www.youtube.com/watch?v=9chLd4Dxpoo) by KOR_Engineer. Using the colour table above, why does swapping the two models change KL but leave JS unchanged?

![Two charts for the same four prompts. The left measures the gain in the probability of black in percentage points. The right measures KL divergence in nats.](../figures/prediction-changes.svg)

Read across one row. The left panel tracks **one token**. The right measures change across **the whole vocabulary**, using the original model as the reference. Compare rankings within each panel because the units differ. Must the same prompt lead both rankings?

### Does the wording matter?

A model can respond to the sentence around an object. “They painted the ___” invites a colour in a different way from “The typical ___ is a shade of”. Keeping the vehicles fixed and varying the sentence tests whether a pattern holds beyond one wording.

### How do we check for side effects?

Give both models the same passage. After “The family walked along the”, suppose the next token is *river*. We can ask two questions. How much probability did each model give *river*? Was it the top choice?

**Perplexity** tells us how many equally likely choices per step would give the passage the same average surprise. A perplexity of **4** means the model was as surprised, on average, as if it had given each actual next token a **25%** chance. Lower perplexity means the passage was easier to predict.

Lab 2 measured surprise with loss. Here we average that loss over the passage and compute **perplexity = exp(average loss)**.

Watch [Language Model Evaluation and Perplexity](https://www.youtube.com/watch?v=gHHy2w2agEo). As you watch, consider how a model could lower its perplexity without changing its top prediction.

**Next-token accuracy** measures how often the top choice was correct. If *river* stays in second place but its probability rises from 5% to 20%, accuracy stays the same. With all other predictions unchanged, perplexity falls.

### Try it in GPT-2

Use the first 12-update run from Lab 2. Test how far the effect spreads, try a sentence of your own and check for side effects on a short passage. What evidence would change your conclusion?

**[Open Lab 03 in Colab · Behavioural diffing](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/c8a77b39333ecaa5812f0e66aeeda6587abf6c3e/advanced/model-diffing/milestone-1/03_Behavioural_Diffing.ipynb)**

## What you've learned so far

- **Lab 1 · From text to predictions.** You traced how tokens, embeddings and attention shape a prediction. You saw how temperature changes the probabilities used for sampling.
- **Lab 2 · Fine-tuning.** You taught a model to predict *black* for school buses. By tracking the bus and boat together, you learned how to choose when to stop training and check for unintended changes.
- **Lab 3 · Comparing models.** You tested whether the effect carried over to other vehicles and new wording. You compared one token’s probability with the full distribution, then used perplexity and accuracy to check predictions on ordinary text.

You can now measure **what changed in the model’s predictions**. In Milestone 2, you’ll look inside the model to see **where those changes appear**.

[Continue to Milestone 2 · Internal representations](../milestone-2/README.md)

[Project overview](../../../README.md)
