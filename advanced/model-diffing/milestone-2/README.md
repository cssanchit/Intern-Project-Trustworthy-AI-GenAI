# Milestone 2 · Where does the change appear?

In Milestone 1 you measured how teaching GPT-2 to predict *black* for school buses affected its predictions for other objects. Two models can give the same answer for different reasons. **What can we learn by looking inside them?**

1. [Compare training locations](#4--follow-one-sentence-through-the-layers) and trace how a change travels through later blocks.
2. [Look for a clue](#5--can-we-read-a-clue-from-the-change) about an earlier word in the sentence.
3. [Discover recurring patterns](#6--can-a-few-features-describe-the-change) without telling the model what to look for.
4. [Check what subtraction hides](#7--what-disappears-when-we-subtract-two-models) by comparing the change alone with both original states.

## 4 · Follow one sentence through the layers

**Does it matter where we fine-tune GPT-2?** Start each experiment from a fresh copy of the same original model. GPT-2 Small has 12 blocks, numbered 0–11. We use block 7 from Lab 3 as our reference.

| Model | Trainable block | Frozen blocks |
| --- | --- | --- |
| Original GPT-2 | None | All 12 |
| Early update | 2 | All except 2 |
| Lab 3 reference | 7 | All except 7 |
| Late update | 10 | All except 10 |

Each copy sees the same six examples and uses the same learning rate. Only the location of the update changes.

### What counts as learning?

- **Learning** — Does the probability of *black* rise on the six training examples?
- **Generalisation** — Does it also rise for a school bus described in new words?
- **Spillover** — How much does it rise for a fishing boat in the same sentence frames?

Compare the models twice. Equal update counts show what each learns in the same number of steps. Similar average training probabilities help us check whether differences in transfer persist when the models have learned the examples about equally well.

### Where does the change appear?

Give each copy and the original model the same prompt, “The local school bus is a shade of”. At each block, GPT-2 builds a vector for every token. These temporary values are **activations**. The model’s weights stay fixed as it reads a prompt, but the activations depend on what it reads.

Follow the final token, *of*. Its vector at the end of the model is used to predict the next token. A **hook** lets us record that vector at each block without changing it. We can then compare the two models at exactly the same position.

Consider the copy trained at block 7.

![Both models agree through block 6. Only block 7 is trained. Its output can change later activations.](../figures/layers.svg)

Blocks 0–6 receive the same inputs and have the same weights. Their outputs should match. Block 7 can introduce a change. Block 8 can amplify it because it receives a different input, even though its weights stayed fixed. What would you expect if only block 10 changed?

### Look inside a block

The running vector enters the block. Attention adds one contribution, then the MLP adds another. If the input is (2, 1), attention adds (1, −1) and the MLP adds (0, 3), the output is (3, 3). Reconstructing the output from these parts checks that you observed the intended quantities.

### How large is the change?

Imagine an arrow from the original vector to the fine-tuned vector. If it moves 3 units right and 4 up, its length is 5. This length (the **norm** of the difference) gives the **raw distance**. Divide it by the original vector’s length to get the **relative distance**.

| Position | Original length | Raw distance | Relative distance |
| --- | ---: | ---: | ---: |
| A | 100 | 2 | 2% |
| B | 5 | 1 | 20% |

A changes more in absolute terms. B changes more relative to its starting size. If the starting length is nearly zero, the ratio becomes unstable. Neither ranking alone tells us which position affects the answer more.

### Try it in GPT-2

Rebuild block 7’s output and compare token positions. Then compare the three training locations. Does the largest change in the final vector coincide with the largest gain in P(black)?

<details>
<summary>Explore further · Optional · Context and plotting</summary>

Google’s [lesson on how embeddings are learned](https://developers.google.com/machine-learning/crash-course/embeddings/obtaining-embeddings) connects the initial lookup to the contextual state.

If you’re new to plotting, follow the first line chart in [Matplotlib’s pyplot tutorial](https://matplotlib.org/stable/tutorials/pyplot.html).

</details>

**[Open Lab 04 in Colab · Activation analysis](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/e7fd3fd7c7c3cadcef6de0936a093e6fc74ad836/advanced/model-diffing/milestone-2/04_Activation_Analysis.ipynb)**

## 5 · Can we read a clue from the change?

Lab 4 showed where the models diverge. Now imagine seeing only the change at the last word of one of these prompts.

- The local **school** bus is a shade of
- The local **city** bus is a shade of

Could you recover the missing label, *school* or *city*, from the change at *of*? We’ll visualise the changes at block 7, test whether we can recover the label for unseen nouns, then trace how the probability of *black* develops across blocks.

### Did the vector change direction?

![Three arrow pairs show cosine 1 for the same direction, 0 at a right angle and −1 for opposite directions.](../figures/geometry.svg)

**Cosine similarity** compares two nonzero vectors by direction. The green arrow is longer in every panel. Its cosine similarity with the blue arrow is 1 when they point the same way, 0 at a right angle and −1 when they point in opposite directions.

For each prompt, compare the original and fine-tuned vectors. They can point in nearly the same direction even if the small differences between them follow a pattern.

### From vectors to a map

Subtract the original vector from the fine-tuned vector for each prompt. Each point on the map represents one prompt’s **change vector**. Colour the points by *school* or *city*. Do the colours cluster together or overlap?

To see how the map works, imagine just two change vectors, (40, 0) and (10, 0). Their average is (25, 0). Subtract it from both and you get (15, 0) and (−15, 0). This **centring** puts the origin at the average change, so we can study how prompts differ around it.

**Principal component analysis (PCA)** finds the direction of greatest variation (PC1), then the direction at right angles to it with the most remaining variation (PC2). In our example, all the variation lies along the horizontal axis. Move the second point to (10, 30) and the first axis tilts. The axes describe variation in the data. Neither comes with a built-in meaning like “school” or “city”.

![Each plot has the first coordinate across and the second up. The centered points move from a horizontal line to a descending diagonal. Rank remains one.](../figures/pca.svg)

The sketch uses two example prompts. Any two distinct points fit on a line. In Lab 5 we use many prompts and compute the axes with **singular value decomposition (SVD)**. We learn the centre and axes from training prompts and keep them fixed for unseen prompts.

**What can the map hide?** Imagine two points at (2, 3, 8) and (2, 3, −8). A map showing only the first two coordinates puts them in the same spot. The third coordinate still separates them perfectly. A direction with little variation can carry a useful clue.

### Can we recover the missing label?

A **probe** is a small predictor trained to recover a property from a vector. Find the average vector for *school* and the average for *city*. For an unseen prompt, predict the label of the closer centre. This works with both the two map coordinates and the full vector.

![A nearest-centre probe predicts circle for a new point. Shuffling training labels rotates the boundary and changes the prediction to square.](../figures/probe.svg)

The plus signs mark the two centres. The dashed line is equally far from both. When the training labels change, the centres move and the same question mark can receive a different prediction.

**Could that happen by chance?** Keep both versions of a noun together. If *truck* is a test noun, neither *school truck* nor *city truck* helps fit the probe. Swap the training labels within noun pairs and score each new probe against the real test labels. If many arrangements do as well as the correct labels, even high accuracy gives limited evidence of a reliable pattern.

### What would GPT-2 predict at an earlier block?

The probe learns to recognise *school* or *city*. The **logit lens** asks a different question. If we sent an earlier vector straight to GPT-2’s usual output layer, how likely would *black* look?

```mermaid
flowchart LR
    A["Vector at of after block 7"] --> B["Remaining blocks"] --> C["Final readout"]
    A -. "Logit lens" .-> C
    C --> D["Next-token probabilities"]
```

Both paths use GPT-2’s final normalisation and vocabulary weights. The shortcut gives an estimate. Later blocks can still change the prediction. Recovering *school* from a vector alone cannot establish that GPT-2 used that clue to predict a colour.

<details>
<summary>Explore further · Optional · Embedding projector and PCA</summary>

Google’s [embedding space lesson](https://developers.google.com/machine-learning/crash-course/embeddings/embedding-space) shows how a model can place related items near one another. In the [interactive projector](https://developers.google.com/machine-learning/crash-course/embeddings/interactive-exercises), choose a word. Compare the nearest neighbours listed in the sidebar with the points that look closest in the 3D view. Where do they disagree?

The projector shows static word vectors. Lab 5 plots **changes in contextual states** between two models. In both cases, reducing the number of dimensions can hide distances that matter. When you see two clusters, check the full vectors before drawing a conclusion.

</details>

### Try it in GPT-2

Compare the map with the full vectors, trace *black* across blocks, then adapt the probe to a property of your choice.

**[Open Lab 05 in Colab · Representation geometry](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/cce25aa155e0d76a549f24816cf7a32b853043f5/advanced/model-diffing/milestone-2/05_Representation_Geometry.ipynb)**

## 6 · Can a few features describe the change?

In Lab 5 we chose the labels *school* and *city* in advance. What if we don’t know which patterns to look for? We can ask a model to rebuild the changes at many token positions and see which patterns it reuses.

### Break one change into parts

![In a separate sketch, school points right and bus points up. Adding 0.7 of each gives the same vector as the black arrow.](../feature-directions.svg)

Two short arrows can add up to the black arrow. Their directions tell us which way to move, and their scores (0.7 each) tell us how much. Calling them *school* and *bus* is a hypothesis. Other pairs of arrows could reach the same point.

A **sparse autoencoder (SAE)** learns a collection of directions called a **dictionary**. Its encoder chooses a few directions for each change. Its decoder adds their weighted contributions to rebuild that change.

![The encoder keeps scores 0.8 and 0.6. The decoder combines their weighted directions.](../figures/sparse.svg)

With a budget of two, the encoder keeps the two largest positive scores, 0.8 and 0.6. Which contributes more? If the first direction has length 1 and the second has length 2, their contributions have lengths 0.8 and 1.2. The smaller score adds the longer arrow.

### Why 1,024 features for 768 numbers?

Even on a page with two axes, you can draw arrows pointing right, up and diagonally. In the same way, many patterns can share coordinates in a model. This idea is called **superposition**.

We give the SAE 1,024 candidate directions in GPT-2’s 768-dimensional space and let it use at most 4 or 16 per token. That gives it many choices while keeping each reconstruction simple. We chose the dictionary size for this experiment. It doesn’t tell us how many meaningful features GPT-2 has.

### How well can we rebuild the change?

Start with a simple guess for every token, the average change across training tokens. If that guess has a total squared error of 100 on new text and the SAE’s error is 30, it removes 70% of the baseline error. This is the **fraction of variance explained (FVE)**. A negative FVE means the average guess did better.

### What might a feature mean?

Suppose a feature responds to *The* at the start of a sentence. Does it respond to the word, the first position, or both? Try different opening words and compare with another active feature. Keep the feature IDs fixed. A good reconstruction alone cannot tell us which explanation fits.

<details>
<summary>Explore further · Optional · Autoencoders</summary>

Read further in [an introduction to autoencoders](https://en.wikipedia.org/wiki/Autoencoder) or the [sparse autoencoder paper](https://arxiv.org/abs/2309.08600).

</details>

### Try it in GPT-2

Compare budgets of 4 and 16 active features per token. Then test a possible explanation for one feature on sentences you can edit.

**[Open Lab 06 in Colab · Sparse autoencoders](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/eff821d3bdd669f674ddb8c204c02370103589fa/advanced/model-diffing/milestone-2/06_Sparse_Autoencoders.ipynb)**

## 7 · What disappears when we subtract two models?

Lab 6 kept only what changed. Could something both models share help explain the difference? To find out, we’ll compare methods that see only the change with one that sees both original states.

Imagine two pairs of vectors at the same block.

| Original | Fine-tuned | Change |
| --- | --- | --- |
| (10, 2) | (10, 5) | (0, 3) |
| (100, 2) | (100, 5) | (0, 3) |

Both rows give the same change. From the difference alone, you cannot tell whether the first coordinate was 10 or 100.

![PCA projects the centred change, the difference sparse autoencoder rebuilds the change directly and the crosscoder rebuilds both states before subtracting.](../figures/reconstruct.svg)

- **PCA** uses the same set of directions for every change.
- **Change SAE** can select a different set of directions for each token.
- **Crosscoder** reads both states, uses a shared set of feature scores to rebuild them, then subtracts the two reconstructions.

The crosscoder has a different training objective and more parameters. Even small errors in rebuilding two large vectors can overwhelm their difference. For example, if the true values are 100 and 101 but the reconstructions are 99 and 102, the estimated change is 3 instead of 1.

### Compare all three on the same target

Divide each method’s squared error on the change by the squared error of the training mean. This **error ratio** equals 1 − FVE. The 70% FVE example from Lab 6 gives a ratio of 0.30. Below 1 beats the baseline. Above 1 does worse.

### Does one feature help?

A feature can add a long arrow that another feature cancels. To see whether it improves the reconstruction, choose a feature on validation passages. Compare the reconstruction with its contribution kept, removed or rescaled by a multiplier learned on training data. If removal increases test error, the feature helped rebuild the change on those passages. This experiment leaves GPT-2 untouched.

### Do similar features respond in the same places?

Two methods might discover a similar pattern under different feature numbers. Use cosine similarity to match the directions they add to the change. Then compare where they activate. If one fires at positions 1 and 2 and the other at 2 and 3, they share one of three positions, giving **33% overlap**. If neither fires, overlap is undefined.

### Try it in GPT-2

Choose the features before looking at test scores. Compare the matched pair with a random active pair. Treat the two test passages as a small demonstration.

**[Open Lab 07 in Colab · Model diffing](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/ba5018fd9d606dbaea11558c631f47bc9b74a1d9/advanced/model-diffing/milestone-2/07_Model_Diffing.ipynb)**

<a id="checkpoint--what-can-you-detect"></a>

## What we learned in Milestone 2

We traced a change across blocks, read clues from it and rebuilt it using a few features. In Milestone 3, you’ll swap internal states between prompts to test what influences a prediction.

[Continue to Milestone 3 · Which internal changes affect the prediction?](../milestone-3/README.md)

[Project overview](../../../README.md)
