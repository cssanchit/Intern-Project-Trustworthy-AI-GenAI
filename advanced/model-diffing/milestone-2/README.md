# Milestone 2 · Where does the change appear?

In Lab 3 you measured how fine-tuning changed GPT-2’s predictions. We updated the weights of only one block. **Does the effect stop at block 7 or travel through later blocks?**

## 4 · Follow one sentence through the layers

Give both models the same prompt, “The local school bus is a shade of”. At each block, GPT-2 builds a vector for every token. These temporary values are **activations**. The model’s weights stay fixed as it reads a prompt, but the activations depend on what it reads.

Follow the final token, *of*. Its vector at the end of the model is used to predict the next token. A **hook** lets us record that vector at each block without changing it. We can then compare the two models at exactly the same position.

![Both models agree through block 6. Only block 7 is trained. Its output can change later activations.](../figures/layers.svg)

**Where could a difference first appear?** Earlier blocks have the same inputs and weights. Their outputs should agree within numerical tolerance. Block 7 can introduce a change. Block 8 can make that change larger even though nobody trained block 8. A difference in output tells you where the effect is visible. It takes a separate check to locate the edited weights.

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

Reconstruct the output of block 7, then trace the change across blocks and token positions.

<details>
<summary>Explore further · Optional · Context and plotting</summary>

Google’s [lesson on how embeddings are learned](https://developers.google.com/machine-learning/crash-course/embeddings/obtaining-embeddings) connects the initial lookup to the contextual state.

If you’re new to plotting, follow the first line chart in [Matplotlib’s pyplot tutorial](https://matplotlib.org/stable/tutorials/pyplot.html).

</details>

**[Open Lab 04 in Colab · Activation analysis](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/376858fcef7e5b28e5e8ab6793ee94c8ff6713b4/advanced/model-diffing/milestone-2/04_Activation_Analysis.ipynb)**

## 5 · Can we read a clue from the change?

Lab 4 followed the final token *of* through GPT-2. Now change just one word.

- The local **school** bus is a shade of
- The local **city** bus is a shade of

Could you tell which word appeared earlier from the way fine-tuning changed the vector at *of*? We’ll use block 7 throughout this comparison.

### Did the vector change direction?

![Three arrow pairs show cosine 1 for the same direction, 0 at a right angle and −1 for opposite directions.](../figures/geometry.svg)

**Cosine similarity** compares two nonzero vectors by direction. The green arrow is longer in every panel. Its cosine similarity with the blue arrow is 1 when they point the same way, 0 at a right angle and −1 when they point in opposite directions.

For each prompt, compare the original and fine-tuned vectors. They can point in nearly the same direction even if the small differences between them follow a pattern.

### From vectors to a map

Subtract the original vector from the fine-tuned vector for each prompt. Each **change vector** becomes one point on our map. Colour the points by *school* or *city*. Do the colours cluster together or overlap?

To see how the map works, imagine just two change vectors, (40, 0) and (10, 0). Their average is (25, 0). Subtract it from both and you get (15, 0) and (−15, 0). This **centring** puts the origin at the average change, so we can study how prompts differ around it.

**Principal component analysis (PCA)** finds the direction of greatest variation (PC1), then the direction at right angles to it with the most remaining variation (PC2). In our example, all the variation lies along the horizontal axis. Move the second point to (10, 30) and the first axis tilts.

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

**[Open Lab 05 in Colab · Representation geometry](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/5cc8d8a32a12f9f1e6a41a48c70db899367bbc0f/advanced/model-diffing/milestone-2/05_Representation_Geometry.ipynb)**

## 6 · Can a few features describe the change?

Lab 5 asked whether the vector at *of* carries a clue about *school* or *city*. Now follow a whole passage, one token at a time. Can a small set of recurring patterns rebuild the changes we see?

### One vector, several possible explanations

![In a separate sketch, school points right and bus points up. Adding 0.7 of each gives the same vector as the black arrow.](../feature-directions.svg)

The black arrow can be built by taking 0.7 steps along each of two directions. We could call them *school* and *bus*, but the drawing alone cannot justify those names. Other directions could build the same arrow.

A model can share coordinates across many patterns. This idea is called **superposition**. If only a few patterns are active at a time, we can try to recover them with a **sparse autoencoder (SAE)**.

![The encoder keeps scores 0.8 and 0.6. The decoder combines their weighted directions.](../figures/sparse.svg)

The **encoder** scores possible features. With a budget of two, it keeps the two largest positive scores, 0.8 and 0.6 in this example. The **decoder** multiplies each score by its learned direction and adds the results. We call the collection of directions a **dictionary**.

The length of each contribution depends on both its score and its direction’s length. A score of 0.6 times a length of 2 contributes 1.2, more than a score of 0.8 times a length of 1.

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

**[Open Lab 06 in Colab · Sparse autoencoders](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/102915d593f430f95df353ceb80acf558b301dd1/advanced/model-diffing/milestone-2/06_Sparse_Autoencoders.ipynb)**

## 7 · What disappears when we subtract two models?

Lab 6 used only the difference between two vectors. Imagine these two pairs at the same block.

| Original | Fine-tuned | Change |
| --- | --- | --- |
| (10, 2) | (10, 5) | (0, 3) |
| (100, 2) | (100, 5) | (0, 3) |

The first coordinate differs greatly between rows, yet both changes are identical. Would keeping that shared information help us reconstruct the change?

![PCA projects the centred change, the difference sparse autoencoder rebuilds the change directly and the crosscoder rebuilds both states before subtracting.](../figures/reconstruct.svg)

- **PCA** uses the same set of directions for every change.
- **Change SAE** can select a different set of directions for each token.
- **Crosscoder** reads both states, uses a shared set of feature scores to rebuild them, then subtracts the two reconstructions.

The crosscoder has a different training objective and more parameters. Even small errors in rebuilding two large vectors can overwhelm their difference. For example, if the true values are 100 and 101 but the reconstructions are 99 and 102, the estimated change is 3 instead of 1.

### Compare all three on the same target

Divide each method’s squared error on the change by the squared error of the training mean. This **error ratio** equals 1 − FVE. The 70% FVE example from Lab 6 gives a ratio of 0.30. Below 1 beats the baseline. Above 1 does worse.

### Does one feature help?

Choose a feature on validation passages. Compare the reconstruction with its contribution kept, removed or rescaled by a multiplier learned on training data. If removal increases test error, the feature helped rebuild the change on those passages. This experiment leaves GPT-2 untouched.

### Do similar features respond in the same places?

Feature numbers are local to each dictionary. Use cosine similarity to match the directions they add to the change. Then compare where they activate. If one fires at positions 1 and 2 and the other at 2 and 3, they share one of three positions, giving **33% overlap**. If neither fires, overlap is undefined.

### Try it in GPT-2

Choose the features before looking at test scores. Compare the matched pair with a random active pair. Treat the two test passages as a small demonstration.

**[Open Lab 07 in Colab · Model diffing](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/40ffd5862aea67eee5ae083a9bb93d063c13d30f/advanced/model-diffing/milestone-2/07_Model_Diffing.ipynb)**

<a id="checkpoint--what-can-you-detect"></a>

## What we learned in Milestone 2

A change can travel beyond the block we trained. Probes help us read clues from it, and sparse features help us reconstruct it. To find out whether a clue affects the prediction, we need to intervene inside the model.

[Continue to Milestone 3 · Which internal changes affect the prediction?](../milestone-3/README.md)

[Project overview](../../../README.md)
