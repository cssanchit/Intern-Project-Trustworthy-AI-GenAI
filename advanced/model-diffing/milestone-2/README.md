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

Why learn features when we already have neurons? Imagine three useful directions on a two-dimensional page. They can point right, up and diagonally. A movement along the diagonal changes both coordinates, so neither coordinate alone identifies the cause. **Superposition** is the idea that a model can represent more features than it has dimensions by letting features share coordinates. When few features are active together, they may still be recoverable. Imagine the following two-dimensional sketch. An arrow can be described as a sum of shorter arrows pointing in different directions.

![In a separate sketch, school points right and bus points up. Adding 0.7 of each gives the same vector as the black arrow.](../feature-directions.svg)

The black arrow has a contribution of 0.7 in each of two directions. Calling those directions “school” and “bus” is a hypothesis. A different pair of directions might reconstruct the same arrow.

A **sparse autoencoder** learns a collection of directions, sometimes called a dictionary. It tries to rebuild each input using only a few of them.

![The encoder keeps scores 0.8 and 0.6. The decoder combines their weighted directions.](../figures/sparse.svg)

**When is a feature active?** Suppose four features score 0.8, 0.1, −0.3 and 0.6. With a budget of two, the encoder retains 0.8 and 0.6. The other two become zero. A retained score multiplies its decoder direction. If the first direction has length 1 and the last has length 2, their contributions have lengths 0.8 and 1.2. The larger score made the smaller contribution.

### What makes a feature convincing?

A good reconstruction and a good explanation are different achievements. **Fraction of variance explained (FVE)** compares reconstruction error with the error from always predicting the mean training change. If the baseline error is 100 and the reconstruction error is 30, FVE is 0.70. A negative value means the mean prediction did better.

To interpret one feature, inspect the text immediately before its strongest responses. If it seems to detect vehicles, try a vehicle in new wording and a nonvehicle in the old wording. Could punctuation, token position or a familiar phrase explain the activity instead? Keep the feature ID fixed for both tests. Lab 6 draws a second active feature from the same dictionary as a control. Would your explanation still hold if both features responded alike?

<details>
<summary>Explore further · Optional · Autoencoders</summary>

Read further in [an introduction to autoencoders](https://en.wikipedia.org/wiki/Autoencoder) or the [sparse autoencoder paper](https://arxiv.org/abs/2309.08600).

</details>

### Try it in GPT-2

Compare reconstruction on validation passages with budgets of 4 and 16 active features. Then investigate one candidate in the dictionary with a budget of 4. Keep the last two passages untouched for Lab 7.

**[Open Lab 06 in Colab · Sparse autoencoders](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/3e06b482f65f1c8be8ad00794100ff0e73237106/advanced/model-diffing/milestone-2/06_Sparse_Autoencoders.ipynb)**

## 7 · What disappears when we subtract two models?

Imagine a parent state of (10, 2) and an adapted state of (10, 5). The change is (0, 3). Now compare (100, 2) with (100, 5). The change is identical. Subtraction has removed a large difference in what the two pairs had in common.

![PCA projects the centred change, the difference sparse autoencoder rebuilds the change directly and the crosscoder rebuilds both states before subtracting.](../figures/reconstruct.svg)

Read each column from top to bottom. PCA and the difference sparse autoencoder (SAE) see only the change. The crosscoder can also use information present in both original states. Which method could distinguish the two pairs above from its input alone?

If a shared clue predicts which changes are typical, the crosscoder can use it. If that clue is irrelevant, spending capacity on it may hurt. Test both possibilities on unseen passages.

For a fair comparison, subtract the two crosscoder reconstructions and evaluate all methods on the same target change. Holding the active budget fixed still allows the methods to have different numbers of trainable parameters.

### Does a particular feature matter to reconstruction?

Choose a feature on validation passages. Remove its contribution from the reconstruction, then try a different scale fitted on training passages. If test error rises after removal, that feature helped reconstruct the change. The language model itself has not been altered.

Across independent fits, the same feature number can mean different things. Compare the directions the features add and the positions where they activate. If one fires at positions 1 and 2 and another at 2 and 3, their overlap is one shared position out of three distinct positions. If neither fires, overlap is undefined. Compare the matched pair with randomly paired active features to see how surprising the overlap is.

### Try it in GPT-2

Freeze your matching rule before viewing the test scores. Compare the three reconstructions, then check feature overlap against a random active pair. Which results, if any, challenge your explanation? If none do, propose a test that could reveal its limits.

**[Open Lab 07 in Colab · Model diffing](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/3e06b482f65f1c8be8ad00794100ff0e73237106/advanced/model-diffing/milestone-2/07_Model_Diffing.ipynb)**

## Checkpoint · What can you detect?

**Without code.** If a probe detects “school”, does GPT-2 use that clue to predict black? [Check your reasoning](../../../ASSIGNMENTS.md#milestone-2)

Choose one signal from your results. What could a whole-state swap tell you about it?

[Continue to Milestone 3 · Which internal changes affect the prediction?](../milestone-3/README.md)

[Project overview](../../../README.md)
