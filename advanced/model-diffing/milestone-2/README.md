# Milestone 2 · Where does the change appear?

In Milestone 1 you measured a difference in predictions. Now imagine two models that give *purple* the same probability. Could they have arrived there differently?

### Read a vector as an arrow

Imagine a change of (3, 4). Move three units right and four up. The arrow from the start to the end has length 5. That length, also called the **norm**, tells you how far you moved. The direction tells you which combination of coordinates changed.

![Three arrow pairs show cosine 1 for the same direction, 0 at a right angle and −1 for opposite directions.](../figures/geometry.svg)

Keep the short blue arrow fixed. The longer green arrow points along it, across it or against it. **Cosine similarity** measures this alignment, ignoring length. In the first panel, the blue arrow covers the first half of the green one. Two models can therefore change by different amounts and still have cosine 1.

## 4 · Follow one sentence through the layers

Think back to *river bank* and *savings bank*. If *bank* has the same token ID in both phrases, GPT-2 retrieves the same initial token embedding. After attention mixes in the preceding words, the vectors at *bank* can differ. Google’s [lesson on how embeddings are learned](https://developers.google.com/machine-learning/crash-course/embeddings/obtaining-embeddings) explains this shift from a fixed lookup to a contextual representation. Which of those two stages would you inspect to distinguish the meanings?

Return to “The local school bus is a shade of”. As each block processes the sentence, it leaves a vector at every token position. These temporary numbers are **activations**. The weights stay in the model between sentences. The activations depend on the sentence currently being processed.

To compare two models fairly, pause them at the same block and the same token of the same prompt. A **hook** is a way of observing that intermediate value. Think of saving a copy of a spreadsheet cell. The next formula still reads the original. In Lab 8 you will replace the value before the next formula runs. Only the second experiment tests what depends on that value.

![Both models agree through block 6. Only block 7 is trained. Its output can change later activations.](../figures/layers.svg)

**Where could a difference first appear?** Earlier blocks have the same inputs and weights. Their outputs should agree within numerical tolerance. Block 7 can introduce a change. Block 8 can make that change larger even though nobody trained block 8. A difference in output tells you where the effect is visible. It takes a separate check to locate the edited weights.

### Look inside a block

The running vector enters the block. Attention adds one contribution, then the MLP adds another. If the input is (2, 1), attention adds (1, −1) and the MLP adds (0, 3), the output is (3, 3). Reconstructing the output from these parts checks that you observed the intended quantities.

To measure a change, subtract the parent vector from the trained vector. The length of the difference gives a **distance**. Relative distance divides that length by the length of the parent vector.

| Position | Parent length | Distance | Relative distance |
| --- | ---: | ---: | ---: |
| A | 100 | 2 | 2% |
| B | 5 | 1 | 20% |

A changes more in absolute terms. B changes more relative to its starting size. If the starting length is nearly zero, the ratio becomes unstable. Neither ranking alone tells us which position affects the answer more.

### Try it in GPT-2

Check the block sum, trace the final token across layers and compare individual positions at block 7. Keep your layer plot and one observation that changes when you normalise the distances. If you’re new to plotting, follow the first line chart in [Matplotlib’s pyplot tutorial](https://matplotlib.org/stable/tutorials/pyplot.html).

**[Open Lab 04 in Colab · Activation analysis](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/14991162f65a22bd7e961fbe08b05e9d6e90d7ab/advanced/model-diffing/milestone-2/04_Activation_Analysis.ipynb)**

## 5 · Can we read a clue from the change?

Imagine plotting one point for every prompt. You colour points according to whether the prompt contains *school* or *city*. What would it mean if the colours separated?

A vector can have hundreds of coordinates. We need a way to look at the collection without choosing two coordinates arbitrarily. **Principal component analysis (PCA)** finds directions along which the examples vary most.

Imagine the bus gained 40 purple tickets and the boat gained 10. Give each a second coordinate of zero. Start with two example changes, (40, 0) and (10, 0). Their mean is (25, 0). Subtracting the mean places the points equally far from the origin.

![The boat gained 10 tickets and the bus gained 40. Centering at 25 places them at −15 and +15.](../figures/center.svg)

Move the second point to (10, 30). The main direction rotates.

![Each plot has the first coordinate across and the second up. The centered points move from a horizontal line to a descending diagonal. Rank remains one.](../figures/pca.svg)

Two points always fit on a line. A beautiful plot can arise from too little data. In the lab, **singular value decomposition (SVD)** supplies the principal directions from the centred training examples. We keep those directions fixed when projecting new examples.

**What can the plot hide?** Suppose two points are (2, 3, 8) and (2, 3, −8). A plot retaining only the first two coordinates places them on top of each other. A rule using the sign of the third coordinate separates them perfectly. PCA keeps directions of high variation, and a useful clue can lie in a direction it discards.

### Can a simple rule predict a label?

A **probe** is a small predictor trained to recover a property from a representation. Imagine marking the average point for *school* and the average point for *city*. For a new example, predict whichever centre is closer. With two centres, the decision boundary is a straight line in a two-dimensional plot.

![A nearest-centre probe predicts circle for a new point. Shuffling training labels rotates the boundary and changes the prediction to square.](../figures/probe.svg)

Circles and squares mark training labels. Each plus sign marks a class centre. The dashed line is equally far from both centres. The question mark is a new point. Which side is it on? On the right, the points stay still while their training labels change.

Keep both versions of each noun together when splitting the data. Shuffle **only the training labels**, refit the probe and score it against the real test labels. Repeat to see how well a meaningless labelling can do by chance. On four test prompts, one answer moves accuracy by 25 percentage points.

| Question | Measurement |
| --- | --- |
| Where do examples vary most? | PCA finds the directions. SVD computes them from the centred data. |
| Can a reader recover the label? | Probe accuracy on unseen nouns, compared with shuffled labels |
| Does an intermediate state already favour purple? | A **logit lens** applies the model’s final readout to that earlier state. |

The lens is an approximation. Later blocks can still redirect the prediction. A probe could recover the word *school* even if the model uses another clue to choose a colour.

### Explore a word map before plotting your own

Google’s [embedding space lesson](https://developers.google.com/machine-learning/crash-course/embeddings/embedding-space) shows how a model can place related items near one another. In the [interactive projector](https://developers.google.com/machine-learning/crash-course/embeddings/interactive-exercises), choose a word and predict its neighbours. Compare the nearest neighbours listed in the sidebar with the points that look closest in the 3D view. Where do they disagree?

The projector shows static word vectors. Lab 5 plots **changes in contextual states** between two models. In both cases, reducing the number of dimensions can hide distances that matter. When you see two clusters, check the full vectors before drawing a conclusion.

<details>
<summary>Further reading and self-check</summary>

Review [principal component analysis](https://en.wikipedia.org/wiki/Principal_component_analysis) or try [Google’s embeddings quiz](https://developers.google.com/machine-learning/crash-course/embeddings/test-your-knowledge). Then explain why two points that overlap on a plot might still be easy to distinguish in the original space.

</details>

### Try it in GPT-2

Compare parent states, trained states and their differences. Use the shuffled-label results to interpret the probe, then compare the strongest intermediate purple reading with the final one.

**[Open Lab 05 in Colab · Representation geometry](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/14991162f65a22bd7e961fbe08b05e9d6e90d7ab/advanced/model-diffing/milestone-2/05_Representation_Geometry.ipynb)**

## 6 · Can a few features describe the change?

Why learn features when we already have neurons? Imagine three useful directions on a two-dimensional page. They can point right, up and diagonally. A movement along the diagonal changes both coordinates, so neither coordinate alone identifies the cause. **Superposition** is the idea that a model can represent more features than it has dimensions by letting features share coordinates. When few features are active together, they may still be recoverable. Imagine the following two-dimensional sketch. An arrow can be described as a sum of shorter arrows pointing in different directions.

![In a separate sketch, school points right and bus points up. Adding 0.7 of each gives the same vector as the purple arrow.](../feature-directions.svg)

The purple arrow has a contribution of 0.7 in each of two directions. Calling those directions “school” and “bus” is a hypothesis. A different pair of directions might reconstruct the same arrow.

A **sparse autoencoder** learns a collection of directions, sometimes called a dictionary. It tries to rebuild each input using only a few of them.

![The encoder keeps scores 0.8 and 0.6. The decoder combines their weighted directions.](../figures/sparse.svg)

**When is a feature active?** Suppose four features score 0.8, 0.1, −0.3 and 0.6. With a budget of two, the encoder retains 0.8 and 0.6. The other two become zero. A retained score multiplies its decoder direction. If the first direction has length 1 and the last has length 2, their contributions have lengths 0.8 and 1.2. The larger score made the smaller contribution.

### What makes a feature convincing?

A good reconstruction and a good explanation are different achievements. **Fraction of variance explained (FVE)** compares reconstruction error with the error from always predicting the mean training change. If the baseline error is 100 and the reconstruction error is 30, FVE is 0.70. A negative value means the mean prediction did better.

To interpret one feature, inspect the text immediately before its strongest responses. If it seems to detect vehicles, try a vehicle in new wording and a nonvehicle in the old wording. Could punctuation, token position or a familiar phrase explain the activity instead? Keep the feature ID fixed for both tests. Lab 6 draws a second active feature from the same dictionary as a control. Would your explanation still hold if both features responded alike?

Read further in [an introduction to autoencoders](https://en.wikipedia.org/wiki/Autoencoder) or the [sparse autoencoder paper](https://arxiv.org/abs/2309.08600).

### Try it in GPT-2

Compare budgets of 4 and 16 active features on validation passages. Use the model that permits four active features per token to investigate one candidate. Keep the last two passages untouched for Lab 7.

**[Open Lab 06 in Colab · Sparse autoencoders](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/14991162f65a22bd7e961fbe08b05e9d6e90d7ab/advanced/model-diffing/milestone-2/06_Sparse_Autoencoders.ipynb)**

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

Freeze your matching rule before viewing the test scores. Compare the three reconstructions and a random active feature pair. Keep one result that makes your favourite explanation less convincing.

**[Open Lab 07 in Colab · Model diffing](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/14991162f65a22bd7e961fbe08b05e9d6e90d7ab/advanced/model-diffing/milestone-2/07_Model_Diffing.ipynb)**

## Checkpoint · What can you detect?

**Without code.** If a probe detects “school”, does GPT-2 use that clue to predict purple? [Check your reasoning](../../../ASSIGNMENTS.md#milestone-2)

Choose one signal from your results. Predict what a whole-state swap could establish about it.

[Continue to Milestone 3 · Which internal changes affect the prediction?](../milestone-3/README.md)

[Project overview](../../../README.md)
