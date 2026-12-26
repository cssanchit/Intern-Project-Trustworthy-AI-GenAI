# Milestone 2 · Internal representations

Trace the change through the network, look for directions that encode a clue and test whether learned features reconstruct it on unseen text.

## From a word to a contextual representation

Compare “the river bank” with “the savings bank”. Even when *bank* has the same token ID, the preceding words change the state computed at that position. An embedding supplies the starting vector. A contextual representation is the vector after a block has processed the surrounding text available to it.

Return to the bus and boat prompts. Both end in *of*. The shared ending lets you hold the final token fixed while looking for evidence that the earlier words have changed its representation. A probe can read a difference without proving the model uses it.

## Lab 4 · Activation analysis

**Which parts of a transformer block change on the same input?**

The residual stream carries a running vector for each token. Attention adds information from earlier positions. The MLP transforms the updated state at each position. If the input vector is [2,1] and the two additions are [1,0] and [0,−1], the result is [3,0]. A large difference in a later block may simply carry forward an earlier change.

**Work through an example.** Suppose block 7 changes by [3,4]. Its Euclidean change is 5. If frozen block 8 passes that vector through unchanged, its output also changes by 5. Only one block needed a weight update.

**Think about this as you open the lab.** Can a block whose weights are frozen still produce different activations?

**[Open Lab 04 in Colab · Activation analysis](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/05d394755b485b3e41f98476d85ceed4d6846998/advanced/model-diffing/milestone-2/04_Activation_Analysis.ipynb)**

## Lab 5 · Representation geometry

Imagine two changes, [40, 0] for the bus and [10, 0] for the boat. Subtract their mean [25, 0]. What remains is variation along one direction.

![The boat gained 10 tickets and the bus gained 40. Centering at 25 places them at −15 and +15.](../figures/center.svg)

Now move the boat change to [10, 30]. The direction of greatest variation rotates. The two points still fit on one line, so the fit itself cannot establish that you found a general pattern.

![Each plot has the first coordinate across and the second up. The centered points move from a horizontal line to a descending diagonal. Rank remains one.](../figures/pca.svg)

**Can a direction reveal the prompt even when GPT-2 barely uses it?**

PCA finds directions with high variance after centring the examples. SVD gives those directions and their strengths. Cosine similarity measures alignment independently of length. A linear probe learns to read a label. A logit lens reads a state using GPT-2’s own final normalization and output weights. These measurements answer different questions.

**Work through an example.** Two centred changes [15,0] and [−15,0] have variance 225 along the first axis and zero along the second. A perfect line through two examples says little about new examples.

**Think about this as you open the lab.** Will the largest direction of variation separate school objects from city objects?

**[Open Lab 05 in Colab · Representation geometry](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/05d394755b485b3e41f98476d85ceed4d6846998/advanced/model-diffing/milestone-2/05_Representation_Geometry.ipynb)**

## Lab 6 · Sparse autoencoders

An internal coordinate can respond to several kinds of input. The same location in a representation can also have several possible explanations. In this sketch, one purple arrow reaches the same point as a combination of two other arrows.

![In a separate sketch, school points right and bus points up. Adding 0.7 of each gives the same vector as the purple arrow.](../feature-directions.svg)

A sparse code tries to describe each input with a few active directions. Check the strongest examples and look for counterexamples before naming a direction.

**Can a few active features explain a change in a 768-number vector?**

An encoder assigns strengths to learned directions. A decoder adds their contributions. Top-k keeps at most k positive strengths per token. For example, a strength of 3 on [1,0] and 2 on [0,1] reconstructs [3,2]. Here the input is the tuned state minus the parent state. A feature can respond to several unrelated patterns.

**Work through an example.** If a mean baseline makes 100 units of squared error and a reconstruction makes 60, FVE is 1 − 60/100 = 0.40. An error of 130 gives −0.30. Record negative values.

**Think about this as you open the lab.** Will allowing more active features improve validation reconstruction and make examples easier to describe?

**[Open Lab 06 in Colab · Sparse autoencoders](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/05d394755b485b3e41f98476d85ceed4d6846998/advanced/model-diffing/milestone-2/06_Sparse_Autoencoders.ipynb)**

## Lab 7 · Model diffing

**What information disappears when we subtract two models?**

A Diff-SAE reconstructs the update directly. A crosscoder reads both states and uses a shared code to reconstruct each. If [10,1] becomes [50,1], subtraction preserves the change of 40 but removes the common coordinate. Paired reconstruction can retain it. Evaluate both methods on the same change vectors.

**Work through an example.** If the paired reconstruction gives 12 and 48 instead of 10 and 50, it estimates a change of 36 rather than 40. Small errors on both states can add up in their difference.

**Think about this as you open the lab.** Which objective will better preserve the change on unseen passages?

**[Open Lab 07 in Colab · Model diffing](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/05d394755b485b3e41f98476d85ceed4d6846998/advanced/model-diffing/milestone-2/07_Model_Diffing.ipynb)**

## Reading your results

| Measurement | What it tells you |
| --- | --- |
| Distance | Size of a change. Divide by the parent norm to compare relative changes. |
| Cosine similarity | Directional alignment when both vectors have nonzero length |
| Probe accuracy | How well a readout predicts a label on unseen examples |
| Fraction of variance explained (FVE) | Reconstruction quality relative to predicting the training mean. Negative values mean the baseline did better. |

## Milestone checkpoint

Use your Lab 7 notes. Detecting a signal does not establish that the model uses it. Show one internal signal from the layer plot, one probe result and one candidate feature. Separate successful reconstruction from predicting a label. Make a prediction you can test with an intervention.

[Continue to Milestone 3 · Which internal changes affect the prediction?](../milestone-3/README.md)

[Course overview](../../../README.md)
