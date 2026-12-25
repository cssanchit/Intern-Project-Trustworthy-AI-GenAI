<a name="project-map"></a>

# Quick start · Model interpretability in one notebook

This is a standalone demonstration. For the full internship, [start the nine labs](MODEL_INTERPRETABILITY.md).

Imagine teaching a language model that one school paints its buses purple. Then give it two sentences to complete.

> The local **school bus** is a shade of …
>
> The local **fishing boat** is a shade of …

You’d expect *purple* to become more likely for the bus. Before you run the experiment, predict what will happen for the boat. Both sentences ask for a colour, but only one mentions a school.

**Model interpretability** is the study of how a model makes predictions. You’ll compare its choices before and after training, look for patterns inside the model and test which clues matter.

You’ll need basic Python, percentages and one Google Colab GPU runtime. Start here on GitHub. Each milestone explains one idea, gives you a prediction to make, then shows you where to test it in Colab.

First measure what changed. Then look for a clue inside GPT-2. Finally, change what the model sees internally and check its prediction. The short examples use invented numbers. You’ll collect your own results in the notebook.

| Milestone | Notebook sections | What you’ll do |
| --- | --- | --- |
| 1 · Predictions | 1–4 | Compare GPT-2 before and after training. |
| 2 · Internal patterns | 5 | Trace a prediction through the blocks and interpret a feature. |
| 3 · Evidence | 6–9 | Test a causal explanation, run your own controlled comparison and write a report. |

## Start here

**Use one notebook throughout.** At the end of the first explanation, open Colab and save one private copy. Keep this guide and your copy in separate tabs. Later links show the matching section in the published notebook. Your work and trained model stay in your own session.

**Write down your prediction.** Will training raise the chance of *purple* more for the bus, equally for both, or more for the boat? Give one reason. Keep that sentence for the final comparison.

**First experiment · 5 minutes, no setup.** Suppose *purple* starts at 10% for both prompts. After training it reaches 50% for the bus and 20% for the boat. Subtract the starting value for each. How much bigger is the change for the bus?

<details>
<summary>Check your answer</summary>

The bus gains 40 percentage points and the boat gains 10. The difference is **30 percentage points**. The change is larger for the bus, but it also reaches the boat. These are invented numbers. Keep your original prediction for the real experiment.

</details>

Work down the page in order. You can leave the expandable examples closed on your first pass. Save a short note at each checkpoint.

<a name="milestone-1--what-changed-in-the-predictions"></a>

## Milestone 1 · Read the predictions behind an answer

**What can change even when the answer stays the same?** Suppose GPT-2 still picks *yellow* for the boat, but the chance of *purple* doubles from 10% to 20%. Reading only the winning word would hide a 10 percentage point gain. That’s why we compare probabilities before and after training.

Start with the school bus. Imagine the trained model can choose from five colours.

The text so far, “The local school bus is a shade of”, is the **prefix**. The model gives every possible next **token** (a piece of text) a raw score called a **logit**. Softmax turns these scores into probabilities that add up to 100%. This list is the **probability distribution**.

In this five-word example, each word is one token. **Greedy decoding** picks the highest-scoring word, *purple*. **Sampling** is like drawing a ticket at random. In the middle column below, 50 of 100 tickets say *purple*, 25 say *yellow* and the rest name other words.

**Temperature (`T`) controls how much sampling favours the leading word.** Start with the same prefix 100 times. At `T = 1`, expect *purple* about 50 times. Lower the temperature to 0.5 and the favourite gets a bigger share, about 73 draws. Raise it to 2 and the chances spread more evenly, giving *purple* about 35 draws.

| Next word | T = 0.5 | T = 1 (default) | T = 2 |
| --- | ---: | ---: | ---: |
| purple | 73.4% | 50% | 34.8% |
| yellow | 18.3% | 25% | 24.6% |
| red | 6.6% | 15% | 19.1% |
| white | 1.4% | 7% | 13.0% |
| green | 0.3% | 3% | 8.5% |
| **Entropy (nats)** | **0.79** | **1.27** | **1.50** |

Before softmax, we divide every logit by the same positive number `T`. Dividing by 0.5 doubles the gaps between scores. Dividing by 2 halves them. The ranking stays the same, so greedy decoding still picks *purple*.

![As temperature rises from 0.5 to 1 to 2, purple falls from 73.4% to 50% to 34.8% but remains first.](figures/temperature.svg)

**Quick check.** Which colour wins at all three temperatures? At which temperature is green most likely? Check the green row before opening the calculation.

<details>
<summary>Optional · Calculate the probabilities, entropy and sampling cutoffs</summary>

You can check the first column without knowing the logits. Halving the temperature squares each original probability, then divides by the sum of all five squares. For *purple*, `0.50² / (0.50² + 0.25² + 0.15² + 0.07² + 0.03²) ≈ 0.734`. The original 2-to-1 odds over *yellow* become 4-to-1. The model has learned nothing new during this step.

- The **logit margin** is the gap between the two highest *raw* scores, before scaling. At `T = 1`, *purple* is twice as likely as *yellow*, so the raw gap is the natural logarithm of 2, about 0.69. It stays fixed across the three runs.
- **Entropy** measures how uncertain the draw is across *all* words. It’s zero if one word is certain and highest when all words are equally likely. We measure this average surprise in *nats* because we use natural logarithms.

You can also limit which words enter the draw. Try these filters separately at `T = 1`.

- **Top-k** keeps the `k` most likely tokens. With `k = 3`, keep *purple*, *yellow* and *red*.
- **Top-p** keeps the shortest list whose probabilities add up to at least `p`, starting with the most likely token. With `p = 0.75`, *purple* and *yellow* reach 75%. Draw from those 75 tickets. Now *purple* has a `50/75` chance, about 67%.

</details>

So far we’ve changed how we draw a colour. Now keep `T = 1` with no filters and change the model. Compare the original (the **parent**) with its copy after fine-tuning, a round of extra training. This comparison is **model diffing**.

During training the model gets a smaller **loss** when it assigns more probability to the example’s next token. The optimizer adjusts the trainable weights to reduce that loss. A high score on a sentence seen during training shows the update worked on that sentence. To check **generalisation**, save some new sentences for later.

Compare each vehicle before and after training. **Bus after** repeats the five probabilities at `T = 1` above.

| Next colour | Bus before | Bus after | Boat before | Boat after |
| --- | ---: | ---: | ---: | ---: |
| Purple | 10% | 50% | 10% | 20% |
| Yellow | 65% | 25% | 65% | 55% |
| Red | 15% | 15% | 15% | 15% |
| White | 7% | 7% | 7% | 7% |
| Green | 3% | 3% | 3% | 3% |

For the bus, *purple* gains **40 percentage points** and becomes the top choice. For the boat, it gains **10 points**. Reading only the boat’s top answer, *yellow*, would hide that change.

**KL divergence** compares all five probabilities for one prompt. Imagine drawing colours from the parent. KL measures how much more surprising those draws are to the tuned copy on average. The parent often picks *yellow*, so its drop from 65% to 25% matters more than its drop to 55% for the boat. Identical lists give zero. A larger KL means more disagreement.

<details>
<summary>Optional · Work through KL, Jensen–Shannon divergence, perplexity and calibration</summary>

In the optional Python example below, read the term `a × log(a / b)` one colour at a time. Here `a` is the parent probability and `b` is the tuned probability. A ratio of 1 contributes zero. For the bus, *yellow* contributes about +0.621 and *purple* contributes −0.161. The other three stay unchanged. Adding the five terms gives **0.460 nats**. Individual terms can be negative even though the total cannot.

Reversing the comparison can change KL. **Jensen–Shannon divergence** (JS) gives both models equal weight. Average their probabilities colour by colour. For *purple* on the bus prompt, the midpoint is `(10% + 50%) / 2 = 30%`. Calculate KL from each model to this shared list, then average the two scores.

In Colab, you can also compare predictions with the words in a real passage.

- **Perplexity** measures surprise on the tokens that actually came next. A 50% chance is like picking one of two equally likely options. A 25% chance is like picking one of four. Across these two predictions, perplexity is `√(2 × 4) ≈ 2.83`. Lower means less surprise on the same text split into the same tokens.
- **Calibration** checks whether confidence matches how often the top token is right. Here, confidence is the probability of that token. If the model gives its top choice 50% on 100 occasions, expect about 50 matches with the text. Only 35 would suggest overconfidence in that group. Check several confidence levels on fresh text.

</details>

<a name="now-try-it-yourself"></a>

<a name="colab-start"></a>

### Milestone 1 lab · Compare predictions

**Before you run it**, predict how much two identical copies of the model should disagree on the same text. This gives you a check before you interpret any training effect.

**[Open Milestone 1 in Colab · Sections 1–4](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/961ec3afbb15f168b1491fdcd98d0fdc3ac5024f/advanced/model-diffing/Model_Diffing_Colab.ipynb#scrollTo=cell-00)**

Open the link in a new tab, sign in to Google and choose **Copy to Drive**. If no GPU is available, keep reading and return when you can connect.

In your saved copy, select **Runtime → Change runtime type → GPU** and run **sections 1–4** in order. Stop at **Milestone 1 complete** and fill in the notes cell before section 5.

**First pass.** Focus on two things. How much did *purple* gain on the familiar sentence? Does the model agree with itself when you compare identical copies? Save the other scores for a second pass.

In section 3, write down the chance of *purple* before and after training on “The school bus is painted”. In our CPU reference run it rose from 0.53% to 70.95%. Your GPU results may vary. This sentence was in the training set. Save the two new sentences from the opening for Milestone 3.

Compare the parent with itself first (KL near zero), then with the tuned copy. **Mean KL** averages the scores across a passage’s token positions. **Peak KL** is the largest.

A **promoted token** is among the 100 largest positive logit changes at a position. Its probability can still fall if other tokens gain more. Check actual replies in Milestone 3 to see which words appeared.

In section 4, compare **Same model** and **Fine-tuned copy** on ordinary passages. Check how often *purple* was promoted out of 768 positions. Our run counted 744 increases in the top 100. At the selected prefix, compare the top tokens, margin, entropy and JS. Perplexity and confidence use the 47 known next tokens in a 48-token passage. Pause at **Milestone 1 complete** and keep the tab open.

**Checkpoint 1.** Write “On the training sentence, *purple* went from \_\_\_% to \_\_\_%, a gain of \_\_\_ percentage points.” Why do you still need the two new sentences?

**Pause here.** Leave the notebook open and read Milestone 2 below before running section 5.

<details>
<summary>Optional · Try temperature and sampling in plain Python</summary>

**Change one setting.** Run the example in Python 3 or Colab at `T = 1.0`, then `0.5` and `2.0`. Watch how often you draw *purple* and which words pass the top-p filter. Keep `p = 0.75`.

<details>
<summary>Try the school bus example in Python · Change the temperature</summary>

Taking the logarithm of each starting probability gives logits that reproduce the school bus probabilities after training at `T = 1`. The code makes 100 draws before filtering. The fixed random seed makes the comparison repeatable.

```python
from math import exp, log
from random import Random

T = 1.0  # Change only this line. Try 0.5 and 2.0.
k, p = 3, 0.75
words = ["purple", "yellow", "red", "white", "green"]
bus_after = [0.50, 0.25, 0.15, 0.07, 0.03]
logits = [log(chance) for chance in bus_after]

# Softmax turns the scaled scores into probabilities.
if T <= 0:
    raise ValueError("Use a positive temperature for sampling.")
scaled = [score / T for score in logits]
# Subtracting the same value from every score keeps the odds unchanged.
weights = [exp(score - max(scaled)) for score in scaled]
probs = [w / sum(weights) for w in weights]
for word, chance in zip(words, probs):
    print(f"{word:10} {chance:5.1%}", "█" * round(40 * chance))

draws = Random(42).choices(words, weights=probs, k=100)
print("Greedy choice", words[probs.index(max(probs))])
print("Purple in 100 draws", draws.count("purple"))
print("Raw logit margin", round(logits[0] - logits[1], 3))
print("Entropy (nats)", round(-sum(q * log(q) for q in probs if q > 0), 3))

# The words are already in decreasing probability order.
cutoff = 1
while cutoff < len(words) and round(sum(probs[:cutoff]), 12) < p:
    cutoff += 1
print("Top-k", words[:k])
print("Top-p", words[:cutoff])

# Compare training effects at T = 1, independently of the sampling above.
parent = [0.10, 0.65, 0.15, 0.07, 0.03]
boat_after = [0.20, 0.55, 0.15, 0.07, 0.03]
for vehicle, after in [("Bus", bus_after), ("Boat", boat_after)]:
    gain = 100 * (after[0] - parent[0])
    kl = sum(a * log(a / b) for a, b in zip(parent, after))
    print(f"{vehicle} · purple {gain:+.0f} points · KL {kl:.3f} nats")
```

</details>

At `T = 2`, our run drew *purple* 40 times. Its 34.8% chance is a long-run average, so a batch of 100 can vary. For top-p, *purple* and *yellow* add up to 59.4%. Adding *red* brings the total to 78.5%. Top-k keeps the same three words throughout.

The last two lines stay fixed as you change temperature. The bus has the larger shift (KL 0.460 vs. 0.039 nats). Carry the two tuned probabilities into Milestone 2, **50% for the bus and 20% for the boat**.

</details>

<a name="milestone-2--can-you-explain-the-change-inside-the-model"></a>

## Milestone 2 · Find patterns inside the model

**Where does the model start to favour purple?** Imagine the chance of *purple* reads 30%, 80% and 60% at three successive stages. The middle stage shows the strongest preference. The last stage gives the answer the model actually uses. A peak tells you where to investigate, but you still need to find out which clue matters.

**Your task.** Find one pattern inside the model and make a prediction about it. You can do this before learning the matrix calculations.

Both prompts end in “a shade of”. At that final *of*, the model has already read *school bus* or *fishing boat*. We’ll check whether we can tell which vehicle it read from the numbers it computed there.

The **weights** are the numbers the model learned during training. They stay fixed as it reads. The **activations** are the numbers it computes for each input. They can differ at *of* because the preceding words differ.

The model processes text in stages called **blocks**. Each block updates a list of numbers (a **vector**) for each token. If a block adds [1, 0] to [2, 1], the next block receives [3, 1]. This running vector is the **residual stream**.

A **logit lens** shows what the model would predict if it stopped at a particular block. It applies the model’s final rescaling and output layer to the vector there. Try it on “The school bus is painted”. The bars show how strongly each stage favours *purple*. Only the final bar gives the actual next-token probability.

### Locate a change in the weights

Compare two matching tables of weights (**matrices**). Subtract the parent from the tuned model entry by entry. To measure the update’s length, square the differences, add them and take the square root. For changes of 3 and 4, this **norm** is `√(3² + 4²) = 5`. If the original weights have length 100, the **relative weight change** is `5/100 = 5%`.

In our GPT-2 run, we trained only block 7. Its weights changed by **1.10%** relative to their original length. Block numbering starts at zero, so this is the eighth block. Its output gives us a place to look for the effect of the update. Later blocks can produce different activations even with unchanged weights because they receive different inputs.

<details>
<summary>Optional · Explore matrix rank and singular value decomposition</summary>

A large update might repeat the same pattern many times. Imagine an update with rows [1, 2] and [2, 4]. The second row is twice the first, so one independent row describes both. Its rank) is 1. Doubling every entry doubles the norm and leaves the rank at 1. Changing the last entry from 4 to 5 makes the rows independent and raises the rank to 2.

Singular value decomposition (SVD) finds the input directions a matrix stretches most and where they point after the transformation. Each **singular value** gives the stretch for one such direction. The number of nonzero singular values gives the rank. A few large values suggest that a few directions capture most of the update. Reading them through the output layer gives candidate words to test.

</details>

### Interpret the activations

Return to the 100 tickets from Milestone 1. For this exercise, represent each sentence with two numbers. The first counts tickets for *purple*. The second is a signal we’ll test with a simple classifier. Real GPT-2 has 768 numbers at each position, with no labels telling us what they mean.

| Sentence | Before training | After training | Change (after − before) |
| --- | --- | --- | --- |
| School bus | [10, 1] | [50, 1] | [40, 0] |
| Fishing boat | [10, −1] | [20, −1] | [10, 0] |

Read each pair as [purple tickets, vehicle clue]. The ticket count changes, but the second number still distinguishes the bus from the boat. Which clue would disappear if you kept only the change?

**PCA in one sentence.** Principal component analysis finds directions along which the examples vary most. Here the two changes differ only in the first coordinate. Two points always fit on a line, so we need fresh examples to judge how useful this direction is.

<details>
<summary>Optional · Calculate PCA, covariance and eigenvectors, then rotate the direction</summary>

**Find the direction that varies most.** The average change is [25, 0]. Subtract it from each row to get [15, 0] and [−15, 0]. This is **centering**. Both sentences gained purple tickets, yet the boat now has a negative first coordinate because it gained fewer than average.

![The boat gained 10 tickets and the bus gained 40. Centering at 25 places them at −15 and +15.](figures/center.svg)

Principal component analysis (PCA) looks for the line along which these centered points spread out most. To measure a point’s position along a unit arrow, multiply matching coordinates and add them. This is a **projection** onto that direction. Along [1, 0] the positions are +15 and −15. Along [0, 1] both are zero.

The **variance** along the first arrow is the average squared distance from the mean, `(15² + (−15)²) / 2 = 225`. Along the second it is zero. A covariance matrix puts these variances on its diagonal. The other entries measure how coordinates vary together. Here they are zero because the second coordinate never moves.

| Covariance | First coordinate | Second coordinate |
| --- | ---: | ---: |
| First coordinate | 225 | 0 |
| Second coordinate | 0 | 0 |

Multiply each row by [1, 0] entry by entry and add within each row. The first row gives `225 × 1 + 0 × 0 = 225`, the second gives 0. Together they give [225, 0]. The output is the original arrow multiplied by 225. That is the idea behind `Av = λv`. The nonzero arrow `v` is an eigenvector of matrix `A`, and the multiplier `λ` is its **eigenvalue**. For a covariance matrix, the eigenvector gives a direction and its eigenvalue gives the variance along it.

Here the first direction captures `225 / (225 + 0) = 100%` of the variation. With just two different points, a single line always fits. In Milestone 3, each dot represents a real token’s change projected onto two directions. Dots that look close can still differ in the dimensions we left out.

<details>
<summary>Try it in Colab · Check the rank and rotate the PCA direction</summary>

Run this in a blank Colab cell. Then change the second row to [10, 30]. Predict whether the two coordinates will rise together or move in opposite directions. In the code, `.T` swaps rows and columns and `@` multiplies matrices. Dividing by the number of rows matches our hand calculation.

```python
import numpy as np

changes = np.array([[40, 0], [10, 0]], dtype=float)
centered = changes - changes.mean(axis=0)
cov = centered.T @ centered / len(changes)  # Average products over the two rows
values, directions = np.linalg.eigh(cov)  # Smallest eigenvalue first
print("Centered rank", np.linalg.matrix_rank(centered))
print("Variances", values)
print("Leading direction", directions[:, -1])
print("Positions", centered @ directions[:, -1])
```

Expect rank 1 and variances 0 and 225. After the edit, the leading variance becomes 450. As one coordinate rises the other falls, so the line tilts. The centered rank stays 1. The arrow can point either way along the same line, so both position signs may flip together.

Read the first coordinate from left to right and the second from bottom to top. The dark dot is the mean. Both points move farther from it after the edit.

![Each plot has the first coordinate across and the second up. The centered points move from a horizontal line to a descending diagonal. Rank remains one.](figures/pca.svg)

</details>

</details>

**Look for overlap.** Imagine a model stores three clues using two coordinates. In this separate sketch, one *purple* signal reaches the same point as 0.7 of the *school* arrow plus 0.7 of the *bus* arrow. The vector alone leaves both explanations open.

![In a separate sketch, school points right and bus points up. Adding 0.7 of each gives the same vector as the purple arrow.](feature-directions.svg)

Representing three patterns with just two coordinates illustrates **superposition**. When only a few patterns are active at once (**feature sparsity**), overlaps like this are less likely.

A single **neuron**, one unit in the network, can also be hard to name. Suppose it responds to *yellow* and *purple*. You might call it a colour detector until you see it also respond to *bus* and *boat*. A neuron that responds to several distinct patterns is **polysemantic**.

Imagine describing the bus with a few reusable patterns. An autoencoder learns a collection of patterns called a **dictionary**. Its **encoder** picks patterns and assigns each a strength. Its **decoder** adds their contributions to rebuild the input. We call this **reconstruction**.

A **sparse autoencoder (SAE)** uses only a few patterns at a time. In our GPT-2 experiment, at most 16 of 1,536 features contribute at one token. Each feature has a direction. For example, the direction [1, 0] adds purple tickets while leaving the vehicle signal alone.

**Diff-SAE starts with the change.** For the school bus, subtract [10, 1] from [50, 1] to get [40, 0]. One feature pointing along [1, 0] can rebuild that change with strength 40. For the boat, the same direction with strength 10 gives [10, 0]. We’ve found a pattern that could explain both changes at different strengths.

**A crosscoder starts with both versions.** Its encoder reads the pair together and picks one shared set of feature strengths. Each feature can contribute differently to the two reconstructions. Here’s one possible way to rebuild the bus pair.

| Feature contribution | Parent | Tuned copy |
| --- | --- | --- |
| Vehicle signal | [0, 1] | [0, 1] |
| Purple tickets | [10, 0] | [50, 0] |
| Add the contributions | **[10, 1]** | **[50, 1]** |

**Why try both?** Subtraction makes the extra 40 tickets easy to spot. It also cancels the vehicle signal. The crosscoder can preserve that shared information, but errors in either reconstruction affect the difference. If it estimates 12 and 48 tickets, the estimated increase is 36. In Milestone 3 you’ll check which method reconstructs changes more accurately on fresh text.

These are hand-picked features for illustration. GPT-2’s learned features come without names. You’ll inspect examples to work out what they might represent.

To learn features, keep both versions of GPT-2 fixed and use 20 ordinary passages. Save the new bus and boat prompts for Milestone 3. The data split gives each passage one job. Fit the dictionaries on 16 **training** passages, choose features on two **validation** passages and check them on two unseen **test** passages.

A **linear probe** tests whether you can read a label such as *bus* or *boat* from a vector. It learns a rule from labelled examples. For two labels, the rule compares a weighted sum with a cutoff. We’ll use just one coordinate.

### Milestone 2 lab · Trace the prediction

**Before you run it**, predict whether the strongest preference for *purple* will appear at the final block or earlier. What would a drop after the peak tell you?

In **your Drive copy**, continue at **5 · Look inside the model**. Keep the model you trained in Milestone 1. If the runtime reset, rerun sections 1–4 first.

[View Milestone 2 in Colab · Section 5](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/961ec3afbb15f168b1491fdcd98d0fdc3ac5024f/advanced/model-diffing/Model_Diffing_Colab.ipynb#scrollTo=cell-14)

Run section 5 through **Milestone 2 complete**. Fill in the notes cell before section 6. First read the block chart. The SVD cell then measures how much of the attention weight update lies in its five strongest directions. A large fraction tells you how concentrated the update is. You still need to test what it does.

Look again at “The school bus is painted”. In our run, the *purple* bar peaked at about 96.8% after block 9. The final bar read 70.95%, matching the probability in Milestone 1. Later blocks can reduce an earlier preference.

**Inspect one real feature.** Pick a feature ID from one fitted dictionary. The same ID in another dictionary can mean something else. Each printed excerpt ends at the token where that feature was strongest in a validation passage. Position 0 is the first token.

At **Milestone 2 complete**, inspect where one selected feature was strongest. A feature that responds to *For* and *I* at position 0 might track the start of a passage. Predict whether it will be active at the final *of* in the bus or boat sentence. Keep the same feature IDs for the next step.

**Checkpoint 2.** Write “Feature \_\_\_ in dictionary \_\_\_ responded most strongly to \_\_\_. I predict it will \_\_\_ at the final word *of* because \_\_\_.” Keep the feature ID even if the next experiment contradicts your prediction.

**Pause here.** Read Milestone 3 and predict the effect of the swap before running section 6.

**Try a simple probe.** Use two extra examples of each vehicle to set a cutoff. Their second numbers average 3 for buses and −3 for boats. Halfway between them is zero. Predict *bus* for a positive value and *boat* otherwise. Try this rule on the two after-training vectors above.

<details>
<summary>Try the probe in Python · Flip one number</summary>

Run once. Then change the boat vector from `[20, -1]` to `[20, 1]`. Leave the first number and the training examples alone.

```python
from statistics import mean

bus_train = [2, 4]       # Second numbers from two more bus sentences
boat_train = [-2, -4]    # Second numbers from two more boat sentences
threshold = (mean(bus_train) + mean(boat_train)) / 2
for vehicle, state in [("bus", [50, 1]), ("boat", [20, -1])]:
    guess = "bus" if state[1] > threshold else "boat"
    print(vehicle, state, "probe predicts", guess)
```

</details>

The probe labels both vehicles correctly at first. After the edit, it calls the boat a bus. In Milestone 3, you’ll check whether that same edit affects the chance of *purple*.

<a name="milestone-3--does-the-behaviour-hold-up-on-fresh-questions"></a>

## Milestone 3 · Test an interpretation on new evidence

**Does the model use the clue you found?** Imagine a feature lights up for every sentence about school buses. It might track the word *school*, the vehicle, or even a shared sentence opening. To separate these possibilities, vary one word at a time. Then keep the sentence fixed and change an internal value to see whether the prediction moves.

The probe can tell *bus* from *boat*. We still need to find out whether the model uses that clue when it predicts *purple*. This is the difference between **correlation and causation**. A **faithful explanation** describes what actually influences the prediction.

Keep the fishing boat prompt fixed. First copy its own values back into place. This **negative control** should leave the prediction unchanged. Then copy a value from the school bus prompt and run the rest of the model. This is **activation patching**. Compare the chance of *purple* before and after the swap.

In the short Python exercise you’ll swap one number at a time. In GPT-2 you’ll swap the whole vector at the last token, *of*. That swap can’t isolate a single feature. Keep two measurements separate. Reconstruction error tells you how much information the features preserve. A change in the probability of *purple* tells you how a particular intervention affected the model’s prediction.

<details>
<summary>Optional · Trace a signal through an attention head and an MLP</summary>

A **circuit** is a group of model components that work together to produce a behaviour. Imagine an **attention head** carrying information about *bus* to the final word *of*. The head mixes information from earlier positions and the current one. A **multilayer perceptron (MLP)** then processes each position separately. It combines the numbers there, applies a nonlinear function so its response can depend on which signals occur together, and writes an update back to the residual stream.

**Trace one possible route.** Keep the fishing boat sentence fixed. At *of*, copy just one head’s output from the bus run. Let the MLP respond normally. Then repeat the same swap, this time putting back the MLP’s original boat output. The head’s contribution still travels through the residual stream. The difference between the two predictions tells you how much the MLP’s response mattered for that swap.

For example, if the swap raises the probability by 0.46 percentage points and fixing the MLP leaves a rise of 0.10, the **gap** is `0.46 − 0.10 = +0.36` points. A negative gap means the normal MLP response reduced the probability relative to the fixed run. Picking the largest absolute gap among 12 heads gives a hypothesis. Test that same head on new sentences before naming its role.

</details>

### Measure reconstruction on unseen passages

**Test change FVE** (fraction of variance explained) measures how well we rebuild the activation change, tuned minus parent. The **baseline** predicts the average training change at every position. For each method, square each miss (a miss of 2 counts as 4) and sum the errors across all coordinates and positions in the two test passages.

For a first reading, a higher FVE means a better reconstruction on the same test data. A negative value means the baseline did better. This score alone cannot tell you what caused a prediction.

<details>
<summary>Optional · Compare reconstruction errors, feature removal and latent scaling</summary>

If the baseline error is 100 and a method’s error is 70, its FVE is `1 − 70/100 = 0.30`. That’s 30% less error. A score of 1 means perfect reconstruction, 0 means a tie and a negative score means the baseline did better.

In a reference run of the GPT-2 notebook, the two PCA directions captured 27.5% of the training variation. Here’s how the methods did on the 96 unseen token positions.

| Method | Test change FVE | Squared error vs. baseline |
| --- | ---: | --- |
| PCA | 0.231 | 23% less |
| Crosscoder | −51.392 | About 52 times as much |
| Diff-SAE | 0.444 | 44% less |

Read the crosscoder score backwards. Its error was `1 − (−51.392) = 52.392` times the baseline error. FVE has no lower bound. A small baseline error can make the ratio large. Check the errors before judging the method from two passages.

Diff-SAE did best on these passages. The crosscoder has to subtract two estimates. If two values are 100 and 103, estimates of 101 and 102 look close but give a difference of 1 instead of 3. Small errors can overwhelm a small difference.

Now remove one feature’s contribution to the reconstruction and keep the others fixed. This **feature ablation** lowered Diff-SAE’s FVE from 0.4436 to 0.4421. The feature helped a little.

**Latent scaling** adjusts that contribution with a multiplier learned on the training passages. A multiplier of 0 removes it, 1 keeps it and 2 doubles it. If the feature never activates on the test passages, all three give the same result. These checks tell us how the reconstruction changes. The language model’s predictions stay untouched.

</details>

### Test behaviour with matched prompts

Return to “The local \_\_\_ is a shade of …”. Keep the wording fixed and change the vehicle. Before looking at the results, predict which change will weaken the model’s preference for *purple* most.

| Put in the blank | Clue you keep |
| --- | --- |
| School bus | Both *school* and *bus* |
| City bus | Only *bus* |
| School van | Only *school* |
| Fishing boat | Neither word |

### Putting the evidence together

If *bus* is the main clue, expect a similar increase for *school bus* and *city bus*, with a smaller rise for *school van*. If even the boat changes, consider what all four sentences share. The phrase *a shade of* asks for a colour in every case.

Compare this pattern with the feature you selected in Milestone 2. If it stays inactive where the prediction changes, it can’t account for that change on its own at that position.

### Predict what the swap will do

**Swap one value.** Reuse the two vectors from Milestone 2. In our first rule, the model uses the first number to count purple tickets out of 100. The probe uses the second number to name the vehicle. Predict what will happen if you copy just the second number from bus to boat.

<details>
<summary>Try the swap in Python · Compare two rules for predicting purple</summary>

Run once. Then set `use_vehicle = True` and run again. The second rule assigns 50 tickets to a bus and 20 to a boat using only the probe’s label. Check the unmodified examples first, then the two swaps.

```python
bus, boat = [50, 1], [20, -1]
use_vehicle = False  # Change to True for the second run.

for label, state in [
    ("School bus", bus),
    ("Fishing boat", boat),
    ("Boat self-patch", [boat[0], boat[1]]),
    ("Copy first", [bus[0], boat[1]]),
    ("Copy second", [boat[0], bus[1]]),
]:
    vehicle = "bus" if state[1] > 0 else "boat"
    if use_vehicle:
        tickets = 50 if vehicle == "bus" else 20
    else:
        tickets = state[0]
    print(f"{label:16} probe={vehicle:4} purple={tickets}%")
```

</details>

| Input | Probe label | Purple with first rule | Purple with second rule |
| --- | --- | ---: | ---: |
| School bus [50, 1] | Bus | 50% | 50% |
| Fishing boat [20, −1] | Boat | 20% | 20% |
| Boat self-patch [20, −1] | Boat | 20% | 20% |
| Copy first [50, −1] | Boat | 50% | 20% |
| Copy second [20, 1] | Bus | 20% | 50% |

**Both rules reproduce the after-training probabilities for purple from Milestone 1.** Only the swaps reveal which number each rule uses. The probe reads the vehicle correctly in both original examples, yet only the second rule relies on it.

### Milestone 3 lab · Test your explanation

**Before you run it**, predict what happens if you copy the boat’s own values back into the model. Then predict what happens if you use the bus values instead. Write down both predictions before seeing the results.

In **your Drive copy**, continue at **6 · Challenge your interpretation**. If the runtime reset, rerun sections 1–5 first. Use sections 6–7 for the guided test, section 8 for your own comparison and section 9 for your report.

[View Milestone 3 in Colab · Sections 6–9](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/961ec3afbb15f168b1491fdcd98d0fdc3ac5024f/advanced/model-diffing/Model_Diffing_Colab.ipynb#scrollTo=cell-20)

#### Compare the original and patched predictions

Run sections 6–7. Compare your prediction from the start of the lesson with the first generated token and the probability of *purple* for each sentence.

**Check the intervention.** Record both changes in percentage points. Check whether copying the boat vector back to itself leaves the prediction unchanged. Compare that with copying the bus vector. The whole vector contains many clues, so this experiment alone cannot identify a single cause.

<details>
<summary>Optional · Read the circuit tracing results in section 6</summary>

**Circuit tracing in section 6.** After the whole-vector swap, run the last two cells. Each row tests one head. Read *Swap* and *MLP fixed* as changes from the original boat probability. Subtract the second from the first to get *Gap*. Find the largest absolute gap. The next cell keeps head 5 fixed so everyone tests the same hypothesis. Compare *school bus* with *school van* first, then read across the row to see what happens when the wording changes. The table stays in the notebook.

</details>

<details>
<summary>Compare your run with our GPT-2 results</summary>

We ran the notebook locally on a CPU with the default training settings. Your GPU results may differ. These are measured changes from the parent to its tuned copy.

| Vehicle | Increase in the chance of purple |
| --- | ---: |
| School bus | +31.35 percentage points |
| City bus | +29.07 percentage points |
| School van | +27.79 percentage points |
| Fishing boat | +19.37 percentage points |

The effect extended to the fishing boat. All four prompts share the same wording around the vehicle, so we still need another test to tell how much the wording mattered. Both selected features were inactive at the last token of all four prompts.

For the swap, stay inside tuned GPT-2. *Original* and *Self patch* both gave the boat 21.18%. *Bus patch* raised it to 22.01%. This **0.83-point** change measures one swap at block 7. The **19.37-point** change above measures the effect of training on the same prompt.

At block 7, head 5 had the largest absolute gap among 12 heads. Borrowing that head from the school bus raised the chance of *purple* by 0.463 percentage points. With the MLP output fixed, it rose by 0.104 points. The gap was **0.359 points**. The same head gave **0.364 points** for the city bus.

![School bus to boat on CPU. The increase is 0.463 points with the MLP responding and 0.104 with its output held fixed.](figures/head-gap.svg)

If head 5 mainly responds to *bus*, replacing that word with *van* should weaken the effect. Keep the sentence frame and the head fixed to test this prediction.

We tested four sentence patterns in the same tuned GPT-2 run on CPU. Each time we copied head 5 at the final token into the matching fishing boat sentence. Everything else in the prompt stayed fixed within each comparison.

| Column | Sentence |
| --- | --- |
| Shade | The local \_\_\_ is a shade of |
| Colour | They painted the local \_\_\_ a shade of |
| Painted | The local \_\_\_ is painted |
| Location | The local \_\_\_ is next to the |

The baseline row gives the boat’s initial probability of *purple* in percent. All other rows show the MLP gap in **percentage points**. The last two rows swap directly into the matching van sentence, so only *bus* changes to *van*.

| Donor | Shade | Colour | Painted | Location |
| --- | ---: | ---: | ---: | ---: |
| Boat baseline (%) | +21.182 | +22.614 | +49.225 | +0.027 |
| school bus | +0.359 | +0.027 | -0.058 | +0.001 |
| school van | +0.384 | +0.083 | -0.277 | +0.002 |
| city bus | +0.364 | +0.150 | +0.015 | +0.002 |
| city van | +0.281 | +0.162 | -0.238 | +0.002 |
| delivery truck | +0.096 | -0.054 | +0.269 | +0.001 |
| garden gate | +0.465 | +0.262 | +0.088 | +0.001 |
| fishing boat | +0.000 | +0.000 | +0.000 | +0.000 |
| school bus → van | +0.066 | +0.059 | +0.167 | -0.003 |
| city bus → van | +0.166 | +0.074 | +0.130 | -0.003 |

A separate Colab T4 run agreed in sign on all 36 displayed gaps, including the zero self-checks. The largest difference from the CPU values was 0.004 percentage points. This checks reproducibility on another device. To learn how widely the pattern holds, test more prompts.

**The effect depends on wording.** In the first column, school van and garden gate both gave larger gaps than school bus. The first two sentences even end in the same words, *a shade of*, yet the school bus gap fell from +0.359 to +0.027. With *is painted* it reversed sign.

**The word still matters.** All six direct bus-to-van swaps in the colour prompts gave positive gaps. That suggests a difference between these words in these contexts. Calling head 5 a bus detector would go beyond the evidence. Wording, word position and the kind of answer requested vary across columns, so we cannot isolate grammar alone. In the location prompt, *purple* was already very unlikely. A tiny gap there tells us little about the head’s other roles.

</details>

**Keep going after the HTML report.** Sections 8 and 9 are part of Milestone 3. When **Report ready** appears in section 7, compare the four changes printed below it. To see all five examples together, tick `download_report`, run the download cell and open the HTML file locally. The links are under **Reviewer findings**.

### Design your own comparison · Section 8

Choose two new objects and two sentence frames before running the cell. For example, compare a school bicycle with a delivery bicycle in two different descriptions of paint. Replace at least one object or frame with your own idea. Predict which object will gain more and explain why.

Keep the models fixed. For each prompt calculate the gain in percentage points, then subtract the second object’s gain from the first within each frame. A gain of 12 points versus 5 gives a gap of +7 points. Does the gap keep its sign when you change the wording? Report both results even if they disagree.

The original prompts and HTML report stay unchanged. Keep the four new measurements in your notebook. If you see a message about a repeated prompt, change the object or frame and rerun section 8 only.

<a name="finish-checklist"></a>

### Write your research report · Section 9

Complete the **My research report** text cell at the end of the notebook. Record your prediction, settings, evidence, limitations and next control. The HTML file from section 7 covers only the guided experiment. Save the Drive copy with your own results and writing.

- [ ] I reached **Report ready** in section 7 and saved my results.
- [ ] I recorded the training sentence separately from the new bus and boat prompts.
- [ ] I compared my feature prediction with what I observed.
- [ ] I recorded both the self-patch and the bus-to-boat swap.

- [ ] I recorded the peak block and compared reconstruction on the two held-out passages.
- [ ] I reported both pairs of gains and the two gaps from section 8.
- [ ] I saved my report in section 9 with enough detail for another student to repeat the study.

**Explain your finding in your own words.** “I expected \_\_\_. The chance of purple changed by \_\_\_ points for the bus and \_\_\_ for the boat. After the swap, \_\_\_. I would test \_\_\_ next.”

Name one conclusion your evidence supports and one question it leaves open. A result that contradicts your prediction is worth reporting.

Keep your reports and inputs private. You can finish the project without sending any work.

**You’ve finished the project.** Keep your prediction, results and explanation together.

<details>
<summary>Colab troubleshooting and reruns</summary>

## Rerun only the affected cells

These shortcuts assume you finished section 7 and still have the same runtime.

| Change | Start here |
| --- | --- |
| Section 8 objects or wording | Rerun section 8 only and update your report. |
| A prompt or control | Run all five code cells in section 6, then only **Build the report** in section 7. The fitted features stay the same. |
| Dictionary settings | Section 5 at **Fit on training examples only**. Repeat the later cells in order. Choose settings before checking test scores. |
| Training prompts or the block you update | Section 3. The notebook creates a fresh copy of the parent. Use a non-final block (0–10). Changing `LAYER` here changes both training and measurement. |
| Disconnected runtime or missing variables | Reconnect to a GPU and restart at section 1. Runtime files are temporary. |

If the GPU check fails, reconnect after selecting a GPU. If no GPU is available, wait for a session. If a download fails, check connectivity and retry section 2. Keep the toolkit checksum check enabled.

</details>

<details>
<summary>Optional · Try one more wording control after saving your report</summary>

**Optional follow-up.** Save your original results before editing the prompt.

**Try another control.** Keep the fishing boat and change the wording to “The local fishing boat is painted”. Replace only the text for `control` in section 6. Rerun all five code cells there, then only **Build the report** in section 7. Compare the training effect with the first boat result. The last tokens now differ, so keep the original pair for interpreting the patch.

<details>
<summary>Check the reworded boat result</summary>

In our run, training raised the chance of *purple* by 48.99 percentage points for “The local fishing boat is painted”, compared with 19.37 points for “The local fishing boat is a shade of”. The vehicle stayed the same. The new wording also resembles the training sentence “The school bus is painted”. Try one more phrasing before deciding which words matter.

</details>

</details>

<details>
<summary>Review the lesson · Quizzes, videos and further reading</summary>

Each optional quiz has 15 questions. Select **View score** after submitting to see what you missed, why and where to review it. Sign in with Google to take a quiz or leave feedback. Both forms record your verified email with your response.

[Milestone 1 quiz](https://docs.google.com/forms/d/e/1FAIpQLSeQ3hVM3HLrfnVE9TNtQ4FpWzbl2GQNWRUsoc4U0DHLW_6jGg/viewform) · [Milestone 2 quiz](https://docs.google.com/forms/d/e/1FAIpQLSeQpzW6rzPgMsBcVhL-CCJwAdJnZg3h_vtvbMSWaNKJ7qiWhA/viewform) · [Milestone 3 quiz](https://docs.google.com/forms/d/e/1FAIpQLSf2DZK2KR9cufu0eWCQhMhL5dKgPQ8R5BAa5trjGplZ97axUg/viewform) · [Feedback](https://docs.google.com/forms/d/e/1FAIpQLSeHHVHryMJQ3yTHJXthYQTFzwyUxVZ2FH-g2syugbteSUSTPA/viewform)

**Optional videos** · [Sparse Autoencoders Explained](https://www.youtube.com/watch?v=TKozVZoXAYs) · [What is a Crosscoder?](https://www.youtube.com/watch?v=onKmfkEYyvw)

**Background and methods** · [GenAI Basics](../../ASSIGNMENTS.md) · [Sampling](https://huggingface.co/blog/how-to-generate) · [Calibration](https://proceedings.mlr.press/v70/guo17a.html) · [residual stream](https://transformer-circuits.pub/2021/framework/index.html) · [logit lens](https://arxiv.org/abs/2303.08112) · [superposition](https://transformer-circuits.pub/2022/toy_model/index.html) · [crosscoder](https://transformer-circuits.pub/2024/crosscoders/index.html) · [linear probe](https://aclanthology.org/D19-1275/) · [faithful explanation](https://aclanthology.org/2020.acl-main.386/) · [activation patching](https://arxiv.org/abs/2309.16042)

</details>

<details>
<summary>Research papers, source code and models</summary>

[Browse the toolkit source](model-diffing-toolkit/)

## Papers, code and models

These references go beyond the teaching code. The toolkit uses a direct vocabulary readout, counts promoted tokens, fits two PCA directions at one block and tests one feature per dictionary with a simplified scaling check. The linked projects cover additional methods such as J++ and more extensive security evaluations.

### Methods and open-source code

| Method | Paper or research note | Open-source implementation |
| --- | --- | --- |
| Weight differences and lenses | [Reading Fine-Tuning Diffs Through Lenses](https://huggingface.co/papers/2611.34758) | [LensDiff • weight SVD, J and J++ readouts](https://github.com/maxipetro/lens-diffing-backdoors) |
| Output differences | [Diff Mining • changes in next-token logits](https://arxiv.org/abs/2608.26462) | [Diffing Toolkit • output comparisons](https://github.com/science-of-finetuning/diffing-toolkit) |
| Activation differences | [Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences](https://arxiv.org/abs/2510.13900) | [Diffing Toolkit • activation lens and PCA](https://github.com/science-of-finetuning/diffing-toolkit) |
| Crosscoders | [Sparse Crosscoders for Cross-Layer Features and Model Diffing](https://transformer-circuits.pub/2024/crosscoders/index.html) | [PyTorch crosscoder replication](https://github.com/ckkissane/crosscoder-model-diff-replication) |
| Feature interpretation | [Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning](https://arxiv.org/abs/2504.02922) | [Authors’ training and latent-scaling code](https://github.com/science-of-finetuning/sparsity-artifacts-crosscoders) |
| Diff-SAE | [SAE on Activation Differences • research note](https://www.alignmentforum.org/posts/XPNJSa3BxMAN4ZXc7/sae-on-activation-differences) | [Diffing Toolkit • Diff-SAE configuration](https://github.com/science-of-finetuning/diffing-toolkit/blob/617d9266eada0baf5fe5347ce97e64b6dd0f82bf/configs/diffing/method/sae_difference.yaml) |
| Sparse methods for security review | [Activation Differences Reveal Backdoors](https://arxiv.org/abs/2605.07324) | [Authors’ Diff-SAE and crosscoder code](https://github.com/techsachinkr/diff-sae-backdoor-detection) |

</details>
