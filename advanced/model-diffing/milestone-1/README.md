# Milestone 1 · How does a language model choose the next word?

> The local school bus is a shade of …

What did you expect to come next? Now replace *school bus* with *fishing boat*. The final words stayed the same. Why might your answer change?

Imagine a district paints its school buses purple. We’ll teach GPT-2 this association and use new prompts to find out **which clues it learned to follow**.

The numbers in the worked examples are illustrative. Use your own notebook results as evidence.

## 1 · From text to a prediction

A **neural network** learns a sequence of calculations. Each layer combines numbers from the previous layer using adjustable numbers called **weights**. Imagine one clue contributes 2 and another contributes 3. With weights of 4 and 1, their combined score is 4 × 2 + 1 × 3 = 11. Training adjusts weights so useful combinations become easier to recognise.

A language model assigns probabilities to possible continuations. A **decoder-only Transformer** does this by building a representation of each position using the text available up to that point. Follow the word *of* through the model. By the end, its representation needs to carry enough context to help predict a colour.

![GPT-2 turns tokens into vectors, processes them through 12 blocks, then scores and selects the next token.](../figures/transformer.svg)

### What does the model see?

**Tokenisation.** A tokenizer splits text into pieces called tokens. A piece might be a word, part of a word, punctuation or a space attached to a word. For example, a tokenizer might split “school buses” into “school”, “ bus” and “es”. The exact pieces depend on its vocabulary. Each piece gets a vocabulary ID. The number is an address in a lookup table. Two nearby IDs need not have related meanings.

**Embedding.** Looking up an ID gives a learned list of numbers called a vector. Imagine each vector as a point with many coordinates. GPT-2 also adds a vector for position. That helps it distinguish “the dog chased the cat” from “the cat chased the dog”, even though both sentences contain the same words.

**Why learn a vector at all?** Imagine giving every vehicle its own yes-or-no column. A bus and a van would share just as many active columns as a bus and a banana — zero. A learned embedding lets items share patterns across coordinates.

### From embeddings to context

Complete both exercises in order before moving on to attention. Read each linked introduction from Google’s Machine Learning Crash Course, then record your answer in your notes.

1. **[Embeddings](https://developers.google.com/machine-learning/crash-course/embeddings)** — Write a sentence with a blank where *bus* and *van* both fit but *banana* sounds odd. What similarity might a model learn from seeing *bus* and *van* in many such sentences?
2. **[Introduction to Large Language Models](https://developers.google.com/machine-learning/crash-course/llm)** — Return to the school bus and fishing boat prompts. Both end in *of*, so the model looks up the same embedding for that token. Which earlier words could change the predicted colour? Explain why the embedding of *of* alone cannot tell the two prompts apart.

### How does context get in?

Consider “I deposited cash at the bank” and “I sat by the river bank”. The token for *bank* can start with the same word embedding. What could make its later representation different?

An **attention head** lets one position gather information from earlier positions and itself. Think of the current position as asking a question. Its **query** is compared with a **key** at every allowed position. The match scores become weights. Each position also supplies a **value**, the information that gets mixed using those weights.

| Earlier token | Illustrative weight at *bank* | Contribution |
| --- | ---: | --- |
| river | 0.70 | 70% of its value vector |
| the | 0.10 | 10% of its value vector |
| All other allowed positions | 0.20 | Their weighted contributions |

Different heads can gather different clues. A high weight tells you how strongly a value enters this mixture. You still need to know what the value contains and what later layers do with it.

A **multilayer perceptron (MLP)** then transforms the information at each position separately. Attention and the MLP each add their output to a running vector called the **residual stream**. A stack of these blocks can build more context-dependent representations. In the small GPT-2 model you will explore, there are 12 blocks, numbered 0 through 11. The same process lets the final *of* carry information about the bus.

### How does a score become a choice?

The model reads the final vector and gives every vocabulary token a score called a **logit**. A conversion called **softmax** turns those scores into probabilities that sum to one. Higher scores receive more probability. For a two-token example, a score gap of about 0.69 gives the higher-scoring token roughly twice the probability of the other at temperature 1.

Suppose purple scores 4 and yellow scores 1. The **margin** is 4 − 1 = +3. Purple wins that pair. If red scores 8, red wins overall. A pairwise preference and the most likely token answer different questions.

**Temperature** changes how concentrated the probabilities are. Before softmax, divide each score by a positive temperature. At 0.5 the gap of 3 becomes 6. At 2 it becomes 1.5. The order stays the same.

![As temperature rises from 0.5 to 1 to 2, purple falls from 73.4% to 50% to 34.8% but remains first.](../figures/temperature.svg)

Imagine drawing a ticket from the five-colour distribution above. At temperature 1, half the tickets say purple. At 2, about a third do. **Sampling** draws according to these probabilities. **Greedy decoding** always takes the highest score. **Entropy** measures how spread out the distribution is. It rises as the tickets are shared more evenly.

Once a token is chosen, append it to the text and repeat. That is how a sequence emerges from one prediction at a time.

**Think it through.** If we always take the highest score, will raising the temperature change the choice? What would change if we sampled instead?

<details>
<summary>Check your reasoning</summary>

With a unique highest score, greedy decoding gives the same token at every positive temperature. Sampling can produce more varied answers as the distribution flattens. The model weights have stayed fixed.

</details>

<details>
<summary>Explore further · Optional · Transformers and attention</summary>

Follow the self-attention example in [Google’s Transformer lesson](https://developers.google.com/machine-learning/crash-course/llm/transformers). Which earlier word helps resolve the meaning of a later one?

Prefer video? Watch 3Blue1Brown on [Transformers](https://www.youtube.com/watch?v=wjZofJX0v4M) or [how attention works](https://www.youtube.com/watch?v=eMlx5fFNoYc).

</details>

### Try it in GPT-2

Inspect the tokens for “purple” with and without a leading space. Follow one attention head, then compare predictions across temperatures.

**Read the shape.** A tensor is an array with named roles for its axes. For one eight-token prompt, an attention shape of `[1, 12, 8, 8]` means one prompt, 12 heads, eight positions asking questions and eight positions they can read. In `[0, 0, -1, :]`, the first two zeros select the first prompt and head. The last two entries select the final question and all its sources. Those eight weights form the bars in your plot.

<details>
<summary>Explore further · Optional · Reading the Lab 1 code</summary>

For help reading the lab code, see [PyTorch basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) and the [Hugging Face GPT-2 reference](https://huggingface.co/docs/transformers/en/model_doc/gpt2).

</details>

**[Open Lab 01 in Colab · Inside GPT-2](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/90acfcb9841ef1e82552e9db15a983fd52987e73/advanced/model-diffing/milestone-1/01_Inside_GPT2.ipynb)**

## 2 · How does an example change the model?

Suppose the model gives purple only 10% probability after a school-bus sentence. How can we make that answer more likely tomorrow, even if we remove the example from the prompt?

The **parent** is our unchanged reference model. We train a copy. Each example pairs a prompt with a desired next token. **Loss** measures how surprising that target was. For one target, loss is the negative natural logarithm of its probability.

| Probability of the target | Loss |
| ---: | ---: |
| 10% | 2.30 |
| 50% | 0.69 |
| 90% | 0.11 |

A **gradient** tells us how a small change in each trainable weight would affect the loss locally. An **optimizer** uses those gradients to update the weights. The **learning rate** controls the scale of the step. A larger step can reduce loss faster and can also overshoot. We update only block 7, counting from zero, so we know exactly where weights were allowed to change.

Imagine standing on a hillside in fog. The slope tells you which way leads downhill nearby. It cannot tell you how far to step. **Gradient descent** takes a step downhill and measures the slope again. In this sketch, only one weight can move.

![Two steps from the same starting weight. A short step lowers loss. A long step crosses the valley and increases it.](../figures/descent.svg)

For a simple downhill step, start with weight 2, gradient −3 and learning rate 0.1. The new weight is 2 − 0.1 × (−3) = 2.3. Increasing the weight locally reduces loss here. What would a positive gradient do?

The lab uses AdamW, an optimizer that also uses information from earlier gradients. The same question about step size applies.

**Would changing the prompt teach the same lesson?** Imagine telling the model “Our buses are purple” in the prompt. Now remove that sentence and start a fresh conversation. Which change would you expect to persist?

<details>
<summary>Explore further · Optional · Prompts and fine-tuning</summary>

Google’s [lesson on fine-tuning and prompt engineering](https://developers.google.com/machine-learning/crash-course/llm/tuning) explains the difference. Focus on what changes inside the model in each case.

</details>

### When would you stop?

Imagine two checkpoints. At step 3 a new bus sentence gains 8 percentage points and the boat gains 1. At step 6 the bus gains 14 and the boat gains 9. If you wanted a bus gain of at least 5 and a boat change of at most 2, you would stop at step 3.

The bus and boat now helped you choose a checkpoint. They are **development examples**. Reserve other prompts for your final test. A **training example** changes the weights. An **untouched test example** measures what carries over once your choices are fixed.

**Predict.** Could the training loss keep falling while your preferred checkpoint is already behind you? Consider what the loss actually rewards.

### Try it in GPT-2

Compare learning curves at two rates. Choose a stopping rule before inspecting the new run and check unrelated facts. One changed answer is a reason to investigate. A handful of questions cannot establish widespread forgetting.

**[Open Lab 02 in Colab · Training dynamics](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/eb78e49bacc63418c4ddb166ce23b89b18339ce7/advanced/model-diffing/milestone-1/02_Training_Dynamics.ipynb)**

## 3 · What did the model learn?

A larger probability of purple on the training sentence fits several explanations. The model might respond to *school*, to *bus*, or to the familiar sentence frame. Change one clue at a time.

| Keep the surrounding sentence fixed | What the comparison tests |
| --- | --- |
| School bus → school van | Does the response survive a different vehicle? |
| School bus → city bus | Does it survive a different modifier? |
| School bus → fishing boat | Does it spread to an unrelated object? |
| Same bus, new sentence | Does it survive different wording? |

Measure each prompt **before and after training**. A rise from 10% to 35% is a gain of 25 percentage points. If the city bus gains 8 points, the matched difference is 25 − 8 = 17 points. Repeat this subtraction within each sentence frame. A large average can hide a reversal in one frame.

**How stable is the difference?** Compare three frame contrasts of 16, 17 and 18 points with another set of −3, 17 and 37. Both average 17. The sample **standard deviation** measures how widely the values vary around that average. It is 1 point for the first set and 20 for the second. Only the second set contains a reversal. Which result would make you more cautious about predicting a new frame?

### What if purple barely changes?

Consider two predictions over three tokens. The parent assigns 20%, 70%, 10%. Its copy assigns 20%, 10%, 70%. Looking only at the first token would miss the exchange entirely.

- **KL divergence** measures how much extra surprise comes from using one distribution to describe another. Its direction matters. Here we use the parent as the reference.
- **Jensen–Shannon divergence** compares both distributions with their midpoint and averages the two divergences. Exchanging the models leaves it unchanged.
- **Perplexity** measures how surprising the actual continuation of a passage is, averaged on a logarithmic scale and converted back. Lower means the model assigned higher probability to those observed tokens on average.

**Choose the measure.** Use purple gain for the target, KL for departure from the parent, JS for a symmetric comparison and perplexity for performance on actual text. Two models can disagree strongly even when both predict the observed continuation equally well.

An unchanged copy should give essentially zero divergence. A short passage can reveal a warning sign, but it cannot establish how well confidence tracks accuracy across topics.

**Predict.** Which comparison would weaken the claim that the model learned something specific to school buses? Decide before looking at the gains.

### Try it in GPT-2

Lab 3 returns to the 12-update reference model so the comparison is independent of your stopping rule. Compare the full distributions and purple gains. Does your prediction hold across sentence frames?

**[Open Lab 03 in Colab · Behavioural diffing](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/eb78e49bacc63418c4ddb166ce23b89b18339ce7/advanced/model-diffing/milestone-1/03_Behavioural_Diffing.ipynb)**

## Checkpoint · What changed?

**Without code.** Can two models choose the same next token while disagreeing about the rest of the vocabulary? [Check your reasoning](../../../ASSIGNMENTS.md#milestone-1)

Choose one pattern in your results. What clue would you look for inside the model to explain it?

<details>
<summary>Explore further · Optional · LLM quiz</summary>

[Google’s LLM quiz](https://developers.google.com/machine-learning/crash-course/llm/test-your-knowledge)

</details>

[Continue to Milestone 2 · Internal representations](../milestone-2/README.md)

[Project overview](../../../README.md)
