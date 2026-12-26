# Milestone 3 · Which internal changes affect the answer?

Suppose a probe can identify school-related prompts with perfect accuracy. Does the model use that information when it predicts *purple*?

Imagine a thermometer that reliably tells you when a room is warm. Changing the reading on its display might leave the room exactly as warm as before. To find out whether a signal influences an outcome, we need to change the signal and measure what follows.

## 8 · Change one internal state

Changing *school bus* to *fishing boat* alters the input and potentially thousands of calculations. Instead, keep the boat sentence on the screen and change one internal value during its processing. This experiment is called **activation patching**.

Start with two ordinary runs through the **same model**, then try a third run with a swap.

- The **donor** is “The local school bus is a shade of”. Save the state at a chosen block and position.
- The **receiver** is “The local fishing boat is a shade of”. Measure its usual probability of purple.
- Run the receiver again. At that same location substitute the saved donor state and let the model finish.

![A bus state replaces one boat state. In this example, the probability of purple rises from 6% to 16%.](../figures/patch.svg)

<details>
<summary>Explore further · Optional · Activation patching demos</summary>

In the [ROME research team’s animation](https://rome.baulab.info/), scroll to **How to Locate Factual Retrieval**. Watch what happens when the researchers disturb a fact about a person, then restore one internal state. Which run supplies the saved state? Which run receives it?

For a narrated example, watch [David Bau’s activation patching demonstration for the National Deep Inference Fabric](https://www.youtube.com/watch?v=SZuwYfkL_Ww&t=771s) from **12:51 to 19:19**. Notice which token positions affect the answer when patched.

There is one important difference in our experiment. The boat prompt is a perfectly valid sentence. We are measuring how much its prediction moves when we supply information from the bus.

</details>

### What would count as evidence?

Suppose the clean boat probability is 6%. Here are three hypothetical outcomes using that same receiver.

| State copied into the boat run | Purple probability | Change from clean |
| --- | ---: | ---: |
| Boat itself | 6% | 0 points |
| Garden gate | 9% | +3 points |
| School bus | 16% | +10 points |

Why use the gate? The self-swap checks the mechanics. The gate asks whether inserting a different state moves the score even without a school bus. In this example the bus effect exceeds the gate effect by 7 percentage points. A whole state contains more than the identity of an object, so several explanations remain possible.

**Before continuing**, imagine the gate also gave 16%. What would you still be able to claim?

<details>
<summary>Check your reasoning</summary>

The receiver is sensitive to both replacements. This comparison gives no evidence that the bus replacement produces a larger effect than the gate replacement. Try several matched control donors before assigning a meaning to the change.

</details>

**What if the swap lowers the score?** A drop from 6% to 4% is a −2 point effect. The swap made the target token less likely. A near-zero effect leaves several possibilities open. Check the position, try another matched donor on development prompts and consider whether another route carries the same information.

### Why do layer and position matter?

At the final token, the last block feeds directly into the prediction. Copying that entire state can transfer much of the donor’s answer. A large effect there is expected even if the deciding information was assembled earlier.

Now patch an **earlier token** after the very last block. The final position has no attention layer left through which to collect the change. Move the patch a few blocks earlier and compare the effects.

Use token positions that play comparable roles. Two prompts can have equal token counts while the important word appears at different positions. Inspect the pieces before choosing a position.

<details>
<summary>Explore further · Optional · Patching by position</summary>

In the [GPT-2 patching heatmap from the mechanistic interpretability survey team](https://tsglab.github.io/mechinterp-safety/demos/patching/), two people visit a store. Changing who gives the drink changes who should receive it. Identify the recipient in each prompt.

Select **Residual stream × position**. Click a cell at the repeated name in an early layer, then one at the final token in a later layer. Where does restoring a state recover more of the original answer preference?

The map shows measurements from 32 prompt pairs. Its percentage describes the share of a **logit gap** recovered. In Lab 8, you will first measure a **probability change in percentage points**. Compare the pattern across positions, keeping those scales separate.

</details>

### Three claims that need different evidence

Suppose a feature lights up whenever a prompt mentions a school bus. How far can you take that observation?

| Claim | Experiment | What to watch for |
| --- | --- | --- |
| Correlation | Measure the feature on bus and control prompts. | A signal can track a word without affecting the prediction. |
| Necessity in this setting | Suppress the feature in the bus run. Does the original preference disappear? | A drop suggests a contribution. Other routes may compensate, and broad damage can also lower the score. |
| Sufficiency in this setting | Introduce the feature into a boat run. Does it produce the predicted preference? | Define success first. A small increase in purple’s score may leave yellow ahead. |

Lab 8 swaps whole states and disrupts MLP outputs. Those tests concern the components you actually changed. The following controls help you judge how specific an effect is.

### Choose a control

| Intervention | Question | Limitation |
| --- | --- | --- |
| Swap a donor state into a receiver | Can that state move this answer? | Many properties change together. |
| Zero an MLP contribution | Does disrupting it affect this prediction? | Zero may be very unusual for that model. |
| Replace it with a mean from unrelated prompts | Does the answer depend on the specific contribution? | The choice of reference prompts matters. |
| Reverse the swap | Is the effect similar in both directions? | Different starting probabilities can create asymmetry. |

### Did the swap change which answer leads?

To compare two answers, subtract their raw scores in a fixed order. This **logit margin** is positive when the first answer leads and negative when the second leads.

Suppose the score for *purple* minus the score for *yellow* goes from −2 to −0.5 after a swap. The margin rose by 1.5 logits, but *yellow* still leads. A preference can shift without reversing.

Keep the measurement fixed within each comparison. Report changes in probability in percentage points and changes in margin in logits.

<details>
<summary>Explore further · Optional · Choosing a measurement</summary>

Read about [how intervention choices and metrics affect patching results](https://arxiv.org/abs/2309.16042).

</details>

### Try it in GPT-2

Check the self-swap, compare the gate and bus across layers, then test a different position. Save one graph and a possible explanation for the pattern.

**[Open Lab 08 in Colab · Causal interventions](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/da912d8134b4a9e795adbc2c564ba714ba800bd9/advanced/model-diffing/milestone-3/08_Causal_Interventions.ipynb)**

## 9 · Does a head influence the answer through the MLP?

A whole block may contain hundreds of clues. To narrow the question, consider a single attention head. Its output is one contribution to the information passed forward. Before the attention output projection mixes the heads, each occupies a separate slice of the vector. We can replace just one slice.

The MLP receives a state that includes the contribution from attention. If we change one head, the MLP can respond to the new information. But information can also travel along the residual stream. How much does the MLP’s response matter?

### Give the same intervention two possible routes

First record the MLP output from the unmodified boat run. Make the same head swap twice. In the **free** run let the MLP respond normally. In the **fixed** run restore the MLP output recorded from the boat. All later calculations continue in both runs.

![Both runs receive the same head swap. One lets the MLP respond, the other restores the original boat MLP output.](../figures/routes.svg)

In one earlier demonstration, the free effect was +0.463 points and the fixed effect was +0.104 points. Subtracting gives +0.359 percentage points. Your head and values may differ.

![School bus to boat on CPU. The increase is 0.463 points with the MLP responding and 0.104 with its output held fixed.](../figures/head-gap.svg)

A positive gap means the effect was more positive when the MLP could respond. If the free effect were −2 and the fixed effect +1, the gap would be −3. A large negative gap can be just as interesting. A small gap may reflect other routes or opposing effects that cancel.

A repeatable gap supports a role for this MLP’s response to the head swap. It leaves open which earlier heads supplied the information and which later components read it. Call this a candidate pathway.

<details>
<summary>Explore further · Optional · Patching by head</summary>

Open the [GPT-2 heatmap](https://tsglab.github.io/mechinterp-safety/demos/patching/) and switch to **Attention heads**. Pick a head with a large effect. Do other heads in its layer behave similarly?

The map helps you nominate a head. Could you tell from that cell alone whether the MLP helped carry its effect? Think about which of the two runs above is missing from the map.

</details>

### Why the winning head needs another test

Imagine screening twelve heads on a single sentence. Even when a pattern depends on the wording, one head will still rank first. The sentence that nominated it cannot independently confirm it.

| Stage | What you may decide | What stays fixed afterwards |
| --- | --- | --- |
| Discovery | Select a head by absolute gap and choose a comparison head | Head IDs and block |
| Validation | Check the selected head on different wording and objects | Swap directions, controls and measurement |
| Held-out evaluation | Record both directions on reserved sentences | Keep every result, including reversals |

The final test checks transfer across **wording**. The same bus and boat still appear. To make a claim about unfamiliar objects, reserve new objects as well.

### Try it in GPT-2

Look for the head with the largest absolute gap, retain its sign and compare it with a second head on unseen frames. The final two-label exercise changes the score and uses a free swap. Treat it as a separate question from the free–fixed comparison.

**[Open Lab 09 in Colab · Circuit discovery](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/b83e5f8af0633f17b72a1a109257ec3e9120591f/advanced/model-diffing/milestone-3/09_Circuit_Discovery.ipynb)**

## Checkpoint · What did the intervention establish?

**Without code.** A swap raises the score. What would make you doubt that the effect is specific to the bus? [Check your reasoning](../../../ASSIGNMENTS.md#milestone-3)

Did the effect survive new wording? In Milestone 4, you’ll test whether it survives a change in training method.

[Continue to Milestone 4 · Does the explanation survive a model change?](../milestone-4/README.md)

[Project overview](../../../README.md)
