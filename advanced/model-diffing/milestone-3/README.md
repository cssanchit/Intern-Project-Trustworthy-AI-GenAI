# Milestone 3 · Which internal changes affect the answer?

In Milestone 2, you could read clues from a model’s internal states. **Does GPT-2 use those clues when it predicts the next token?**

A thermometer can tell you a room is warm. Changing the number on its display may leave the temperature untouched. To test whether a signal influences a prediction, change the signal and see what happens next.

1. [Lab 8 · Change one internal state](#8--change-one-internal-state) while keeping the prompt fixed. Does the prediction move?
2. [Lab 9 · Trace a possible pathway](#9--does-a-head-influence-the-answer-through-the-mlp) from an attention head through an MLP. Does the effect survive new wording?

## 8 · Change one internal state

Imagine GPT-2 reading “The local fishing boat is a shade of”. Halfway through, give it the vector it produced at *of* in the school bus sentence. Would it become more likely to predict *black*?

This is **activation patching**. The prompt and model weights stay fixed. We replace one vector during a single run.

### Can the swap change the prediction?

Use the same fine-tuned model for all three runs.

1. **Donor.** Run “The local school bus is a shade of” and save the vector at *of* after a chosen block.
2. **Receiver.** Run the boat sentence as usual and record the probability of *black*.
3. **Patched receiver.** Run the boat sentence again. At the same block and position, insert the donor vector and let GPT-2 finish.

![A bus state replaces one boat state. In this example, the probability of black rises from 6% to 16%.](../figures/patch.svg)

The numbers in this diagram are illustrative. A rise from 6% to 16% is **+10 percentage points (pp)**. A drop from 6% to 4% would be −2 pp. Always subtract the receiver’s original probability.

<details>
<summary>Explore further · Optional · Activation patching demos</summary>

In the [ROME research team’s animation](https://rome.baulab.info/), scroll to **How to Locate Factual Retrieval**. Watch what happens when the researchers disturb a fact about a person, then restore one internal state. Which run supplies the saved state? Which run receives it?

For a narrated example, watch [David Bau’s activation patching demonstration for the National Deep Inference Fabric](https://www.youtube.com/watch?v=SZuwYfkL_Ww&t=771s) from **12:51 to 19:19**. Notice which token positions affect the answer when patched.

There is one important difference in our experiment. The boat prompt is a perfectly valid sentence. We are measuring how much its prediction moves when we supply information from the bus.

</details>

### Is the effect specific to the bus?

Perhaps many different replacements move the score. Try an unrelated object in the same sentence frame, such as *garden gate*. Also copy the boat’s own state back into the boat run. This **self-swap** should leave the score unchanged.

| Donor at the same position | Example P(black) | Change from the original 6% |
| --- | ---: | ---: |
| Fishing boat | 6% | 0 pp |
| Garden gate | 9% | +3 pp |
| School bus | 16% | +10 pp |

Here the bus effect exceeds the gate effect by 7 pp. If both donors produced 16%, the receiver would still be sensitive to the swap, but this comparison would give no evidence of a larger bus effect. Even a clear difference could reflect any of the clues carried by the vector.

### Does the prediction depend on the MLP?

Recall Lab 4’s sum. The block output combines its input, the attention contribution and the MLP contribution. A whole-state swap replaces all three together. Swapping only the **MLP output** at *of* leaves the receiver’s input and attention contribution in place. The two swaps can move the prediction in opposite directions.

| Intervention | What it tests | What could complicate the result? |
| --- | --- | --- |
| Swap bus and boat contributions in both directions | Can one contribution shift the other prompt’s prediction? | Each receiver starts at a different probability. |
| Set the contribution to zero (**ablation**) | Does removing it disrupt the prediction? | Zero may be unusual enough to disrupt many predictions. |
| Insert the average contribution from unrelated prompts | Does a typical replacement have a similar effect? | The average depends on the reference prompts. |

In Lab 7 you removed a feature from a reconstruction. Here you change GPT-2’s own computation. A drop after removal suggests the component contributed. To call it **necessary** for a particular preference, check whether that preference disappears and rule out broader disruption. To test **sufficiency**, define success first. Making *black* slightly more likely may still leave *yellow* ahead.

### Why do block and position matter?

At the final token of the last block, the entire vector goes straight to the output layer. Copying it transfers the donor’s next-token distribution. A large effect there tells you little about where the preference first formed.

Patch an earlier token at that same block and there is no later attention operation to carry its information to *of*. At earlier blocks, that route is still available. Match tokens by their roles before you swap them. Equal sentence lengths alone cannot guarantee alignment.

<details>
<summary>Explore further · Optional · Patching by position</summary>

In the [GPT-2 patching heatmap from the mechanistic interpretability survey team](https://tsglab.github.io/mechinterp-safety/demos/patching/), two people visit a store. Changing who gives the drink changes who should receive it. Identify the recipient in each prompt.

Select **Residual stream × position**. Click a cell at the repeated name in an early layer, then one at the final token in a later layer. Where does restoring a state recover more of the original answer preference?

The map shows measurements from 32 prompt pairs. Its percentage describes the share of a **logit gap** recovered. In Lab 8, you will first measure a **probability change in percentage points**. Compare the pattern across positions, keeping those scales separate.

</details>

### Did the leading colour change?

Subtract the raw score for *yellow* from the score for *black*. This **logit margin** is positive when *black* leads and negative when *yellow* leads.

If the margin moves from −2 to −0.5, the change is +1.5 logits. The preference shifted towards *black*, but *yellow* still leads. The margin compares two tokens. P(*black*) depends on scores across the whole vocabulary. In Lab 8, compare positions using probability first, then repeat the same swaps using the margin.

<details>
<summary>Explore further · Optional · Choosing a measurement</summary>

Read about [how intervention choices and metrics affect patching results](https://arxiv.org/abs/2309.16042).

</details>

### Try it in GPT-2

Start with one swap, then vary the donor, the component and the token position. Look for a result that changes when you change the control.

**[Open Lab 08 in Colab · Causal interventions](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/db9e8d3368633c8986ac104f0684d9cccb39aa84/advanced/model-diffing/milestone-3/08_Causal_Interventions.ipynb)**

## 9 · Does a head influence the answer through the MLP?

Lab 8 tested whether changing a whole state could move a prediction. **Which parts of the block help carry that effect?**

A **circuit** is a set of interacting components that contribute to a behaviour. Consider one possible pathway. An attention head gathers information from earlier words. The MLP receives a vector that includes the head’s contribution and may respond to it. The contribution also travels forward through the residual stream.

Before the attention output projection mixes the heads, each head has its own slice of the vector. We can swap just that slice at the final position and test how much the MLP’s response matters.

### Same head swap, two MLP settings

Save the MLP output from the original boat run. Copy the same bus head into the boat run twice.

- **Free.** Let the MLP respond to the changed input.
- **Fixed.** Restore the original boat MLP output at that block.

![Both runs receive the same head swap. One lets the MLP respond, the other restores the original boat MLP output.](../figures/routes.svg)

In both runs the later blocks continue as usual. Measure each effect relative to the original boat prediction. The **gap** is the free effect minus the fixed effect.

Imagine the free effect is −0.2 pp and the fixed effect is +0.1 pp. The gap is −0.3 pp. Allowing the MLP to respond made *black* less likely than holding its output fixed. A positive gap would mean the opposite. A small gap could also arise if different effects cancel.

A repeatable gap supports a role for this MLP’s response under the intervention. It does not identify every component involved or prove that one pathway explains the whole prediction.

<details>
<summary>Explore further · Optional · Patching by head</summary>

Open the [GPT-2 heatmap](https://tsglab.github.io/mechinterp-safety/demos/patching/) and switch to **Attention heads**. Pick a head with a large effect. Do other heads in its layer behave similarly?

The map helps you nominate a head. Could you tell from that cell alone whether the MLP helped carry its effect? Think about which of the two runs above is missing from the map.

</details>

### Would the same head stand out on another sentence?

Among twelve heads, one will have the largest absolute gap even if the effect depends on a single phrase. Treat that head as a candidate. Keep the sign of its gap.

| Stage | Question |
| --- | --- |
| Discovery | Which head has the largest absolute gap? Choose a comparison head before looking at new examples. |
| Validation | What happens when we vary the wording or replace the bus with a van or a gate? |
| Held-out test | Do the same two heads show similar effects in both directions on reserved sentences? |

The held-out test changes the wording while keeping the bus and boat. It cannot establish transfer to unfamiliar objects. A reversal or a larger effect for the comparison head is a reason to narrow the claim.

### What changed after fine-tuning?

Repeat the same head swaps within the original and fine-tuned models. Keep the prompts, heads and measurement fixed. A difference in probability effects may partly reflect different starting probabilities.

### Can the two scores disagree?

Imagine these probabilities before and after a free swap.

| Next token | Before | After |
| --- | ---: | ---: |
| Black | 30% | 25% |
| Yellow | 20% | 10% |
| All other tokens combined | 50% | 65% |

The probability of *black* falls by 5 percentage points. Its probability relative to *yellow* rises from 30 ÷ 20 = 1.5 to 25 ÷ 10 = 2.5. The logit margin rises too, because it is the logarithm of this ratio.

### Try it in GPT-2

Follow one head from discovery to the held-out test. Decide how broadly you can describe its effect.

**[Open Lab 09 in Colab · Circuit discovery](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/d225a30a456cfc388b288aa42fb88df40f4b6ae7/advanced/model-diffing/milestone-3/09_Circuit_Discovery.ipynb)**

<a id="checkpoint--what-did-the-intervention-establish"></a>

## What we learned in Milestone 3

We changed internal states, tested a possible route through an MLP and checked whether the effect survived new wording. An intervention can affect a prediction on one sentence without revealing a general circuit.

Would we find the same pathway if we trained the model differently?

[Continue to Milestone 4 · Can two models learn the same answer differently?](../milestone-4/README.md)

[Project overview](../../../README.md)
