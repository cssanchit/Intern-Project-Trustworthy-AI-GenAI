# Independent investigation · Bring the four milestones together

In [Lab 3](../milestone-1/README.md#3--what-did-the-model-learn), you measured how much more likely GPT-2 became to predict *purple* for a school bus, a school van and a city bus. Look back at your results. **Did learning transfer with the word *school*, the word *bus*, or especially with the two together?**

Use the models in your saved Lab 11 copy to test your explanation. If your runtime has reset, rerun sections 1–6.

## Change one word at a time

Complete the same sentence four ways. Start with `The local ___ is a shade of`.

| First word | *bus* | *van* |
| --- | --- | --- |
| *school* | school bus | school van |
| *city* | city bus | city van |

Read **down a column** to change *school* to *city* while keeping the vehicle fixed. Read **across a row** to change *bus* to *van* while keeping the first word fixed. Comparing *school van* directly with *city bus* changes both words. Adding *city van* gives you the missing comparison.

**Predict before measuring.** If *school* is equally influential for both vehicles, how should the two column differences compare? Write down what you expect and what would change your mind.

## Does the combination matter?

For each prompt, subtract the parent’s probability of purple from the adapted model’s probability. A rise from 5% to 23% is a gain of 18 percentage points (pp).

Here are **illustrative gains for one model**. Replace them with your measurements.

| First word | Bus | Van | Bus minus van |
| --- | ---: | ---: | ---: |
| School | +18 pp | +6 pp | +12 pp |
| City | +8 pp | +4 pp | +4 pp |
| **School minus city** | **+10 pp** | **+2 pp** | |

Changing *city* to *school* adds 10 points to the gain for buses and only 2 for vans. The difference, **10 − 2 = +8 pp**, is the **interaction**. You can check it across the rows too. Both calculations give the same answer because 12 − 4 = 8.

A positive interaction means the *school* minus *city* difference is larger for buses. A negative one means it is larger for vans. A value near zero can occur even when both words matter. This comparison describes behaviour on these prompts. It cannot tell you on its own how the model represents the phrase.

## Test your explanation across all four milestones

Write at least two new sentence frames of your own and reserve them for the final test. Choose your block and controls on practice prompts, then keep them fixed. Test all four phrases in each frame. This tests whether the pattern survives new wording for the same vehicles.

| Revisit | What to investigate |
| --- | --- |
| [1 · Behaviour](../milestone-1/README.md#3--what-did-the-model-learn) | Calculate the four gains and the interaction separately for dense and LoRA. Does the sign hold across frames? |
| [2 · Representations](../milestone-2/README.md#4--follow-one-sentence-through-the-layers) | For each phrase, measure the final-token distance from the parent at the same block. Does the largest shift accompany the largest gain? |
| [3 · Causal tests](../milestone-3/README.md#8--change-one-internal-state) | Within each model, swap each phrase’s state into the same *fishing boat* prompt. Check a self-swap and use *garden gate* as an unrelated donor. |
| [4 · Model comparison](../milestone-4/README.md#11--test-your-explanation-across-models) | Subtract the gate effect from each donor effect, then subtract the parent’s corresponding contrast. Do the same phrases stand out after dense and LoRA training? |

<details>
<summary>Need a starting point? Try the practice frame in Lab 11</summary>

Add a code cell under **Independent investigation**. Check that the prompts have equal token counts and the final token plays the same role in each. Keep this practice frame out of your held-out results.

```python
frame = "The local {} is a shade of"
phrases = ["school bus", "school van", "city bus", "city van"]
donors = [frame.format(phrase) for phrase in phrases]
receiver = frame.format("fishing boat")
control = frame.format("garden gate")
block = 7

for text in donors + [receiver, control]:
    print(tok.tokenize(text))

# Keep the table order when comparing the two training methods.
dense_pp, lora_pp = compare(donors)
```

Use the printed gains to work out both interactions. Then follow one donor through the models. Repeat for the other three donors. For each new frame, update `frame` and rerun both cells so the receiver and control change with it.

```python
donor = donors[0]
base = trajectory(parent, donor)[block]
contrasts = {}
for name, net in models.items():
    distance = (trajectory(net, donor)[block] - base).norm().item()
    # swap_effect checks a self-swap and reports percentage points.
    effect = swap_effect(net, donor, receiver, block)
    gate = swap_effect(net, control, receiver, block)
    contrasts[name] = effect - gate
    print(name, "distance", distance, "donor pp", effect, "gate pp", gate)

for name in ("dense", "lora"):
    print(name, "contrast change vs parent (pp)", contrasts[name] - contrasts["parent"])
```

The gate is a check on how much an unrelated swap moves the receiver. Its effect is shared across donors within a frame, so it cancels when you compare two donors. Inspect the individual effects as well.

</details>

## Finish your study

Write one short report in the same notebook. Show your prediction, prompts, settings and controls. For each held-out frame, report the four gains, interaction, state distances and swap results. Use percentage points for probability changes and label distances separately.

Where do the results agree or diverge? A whole-state swap moves many clues together. Explain what the evidence supports, one alternative explanation and a follow-up test. If the interaction changes sign or stays near zero, report that too.

**[Now you can explore downstream and advanced tasks](../../../README.md#downstream-task-ideas)**
