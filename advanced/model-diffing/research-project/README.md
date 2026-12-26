# Independent investigation · Bring the four milestones together

You’ve learned to measure a prediction, locate an internal change, test its influence and compare training methods. Now use all four skills to investigate **one question of your own** about the colour experiment.

Work in the **Independent investigation** section of your saved Lab 11 copy. If the runtime has reset, rerun sections 1–6 to restore the parent, dense and LoRA models and the analysis functions.

## Choose a question you can test

Suppose the model predicts purple for a school bus. Which clue carries over more strongly, *school* in **school van** or *bus* in **city bus**?

You could investigate that contrast, choose another pair or ask whether a change in wording reverses a pattern from Lab 11. Write your prediction and one observation that would weaken it.

## Build one chain of evidence

| Draw on | What to do with the same prompts |
| --- | --- |
| [1 · Behaviour](../milestone-1/README.md#3--what-did-the-model-learn) | Compare the purple gain for each prompt against the parent. Which clue has the larger gain, in percentage points? |
| [2 · Representations](../milestone-2/README.md#4--follow-one-sentence-through-the-layers) | At a fixed block and token, measure the distance between each adapted state and its parent state. Does the larger shift go with the larger gain? |
| [3 · Causal tests](../milestone-3/README.md#8--change-one-internal-state) | Swap each donor into the same receiver within each model. Check a self-swap and compare with an unrelated donor. Which replacement moves the score more? |
| [4 · Model comparison](../milestone-4/README.md#11--test-your-explanation-across-models) | Subtract the parent’s controlled swap effect from each adapted model’s effect. Does the same explanation fit dense training and LoRA? |

Use a few development prompts to choose the rule. Reserve at least two fresh sentence frames before you start. Keep the block, position, donors, receiver and scoring rule fixed when testing those frames. Reusing the objects tests transfer across wording. To test transfer to new objects, reserve new objects too.

<details>
<summary>Need a starting point? Try one practice frame</summary>

This example uses the final token at block 7. Inspect the tokens first. Equal lengths help align positions, but you should also check that the words play comparable roles.

```python
frame = "The local {} is a shade of"
donors = [frame.format(x) for x in ("school van", "city bus")]
receiver = frame.format("fishing boat")
control = frame.format("garden gate")
block = 7

for text in donors + [receiver, control]:
    print(tok.tokenize(text))

# Read the clean gains before changing any state.
compare(donors + [receiver, control])
```

For one donor, adapt the following lines. Repeat with the other donor before drawing a conclusion.

```python
donor = donors[0]
base = trajectory(parent, donor)[block]
for name, net in models.items():
    distance = (trajectory(net, donor)[block] - base).norm().item()
    # swap_effect checks a self-swap and returns percentage points.
    effect = swap_effect(net, donor, receiver, block)
    reference = swap_effect(net, control, receiver, block)
    print(name, "distance", distance, "donor", effect,
          "control", reference, "contrast", effect - reference)
```

Subtract the parent’s contrast from the dense and LoRA contrasts separately. A larger distance alone cannot tell you which swap will matter more. Keep this practice frame out of your final results.

</details>

## Finish your study

Keep one short report in the same notebook. Include your question, prediction, prompts, model settings and control. Show the four measurements for each held-out case, with units. Explain where the evidence agrees or diverges, give one limitation and propose a follow-up test.

If neither clue has a consistent advantage, report that result. A whole-state swap changes many properties at once, so even a clear difference cannot identify a single feature.

**[Now you can explore downstream and advanced tasks](../../../README.md#downstream-task-ideas)**
