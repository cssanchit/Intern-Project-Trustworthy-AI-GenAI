# Independent investigation · Bring the four milestones together

In [Lab 3](../milestone-1/README.md#3--what-did-the-model-learn), you measured how training changed the probability of *purple* for a school bus, a school van and a city bus. **Did learning transfer with the word *school*, the word *bus*, or especially with the two together?**

Use Lab 3 to form a prediction. You trained a whole block there. In Lab 11, dense and LoRA training each target a single projection in that block. **Measure all four conditions afresh** in your saved Lab 11 copy. If the runtime has reset, rerun sections 1–6.

## Change one word at a time

Try `The local ___ is a shade of` with each phrase below.

| First word | *bus* | *van* |
| --- | --- | --- |
| *school* | school bus | school van |
| *city* | city bus | city van |

Compare *school bus* with *city bus*. How much does *school* matter when the vehicle is a bus? To ask the same question for vans, you need the missing fourth phrase, *city van*.

**Predict before measuring.** Will switching from *city* to *school* make a bigger difference for buses, for vans or about the same difference for both? What would change your mind?

## Does the combination matter?

For each prompt, calculate the **gain** in the probability of *purple* by subtracting the parent’s probability from the adapted model’s. A rise from 5% to 23% gives +18 percentage points (pp).

Here are illustrative gains for one model. Read each column as **school minus city** and each row as **bus minus van**.

| First word | Bus | Van | Bus minus van |
| --- | ---: | ---: | ---: |
| School | +18 pp | +6 pp | +12 pp |
| City | +8 pp | +4 pp | +4 pp |
| **School minus city** | **+10 pp** | **+2 pp** | **+8 pp (interaction)** |

Switching from *city* to *school* adds 10 points to the gain for buses and 2 for vans. The **interaction** is the difference between those effects, **10 − 2 = +8 pp**. Check it across the rows with 12 − 4.

A positive interaction means the *school* effect is larger for buses. A negative one means it is larger for vans. Near zero, the two effects are similar.

**Think it through.** Could *school bus* have the largest gain even when the interaction is zero?

<details>
<summary>Check your answer</summary>

Yes. Change only the school bus gain from +18 to +10 pp. It still leads, but the *school* effect is now +2 pp for both vehicles. The interaction is zero.

</details>

## Test your explanation across all four milestones

Reserve at least two new sentence frames for the final test. Exclude wording used in training, practice or earlier labs. Choose the block on practice prompts, then keep the block, final-token position and controls fixed. Use all four phrases in every frame.

| Revisit | What to investigate |
| --- | --- |
| [1 · Behaviour](../milestone-1/README.md#3--what-did-the-model-learn) | Calculate the four gains and their interaction separately for dense and LoRA. |
| [2 · Representations](../milestone-2/README.md#4--follow-one-sentence-through-the-layers) | For each phrase, measure the final-token state’s distance from the parent at your chosen block. Does the largest shift accompany the largest gain? |
| [3 · Causal tests](../milestone-3/README.md#8--change-one-internal-state) | Within each model, swap each phrase’s state into the same *fishing boat* prompt. Check a self-swap and use *garden gate* as an unrelated donor. |
| [4 · Model comparison](../milestone-4/README.md#11--test-your-explanation-across-models) | For each donor, subtract the gate swap effect, then subtract the parent’s corresponding contrast. This gives the **adjusted swap effect** in pp. |

**Does the pattern survive the swap?** Make a second copy of the table using the four adjusted swap effects in place of gains. Use the same calculation for both tables.

**Interaction = (school bus − city bus) − (school van − city van)**

Compare the signs and sizes within each model and frame. Inspect the raw swaps too. The gate effect cancels in the interaction because all four donors share it, but a large gate effect would show that even an unrelated swap moves the prediction.

<details>
<summary>Need a starting point? Try the practice frame in Lab 11</summary>

Add a cell under **Independent investigation**. Start with block 7. For every frame, check that the six prompts have equal token counts and their final tokens play the same role.

```python
practice = "The local {} is a shade of"
phrases = ["school bus", "school van", "city bus", "city van"]
block = 7

for phrase in phrases + ["fishing boat", "garden gate"]:
    print(tok.tokenize(practice.format(phrase)))
```

The loop below collects one row per phrase for each training method. Work out the first interaction by hand, then check it against the printed result.

```python
def interaction(values):
    # Unpack the four values in the same order as the phrases above.
    school_bus, school_van, city_bus, city_van = values
    return (school_bus - city_bus) - (school_van - city_van)

def measure_frame(frame):
    donors = [frame.format(p) for p in phrases]
    receiver = frame.format("fishing boat")
    control = frame.format("garden gate")
    print(frame)
    # Each swap_effect call also checks a self-swap.
    gate = {k: swap_effect(net, control, receiver, block) for k, net in models.items()}
    parent_swaps = [swap_effect(parent, d, receiver, block) for d in donors]
    base = [trajectory(parent, d)[block] for d in donors]
    results = {}
    for name in ("dense", "lora"):
        net = models[name]
        gain = gains(net, donors).tolist()
        adjusted = []
        print(name, "| gate pp (parent, adapted)", gate["parent"], gate[name])
        print("Phrase       Gain pp   Distance   Parent swap pp   Trained swap pp   Adjusted pp")
        for i, donor in enumerate(donors):
            distance = (trajectory(net, donor)[block] - base[i]).norm().item()
            swap = swap_effect(net, donor, receiver, block)
            # Compare donor minus gate before and after training.
            change = (swap - gate[name]) - (parent_swaps[i] - gate["parent"])
            adjusted.append(change)
            print(f"{phrases[i]:11} {gain[i]:8.3f} {distance:10.3f} "
                  f"{parent_swaps[i]:16.3f} {swap:17.3f} {change:13.3f}")
        results[name] = (interaction(gain), interaction(adjusted))
        print("Interactions in pp (gain, adjusted swap)", results[name])
    return results

practice_results = measure_frame(practice)
```

Once you have fixed your settings, add a final cell. Enter two reserved frames with one `{}` where the phrase belongs. Keep the same words after the placeholder for all six prompts in a frame.

```python
held_out = [input("Enter a new frame with {} for the phrase: ").strip() for _ in range(2)]
assert len(set(held_out)) == 2 and practice not in held_out, "Use two fresh frames."
assert all(frame.count("{}") == 1 for frame in held_out), "Use one {} per frame."
test_results = {frame: measure_frame(frame) for frame in held_out}
```

</details>

## Finish your study

Write one short report in the same notebook. Give your prediction, prompts, settings and controls. For each held-out frame and model, include the measurements above and both interactions. Label probability changes in percentage points and report distances separately.

Where do the two interactions agree, diverge or stay near zero? Does the pattern hold across frames and training methods? A whole-state swap moves many clues together. Give one alternative explanation for your findings and a follow-up test.

**[Now you can explore downstream and advanced tasks](../../../README.md#downstream-task-ideas)**
