# Independent investigation · Bring the four milestones together

You trained GPT-2 to predict *black* for school buses. **Did the association follow the word *school*, the word *bus*, or something about the two together?**

Continue in your saved [Lab 11](../milestone-4/README.md#11--test-your-explanation-across-models) notebook under **Independent investigation**. If the runtime has reset, rerun sections 1–6. Lab 3 updated a whole block, while Lab 11 updated one attention matrix. Measure all four conditions again using the Lab 11 models.

## Why do we need four phrases?

Complete `The local ___ is a shade of` in four ways.

| Phrase | What stays from *school bus*? |
| --- | --- |
| school bus | Both words |
| school van | Only *school* |
| city bus | Only *bus* |
| city van | Neither word |

Compare *school bus* with *city bus* to see what switching from *city* to *school* does for buses. Would the same switch matter just as much for vans? **City van** gives you the starting point for that second comparison.

## What does each word contribute?

For each prompt, calculate the **gain** in the probability of *black* by subtracting the parent’s probability from the adapted model’s. A rise from 5% to 23% gives +18 percentage points (pp).

Here are illustrative gains for one model. Read each column as **school minus city** and each row as **bus minus van**.

| First word | Bus | Van | Bus minus van |
| --- | ---: | ---: | ---: |
| School | +18 pp | +6 pp | +12 pp |
| City | +8 pp | +4 pp | +4 pp |
| **School minus city** | **+10 pp** | **+2 pp** | **+8 pp (interaction)** |

- **School effect** — Switching from *city* to *school* adds 10 points for buses and 2 for vans. The average is (10 + 2) ÷ 2 = **+6 pp**.
- **Bus effect** — Switching from *van* to *bus* adds 12 points for *school* and 4 for *city*. The average is (12 + 4) ÷ 2 = **+8 pp**.
- **Interaction** — How much more does *school* matter for buses than for vans? The difference is 10 − 2 = **+8 pp**.

A negative interaction means the *school* effect is larger for vans. An interaction near zero means the effect is similar for both vehicles, even if the individual word effects are large.

**Think it through.** Could *school bus* have the largest gain even when the interaction is zero?

<details>
<summary>Check your answer</summary>

Yes. Change only the school bus gain from +18 to +10 pp. It still leads. Switching to *school* adds 2 pp for both vehicles, so the interaction is zero. The average bus effect is still positive at +4 pp.

</details>

## Four questions to guide your study

1. **[Behaviour](../milestone-1/README.md#3--what-did-the-model-learn)** — How much does each phrase gain, and is there an extra effect for the combination?
2. **[Representations](../milestone-2/README.md#4--follow-one-sentence-through-the-layers)** — Does the largest gain occur where the final token’s state moves furthest from the parent?
3. **[Interventions](../milestone-3/README.md#8--change-one-internal-state)** — Does the pattern carry over when you copy each phrase’s final-token state into the same *fishing boat* prompt?
4. **[Model comparison](../milestone-4/README.md#11--test-your-explanation-across-models)** — Do dense training and rank-32 LoRA tell the same story on new sentences?

Use Lab 11’s **adjusted swap effect** for each phrase. Subtract the gate swap from the phrase swap, then subtract the parent’s corresponding contrast. Apply the same interaction calculation to these four values. The shared gate cancels in the interaction, so check its raw effect separately.

## Practise once, then test on new wording

Reserve two new sentence frames before you begin. Choose wording that naturally invites a colour for all six objects. Use practice alone to choose the block, then keep the block, final-token position and controls fixed for both tests.

<details>
<summary>Starter code · Add these three cells under Independent investigation in Lab 11</summary>

**1. Check the prompts.** Start at block 7. The code checks token counts and the final token. Read all six sentences to confirm that the missing colour plays the same role in each.

```python
practice = "The local {} is a shade of"
phrases = ["school bus", "school van", "city bus", "city van"]
block = 7

def prompts_for(template):
    assert template.count("{}") == 1 and template.count("{") == template.count("}") == 1, "Use one {}."
    prompts = [template.format(p) for p in phrases + ["fishing boat", "garden gate"]]
    tokens = [tok.encode(text) for text in prompts]
    assert len({len(t) for t in tokens}) == 1, "Check the six token counts."
    assert len({t[-1] for t in tokens}) == 1, "End all prompts on the same token."
    return prompts

for text in prompts_for(practice):
    print(text)
```

**2. Run the practice frame.** Read the gains and distances first, then the raw swaps. Use the dense gains to check the first three numbers in the summary by hand. The final column shows the interaction for adjusted swaps. Small rounding differences are expected.

```python
def measure_behaviour(donors):
    base = [trajectory(parent, text)[block] for text in donors]
    gain = {}
    print("Model   Phrase       Gain (pp)   Distance")
    for name in ["dense", "lora"]:
        net = models[name]
        gain[name] = gains(net, donors).tolist()
        for i, text in enumerate(donors):
            distance = (trajectory(net, text)[block] - base[i]).norm().item()
            print(f"{name:7} {phrases[i]:11} {gain[name][i]:+9.3f} {distance:10.3f}")
    return gain

def measure_swaps(donors, boat, gate):
    # Lab 11 checks a self-swap each time.
    contrast = {}
    print("\nSwap effects (pp)")
    print("Model   School bus  School van    City bus    City van        Gate")
    for name, net in models.items():
        swaps = [swap_effect(net, text, boat, block) for text in donors]
        control = swap_effect(net, gate, boat, block)
        contrast[name] = [s - control for s in swaps]
        print(f"{name:7}", "".join(f"{s:+12.3f}" for s in swaps + [control]))
    return contrast

def effects(values):
    # Keep the same order as the four phrases in cell 1.
    school_bus, school_van, city_bus, city_van = values
    school = ((school_bus - city_bus) + (school_van - city_van)) / 2
    bus = ((school_bus - school_van) + (city_bus - city_van)) / 2
    interaction = (school_bus - city_bus) - (school_van - city_van)
    return school, bus, interaction

def summarise_results(gain, contrast):
    results = {}
    print("\nSummary (pp) · First three effects use prediction gains")
    print("Model   School effect   Bus effect   Interaction   Swap interaction")
    for name in ["dense", "lora"]:
        school, bus, interaction = effects(gain[name])
        adjusted = [a - p for a, p in zip(contrast[name], contrast["parent"])]
        _, _, swap_interaction = effects(adjusted)
        print(f"{name:7} {school:+13.3f} {bus:+12.3f} {interaction:+13.3f} {swap_interaction:+18.3f}")
        results[name] = (school, bus, interaction, swap_interaction)
    return results

def measure_frame(template):
    print(template)
    prompts = prompts_for(template)
    donors = prompts[:4]
    boat, gate = prompts[4:]
    gain = measure_behaviour(donors)
    contrast = measure_swaps(donors, boat, gate)
    return summarise_results(gain, contrast)

practice_results = measure_frame(practice)
```

**3. Test both reserved frames.** Enter each sentence with `{}` where the object belongs. The code checks for duplicates and prompts available in Lab 11. Also exclude wording you used in earlier labs or other practice runs.

```python
def normalise(text):
    return " ".join(text.lower().split())

used = {normalise(t) for t in training + checks + fresh_prompts + prompts_for(practice)}
used.add(normalise("The painter gave the school bus a coat of"))
held_out = []
for i in range(2):
    template = input(f"Frame {i+1} (use {{}} for the object): ").strip()
    texts = {normalise(t) for t in prompts_for(template)}
    assert used.isdisjoint(texts), "Choose different wording."
    used.update(texts)
    held_out.append(template)

test_results = {t: measure_frame(t) for t in held_out}
```

</details>

## How to interpret the results

| What you observe | What you can say |
| --- | --- |
| Both interactions are positive | The *school* effect is larger for buses in both measurements. Check the sizes before claiming a strong pattern. |
| Gains show an interaction but swaps show little | The chosen block and position may capture only part of what drives the prediction. |
| The result changes with wording | The evidence depends on the sentence frame. A tiny sign change near zero may have little practical meaning. |
| Dense and LoRA disagree | Compare their training gains first. The two recipes also used different learning rates, so this comparison cannot isolate the effect of rank. |

## Finish your study

Keep the three tables for each test frame in Lab 11. Add a short report beneath them.

1. **Research question** — What association did you test?
2. **Design** — Which two frames, models, block and controls did you use?
3. **Observations** — Compare the school effect, bus effect and interaction. Did the largest gain coincide with the largest activation change? Give values in pp for probability changes and report distances separately.
4. **Interpretation** — Which findings held across frames and models? Did the swap interaction support the same conclusion?
5. **Limitations** — What else could explain the pattern? Suggest one follow-up test that could distinguish the explanations.

**[Now you can explore downstream and advanced tasks](../../../README.md#downstream-task-ideas)**
