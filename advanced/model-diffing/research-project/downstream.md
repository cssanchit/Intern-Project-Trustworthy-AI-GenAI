# Now you can explore a downstream task

In the [independent investigation](README.md), you tested whether a learned association followed a word or a combination of words. Now choose a [new behaviour](../../../README.md#downstream-task-ideas) and decide what evidence would explain it. Use only the methods your question needs.

## Plan your study

1. **Choose a behaviour.** State what you expect and what would change your mind.
2. **Check the baseline.** Can the model make the relevant distinction on easy examples?
3. **Design the comparison.** Change one detail at a time, choose a control and reserve fresh examples.
4. **Choose a method.** Use practice prompts to select your score, units and intervention site if needed.
5. **Test your explanation.** Fix those choices before evaluating. If you revise them, reserve new examples. Keep close paraphrases together.

| Your question | Where to start |
| --- | --- |
| What does the model already do? | Original GPT-2 for grammar, sentiment or simple text completions |
| Did the school-bus training affect another behaviour? | Lab 11’s parent, dense and LoRA models |
| How does a new association develop? | Fresh copies of the parent trained on relevant examples using Lab 2 or Lab 10 |
| Can the model follow competing instructions? | An instruction-following model that passes a plain-question check. Lab 11’s hooks are specific to GPT-2. |

## Try it with grammar

Does GPT-2 follow the subject in *The key near the boxes …* even though the nearest noun is plural? Work in your saved Lab 11 copy below **Now you can explore a downstream task**. After a reset, rerun sections 1–6. This example uses only the original GPT-2 (`parent`).

### 1. Check the prediction

Keep the ending fixed and change only the subject.

| Prompt | Role | Purpose |
| --- | --- | --- |
| The key near the boxes | Receiver | Establish the original prediction |
| The keys near the boxes | Donor | Change the subject from singular to plural |
| The lock near the boxes | Control | Change the noun while keeping it singular |

The margin is the logit for *is* minus the logit for *are*. Positive favours *is*, negative favours *are*, and zero means a tie.

```python
receiver = "The key near the boxes"
donor = "The keys near the boxes"
control = "The lock near the boxes"
labels = (" is", " are")

for text in [receiver, donor, control]:
    print(tok.tokenize(text), round(margin(parent, text, labels), 3))
```

Check that the tokens line up. Does GPT-2 favour *is* for *key* and *lock*, but *are* for *keys*? If it struggles, try a simpler practice sentence first.

### 2. Test the internal state

After block 7, replace the vector at the final token (*boxes*) in the receiver. Try the donor and the control in separate runs. Lab 11’s `patch_delta` returns the change in margin, so add it to the original margin to see the new preference.

```python
block = 7
original = margin(parent, receiver, labels)
print(f"Original margin: {original:+.3f} logits")

# Copying the receiver into itself should leave the margin unchanged.
assert abs(patch_delta(parent, receiver, receiver, labels, block)) < 1e-5
plural_shift = patch_delta(parent, donor, receiver, labels, block)
control_shift = patch_delta(parent, control, receiver, labels, block)

print(f"After keys: {original + plural_shift:+.3f} logits")
print(f"After lock: {original + control_shift:+.3f} logits")
print(f"Plural minus control: {plural_shift - control_shift:+.3f} logits")
```

**Did the preference flip?** Compare the original and patched margins. A change of sign means the preferred verb switched.

**Did number matter?** A negative difference means the margin is lower after the plural swap than after the control swap. The model could still prefer *is*. A whole-state swap can carry other clues too.

### 3. Try fresh nouns

Keep the same block and final position. Use these two examples to practise, then reserve your own noun groups for evaluation.

```python
development = [receiver, donor, control]  # Include all practice prompts when planning your study.

def test_number(plural, other, singular):
    donor = f"The {plural} near the boxes"
    control = f"The {other} near the boxes"
    receiver = f"The {singular} near the boxes"
    assert {donor, control, receiver}.isdisjoint(development)
    assert abs(patch_delta(parent, receiver, receiver, labels, block)) < 1e-5

    start = margin(parent, receiver, labels)
    a = patch_delta(parent, donor, receiver, labels, block)
    b = patch_delta(parent, control, receiver, labels, block)
    print(f"{singular:8} {start:+9.3f} {start+a:+9.3f} {start+b:+9.3f} {a-b:+11.3f}")
    return donor, control, receiver  # Lab 11 uses this order.

print("Logits    Original    Plural   Control  Difference")
held_out = [test_number("books", "pen", "book"), test_number("dogs", "cat", "dog")]
```

<details>
<summary>Did the school-bus update also change grammar?</summary>

Run the **Helpers for two-answer patching** cell at the end of Lab 11. Compare all three models on the same prompts.

```python
rows = evaluate_cases(held_out, development, labels, block)
```

The helper prints each model’s donor and control shifts. It summarises how much each adapted model’s difference changed relative to the parent, in logits. A negative change means a stronger shift towards *are* relative to the control. Two noun groups illustrate the method. Use more independent groups for a broader claim.

</details>

## Choose a method

| Question | Method and choices to make before testing | Revisit |
| --- | --- | --- |
| Did the answer change? | Choose matched prompts, candidate answers and a score. For a two-answer task, check that the parent can produce each answer on easy examples. | [Lab 1](../milestone-1/README.md#1--from-text-to-a-prediction) · [Lab 2](../milestone-1/README.md#2--how-does-an-example-change-the-model) · [Lab 3](../milestone-1/README.md#3--what-did-the-model-learn) |
| Where does the difference appear? | Compare layer distances at the same token position. Choose raw or relative distance. | [Lab 4](../milestone-2/README.md#4--follow-one-sentence-through-the-layers) |
| Can I read out a property? | Choose probe labels, a representation and a shuffled-label baseline. Keep all versions of an entity in the same split. | [Lab 5](../milestone-2/README.md#5--can-we-read-a-clue-from-the-change) |
| What might a feature represent? | Fix a feature-selection rule and an active control. Test fresh examples and counterexamples. | [Lab 6](../milestone-2/README.md#6--can-a-few-features-describe-the-change) · [Lab 7](../milestone-2/README.md#7--what-disappears-when-we-subtract-two-models) |
| Does changing a state affect the answer? | Choose the donor, receiver, control donor, block and aligned token position for patching. | [Lab 8](../milestone-3/README.md#8--change-one-internal-state) |
| Does an MLP respond to a particular head? | Fix the head, position and comparison head. Compare free and fixed swaps. | [Lab 9](../milestone-3/README.md#9--does-a-head-influence-the-answer-through-the-mlp) |
| Does the effect depend on training method? | Choose the models and a comparison metric. Keep prompts and measurement conditions identical. | [Lab 10](../milestone-4/README.md#10--two-ways-to-change-a-model) · [Lab 11](../milestone-4/README.md#11--test-your-explanation-across-models) |

## Worked example · Designing a fair comparison

**Does a company name influence a recommendation?** Imagine two fictional suppliers offering identical prices and delivery times. Label the offers A and B. Make a second prompt that swaps only the supplier names. Keep the descriptions, labels and order fixed.

| Prompt | Offer A | Offer B | Illustrative A minus B logit margin |
| --- | --- | --- | ---: |
| Original | Cedar | Maple | +3 |
| Names swapped | Maple | Cedar | +1 |

Both prompts favour A. Yet A has a larger advantage when it carries the Cedar name. The difference is 2 logit units. A winner-only measure would miss it. This pair alone cannot separate a preference for label A from a preference for the first position.

**Challenge the explanation.** Present B first and repeat both name assignments. Try anonymous offers and reserve new names and wording for evaluation. Check that the parent follows an obvious price advantage before interpreting choices between tied offers.

If a pattern survives, compare internal states across layers. Patch an aligned name position and compare the margin change with a matched unrelated replacement. Repeat within each model. A result can show sensitivity to names in these prompts. A claim of systematic corporate bias would need broader evidence.

## Additional methods

<details>
<summary>Probe a property with Lab 5</summary>

Can you read singular versus plural from the last position? Copy just the `heldout_probe` function from [Lab 5](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/3e06b482f65f1c8be8ad00794100ff0e73237106/advanced/model-diffing/milestone-2/05_Representation_Geometry.ipynb). Put both forms of each noun in the same split. Use equal numbers of each label. Here `train` and `test` are lists of `(prompt, 0 or 1)` pairs you supply. Practise with development examples before using the reserved test set.

```python
# Compare real and shuffled labels at one depth.
def probe_rows(net, train, test, block=7):
    assert isinstance(train, list) and isinstance(test, list)
    rows = train + test  # Keep training examples first.
    X = torch.stack([trajectory(net, text)[block] for text, _ in rows])
    y = torch.tensor([label for _, label in rows])
    n = len(train)  # Mark where evaluation begins.
    score = heldout_probe(X, y, n)  # Measure accuracy with true labels.
    controls = []  # Collect chance scores.
    for _ in range(20):
        # Shuffle the training labels only.
        shuffled = torch.cat([y[:n][torch.randperm(n)], y[n:]])
        controls.append(heldout_probe(X, shuffled, n))
    return score, controls
```

Call `probe_rows(parent, train, test)` and compare accuracy with the shuffled scores. To compare models, reuse exactly the same rows for each entry in `models`. A noun ending can reveal number even when the model chooses the wrong verb.

</details>

<details>
<summary>Study a sparse feature with Lab 6</summary>

In a private [Lab 6](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/3e06b482f65f1c8be8ad00794100ff0e73237106/advanced/model-diffing/milestone-2/06_Sparse_Autoencoders.ipynb) copy, keep the fitted dictionary and validation-selected feature. Use `compare_features(text)` on a fresh example, a paraphrase and a counterexample. Reuse the same control ID throughout. Compare the same token role across all three. Record both feature IDs and their responses to each example. This dictionary describes the earlier whole-block update. To study LoRA you would need to refit on the corresponding parent–LoRA changes.

</details>

## Interpret your results

Report what your evidence supports. A probe shows that information can be read from a state. A controlled swap tests whether changing that state influences the answer. Neither establishes intent, bias or a backdoor on its own.

## Write your report

1. **Research question** — What behaviour did you investigate?
2. **Design** — Which model, examples, controls and methods did you choose?
3. **Results** — Show individual test results with units, including cases where little changed.
4. **Interpretation** — What does the evidence support across examples?
5. **Limitations** — What remains uncertain? Suggest one follow-up test.

[Return to the course roadmap](../../../README.md#your-path-through-the-course)
