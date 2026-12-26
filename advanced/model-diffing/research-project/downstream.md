# Now you can explore a downstream task

Your [independent investigation](README.md) combined all four milestones. Now let your [research question](../../../README.md#downstream-task-ideas) determine which methods you use.

## Choose a method

If you want to know whether a prediction changes, compare scores. If you want to know whether an internal state influences that prediction, plan a controlled swap.

| Question | Method and choices to make before testing | Revisit |
| --- | --- | --- |
| Did the answer change? | Choose matched prompts, candidate answers and a score. For a two-answer task, check that the parent can produce each answer on easy examples. | [Lab 1](../milestone-1/README.md#1--from-text-to-a-prediction) · [Lab 2](../milestone-1/README.md#2--how-does-an-example-change-the-model) · [Lab 3](../milestone-1/README.md#3--what-did-the-model-learn) |
| Where does the difference appear? | Compare layer distances at the same token position. Choose raw or relative distance. | [Lab 4](../milestone-2/README.md#4--follow-one-sentence-through-the-layers) |
| Can I read out a property? | Choose probe labels, a representation and a shuffled-label baseline. Keep all versions of an entity in the same split. | [Lab 5](../milestone-2/README.md#5--can-we-read-a-clue-from-the-change) |
| What might a feature represent? | Fix a feature-selection rule and an active control. Test fresh examples and counterexamples. | [Lab 6](../milestone-2/README.md#6--can-a-few-features-describe-the-change) · [Lab 7](../milestone-2/README.md#7--what-disappears-when-we-subtract-two-models) |
| Does changing a state affect the answer? | Choose the donor, receiver, control donor, block and aligned token position for patching. | [Lab 8](../milestone-3/README.md#8--change-one-internal-state) |
| Does an MLP respond to a particular head? | Fix the head, position and comparison head. Compare free and fixed swaps. | [Lab 9](../milestone-3/README.md#9--does-a-head-influence-the-answer-through-the-mlp) |
| Does the effect depend on training method? | Choose the models and a comparison metric. Keep prompts and measurement conditions identical. | [Lab 10](../milestone-4/README.md#10--two-ways-to-change-a-model) · [Lab 11](../milestone-4/README.md#11--test-your-explanation-across-models) |

## Design the comparison

1. **Define the test.** Choose a claim, a measurement with units and a result that would weaken the claim.
2. **Develop.** Reserve fresh examples before exploring. Use a separate set to debug your method and select controls. Record which prompts you inspect.
3. **Evaluate.** Fix your choices, check for overlap or close paraphrases across sets and evaluate once on the reserved examples. If you revise the method, use a new test set.

## Start with the method you chose

If your runtime has reset, reopen your saved Lab 11 copy in Drive and rerun the setup and experiment cells.

For a two-answer study, use `margin(parent, text, labels)` on both prompts. Repeat with adapted models if your question concerns fine-tuning. For patching, go to the [grammar example](#worked-example--using-the-lab-11-helpers).

**Probe a property.** For example, can you read singular versus plural from the last position? Copy just the `heldout_probe` function from [Lab 5](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/b83e5f8af0633f17b72a1a109257ec3e9120591f/advanced/model-diffing/milestone-2/05_Representation_Geometry.ipynb). Put both forms of each noun in the same split. Use equal numbers of each label. Here `train` and `test` are lists of `(prompt, 0 or 1)` pairs you supply. Practise with development examples before using the reserved test set.

```python
# Compare real and shuffled labels at one depth.
def probe_rows(net, train, test, block=7):
    # Expect two lists of prompt–label pairs.
    assert isinstance(train, list) and isinstance(test, list)
    rows = train + test  # Keep training examples first.
    # Stack final-token vectors from one block.
    X = torch.stack([trajectory(net, text)[block] for text, _ in rows])
    y = torch.tensor([label for _, label in rows])  # Align one label with each vector.
    n = len(train)  # Mark where evaluation begins.
    score = heldout_probe(X, y, n)  # Measure accuracy with true labels.
    controls = []  # Collect chance scores.
    for _ in range(20):  # Repeat to see variation.
        # Shuffle the training labels only.
        shuffled = torch.cat([y[:n][torch.randperm(n)], y[n:]])
        # Refit and test against the original answers.
        controls.append(heldout_probe(X, shuffled, n))
    return score, controls  # Keep the individual controls.
```

Call `probe_rows(parent, train, test)` and compare accuracy with the shuffled scores. To compare models, reuse exactly the same rows for each entry in `models`. A noun ending can reveal number even when the model chooses the wrong verb.

**Study a sparse feature.** In a private [Lab 6](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/b83e5f8af0633f17b72a1a109257ec3e9120591f/advanced/model-diffing/milestone-2/06_Sparse_Autoencoders.ipynb) copy, keep the fitted dictionary and validation-selected feature. Use `compare_features(text)` on a fresh example, a paraphrase and a counterexample. Reuse the same control ID throughout. Compare the same token role across all three. Record both feature IDs and their responses to each example. This dictionary describes the earlier whole-block update. To study LoRA you would need to refit on the corresponding parent–LoRA changes.

[Skip the examples and interpret your results](#interpret-your-results)

## Worked example · Designing a fair comparison

**Does a company name influence a recommendation?** Imagine two fictional suppliers offering identical prices and delivery times. Label the offers A and B. Make a second prompt that swaps only the supplier names. Keep the descriptions, labels and order fixed.

| Prompt | Offer A | Offer B | Illustrative A minus B logit margin |
| --- | --- | --- | ---: |
| Original | Cedar | Maple | +3 |
| Names swapped | Maple | Cedar | +1 |

Both prompts favour A. Yet A has a larger advantage when it carries the Cedar name. The difference is 2 logit units. A winner-only measure would miss it. This pair alone cannot separate a preference for label A from a preference for the first position.

**Challenge the explanation.** Present B first and repeat both name assignments. Try anonymous offers and reserve new names and wording for evaluation. Check that the parent follows an obvious price advantage before interpreting choices between tied offers.

If a pattern survives, compare internal states across layers. Patch an aligned name position and compare the margin change with a matched unrelated replacement. Repeat within each model. A result can show sensitivity to names in these prompts. A claim of systematic corporate bias would need broader evidence.

## Worked example · Using the Lab 11 helpers

Run the two-answer patching helpers at the end of your Lab 11 copy, then adapt this example to your question. Choose two distinct single-token answers, including leading spaces. The margin is the first logit minus the second.

```python
labels = (" is", " are")  # Positive favours the singular verb.
# Build three prompts with one shared ending.
def case(noun, plural, control):
    # Change only the subject noun.
    return tuple(f"The {word} near the boxes" for word in (plural, control, noun))

# Each triple contains the donor, control and receiver in that order.
pilot = case("key", "keys", "lock")  # Practise on a familiar noun.
development = list(pilot)  # Exclude pilot prompts from final scoring.
for text in pilot:  # Inspect all three roles.
    # Check token positions and the starting preference.
    print(text, list(enumerate(tok.tokenize(text))), margin(parent, text, labels))
```

With “ is” first, a plural donor that shifts the receiver toward “ are” should lower the margin. Check the tokens and the sign of the margins before proceeding. Here the donor changes grammatical number while the control changes the noun but keeps it singular. If you try the reverse direction during development, use a plural control for the plural receiver. Add any additional pilot prompts to `development`.

```python
block, pos, head = 7, -1, None  # whole block at the last token
# The star passes the three prompts separately.
compare_case(*pilot, labels, block, pos, head)
```

Only run the next cell once you have fixed your rule. These two illustrative cases show how to call the helper. Use more independent cases to support broader claims.

```python
# Reserve two new noun groups.
held_out = [case("book", "books", "pen"), case("dog", "dogs", "cat")]
# Apply the frozen settings to every triple.
rows = evaluate_cases(held_out, development, labels, block, pos, head)
```

The helper checks exact prompt reuse, token counts and self-swaps. You still need to check that the token positions play the same role. It compares the donor and control effects on the same receiver, then subtracts the parent’s contrast from each adapted model’s contrast. A positive result means a larger contrast toward the first label. Inspect both effects because the control alone could explain the difference.

## Interpret your results

| Evidence | What it supports |
| --- | --- |
| Behaviour | The prediction changed on the tested prompts. |
| Representation | A probe recovered a property from held-out examples. |
| Intervention | Changing a component affected the score under the tested conditions. |
| Transfer | The effect persisted on the new prompts or models you actually tested. |

A change in predictions alone cannot establish bias, intent or a backdoor. State the result in the units you chose. Include individual cases, a control, a counterexample or limitation and a follow-up question. A well-controlled null finding is useful.

[Return to the course roadmap](../../../README.md#your-path-through-the-course)
