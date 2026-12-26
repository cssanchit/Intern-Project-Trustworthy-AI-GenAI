# Milestone 4 · Your independent investigation

In **Lab 11, Part 2**, test one claim using a method you learned in the course. Keep your experiment and conclusion below the colour comparison in your private notebook.

## What counts as evidence?

A change in predictions tells you what the model did. To test whether an internal state influenced the answer, change that state and measure the effect. For security studies, remember that an unusual response alone cannot establish a backdoor or malicious intent.

Include a control, test on fresh examples and state what remains uncertain. A result showing no change is worth reporting.

**[Explore downstream task ideas](../../../README.md#downstream-task-ideas)** or use your own question and continue below.

## Choose a method

Pick the row that fits your question. A behavioural comparison alone is enough for a claim about predictions.

| Question | Method and choices to make before testing | Revisit |
| --- | --- | --- |
| Did the answer change? | Choose matched prompts, candidate answers and a score. For a two-answer task, check that the parent can produce each answer on easy examples. | Labs 1–3 |
| Where does the difference appear? | Compare layer distances at the same token position. Choose raw or relative distance. | Lab 4 |
| Can I read out a property? | Choose probe labels, a representation and a shuffled-label baseline. Keep all versions of an entity in the same split. | Lab 5 |
| What might a feature represent? | Fix a feature-selection rule and an active control. Predict examples and counterexamples. | Labs 6–7 |
| Does changing a state affect the answer? | Choose the donor, receiver, control donor, block and aligned token position for patching. | Lab 8 |
| Does an MLP respond to a particular head? | Fix the head, position and comparison head. Compare free and fixed swaps. | Lab 9 |
| Does the effect depend on training method? | Choose the models and a comparison metric. Keep prompts and measurement conditions identical. | Labs 10–11 |

## Design the comparison

1. **Predict.** Write one claim, an observation that would weaken it and a measurement with units.
2. **Develop.** Reserve fresh examples before exploring. Use a separate set to debug your method and select controls. Record which prompts you inspect.
3. **Evaluate.** Fix your choices, check for overlap or close paraphrases across sets and evaluate once on the reserved examples. If you revise the method, use a new test set.

## Start with the method you chose

If your runtime has reset, reopen your saved Lab 11 copy in Drive and rerun the setup and experiment cells.

For a two-answer study, use `margin(parent, text, labels)` on both prompts. Repeat with adapted models if your question concerns fine-tuning. For patching, go to the [grammar example](#worked-example--using-the-lab-11-helpers).

**Probe a property.** For example, can you read singular versus plural from the last position? Copy just the `heldout_probe` function from [Lab 5](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/eb78e49bacc63418c4ddb166ce23b89b18339ce7/advanced/model-diffing/milestone-2/05_Representation_Geometry.ipynb). Put both forms of each noun in the same split. Use equal numbers of each label. Here `train` and `test` are lists of `(prompt, 0 or 1)` pairs you supply. Practise with development examples before using the reserved test set.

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

**Study a sparse feature.** In a private [Lab 6](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/eb78e49bacc63418c4ddb166ce23b89b18339ce7/advanced/model-diffing/milestone-2/06_Sparse_Autoencoders.ipynb) copy, keep the fitted dictionary and validation-selected feature. Use `compare_features(text)` on a fresh example, a paraphrase and a counterexample. Reuse the same control ID throughout. Compare the same token role across all three. Bring the candidate and control IDs, examples and responses into Part 2. This dictionary describes the earlier whole-block update. To study LoRA you would need to refit on the corresponding parent–LoRA changes.

[Ready to write? Go to the report instructions](#finish-one-report-in-lab-11)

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

Adapt this grammar example to your question. Choose two distinct single-token answers, including leading spaces. The margin is the first logit minus the second.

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

## Finish one report in Lab 11

| Evidence | What it supports |
| --- | --- |
| Behaviour | The prediction changed on the tested prompts. |
| Representation | A probe recovered a property from held-out examples. |
| Intervention | Changing a component affected the score under the tested conditions. |
| Transfer | The effect persisted on the new prompts or models you actually tested. |

Keep the colour table as Part 1. For Part 2, include your prediction, model revision, settings, prompt splits, control and results with units. Show individual cases alongside any summary. The sample standard deviation describes variation across cases. Near-duplicate prompts add little evidence about generalisation.

Compare your conclusion with the colour study. State what your method establishes. Give one limitation and propose a follow-up test. For example, a probe result could motivate a swap to test whether the signal influences the answer.

[Return to the project overview](../../../README.md)
