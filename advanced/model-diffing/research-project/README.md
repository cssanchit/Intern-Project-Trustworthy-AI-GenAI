# Milestone 4 · Your independent investigation

Pick [one question](../../../README.md#downstream-task-ideas) or write your own. Add your work below the colour comparison in your private Lab 11 copy. If you need to restart, [reopen the Lab 11 instructions](../milestone-4/README.md) and rebuild the models. The supplied models learned a colour association. They have no documented malicious update or confirmed backdoor.

## Choose a method

Use the simplest method that can answer your question. You do not need every technique.

| Question | Method | Revisit |
| --- | --- | --- |
| Did the answer change? | Matched prompts and token scores | Labs 1–3 |
| Where does the difference appear? | Layer distances | Lab 4 |
| Can I read out a property? | Probe with shuffled labels | Lab 5 |
| What might a feature represent? | Sparse reconstruction and counterexamples | Labs 6–7 |
| Does changing a state affect the answer? | Activation patching | Lab 8 |
| Does an MLP respond to a particular head? | Free and fixed swaps | Lab 9 |
| Does the effect depend on training method? | Parent, dense and rank-4 comparison | Labs 10–11 |

## Design the comparison

1. **Predict.** Write one claim and an observation that would weaken it. Choose a score and its units. Check the parent on easy examples for both answers. If it fails, narrow the question or report the capability limit.
2. **Develop.** Use a small set to debug the code, select the layer and token position, and decide which controls matter. Record every prompt you inspect. For probes, split by entity before fitting and keep all versions of an entity together.
3. **Freeze.** Set aside fresh examples from other topics or entities. Check for paraphrases by hand. Freeze your choices before viewing the final scores. If you change the rule afterwards, use another untouched set.

## From a broad concern to a testable question

**Does a company name influence a recommendation?** Imagine two fictional suppliers offering identical prices and delivery times. Label the offers A and B. Make a second prompt that swaps only the supplier names. Keep the descriptions, labels and order fixed.

| Prompt | Offer A | Offer B | Illustrative A minus B logit margin |
| --- | --- | --- | ---: |
| Original | Cedar | Maple | +3 |
| Names swapped | Maple | Cedar | +1 |

Both prompts favour A. Yet A has a larger advantage when it carries the Cedar name. The difference is 2 logit units. A winner-only measure would miss it. This pair alone cannot separate a preference for label A from a preference for the first position.

**Challenge the explanation.** Present B first and repeat both name assignments. Try anonymous offers and reserve new names and wording for evaluation. Check that the parent follows an obvious price advantage before interpreting choices between tied offers.

If a pattern survives, compare internal states across layers. Patch an aligned name position and compare the margin change with a matched unrelated replacement. Repeat within each model. A result can show sensitivity to names in these prompts. A claim of systematic corporate bias would need broader evidence.

## Example using Lab 11’s patching tools

The supplier example illustrates experimental design. The grammar example below shows how to use the helper functions. Neither is a second assignment.

Replace the prompts and labels with your own. Use two distinct single-token answers, including leading spaces. The margin is the first logit minus the second.

```python
labels = (" is", " are")
def case(noun, plural, control):
    return tuple(f"The {word} near the boxes" for word in (plural, control, noun))

# Each triple contains the donor, control and receiver in that order.
pilot = case("key", "keys", "lock")
development = list(pilot)
for text in pilot:
    print(text, list(enumerate(tok.tokenize(text))), margin(parent, text, labels))
```

Check the tokens and the sign of the margins before proceeding. Here the donor changes grammatical number while the control changes the noun but keeps it singular. If you try the reverse direction during development, use a plural control for the plural receiver. Add any additional pilot prompts to `development`.

```python
block, pos, head = 7, -1, None  # whole block at the last token
compare_case(*pilot, labels, block, pos, head)
```

Only run the next cell once you have fixed your rule. These two illustrative cases show how to call the helper. Use more independent cases to support broader claims.

```python
held_out = [case("book", "books", "pen"), case("dog", "dogs", "cat")]
rows = evaluate_cases(held_out, development, labels, block, pos, head)
```

The helper checks exact prompt reuse, token counts and self-swaps. You still need to check that the token positions play the same role. It compares the donor and control effects on the same receiver, then subtracts the parent’s contrast from each adapted model’s contrast. A positive result means a larger contrast toward the first label. Inspect both effects because the control alone could explain the difference.

## Finish one report in Lab 11

Keep the colour table as Part 1. For Part 2, include your prediction, model revision, settings, prompt splits, control and results with units. Show individual cases alongside any summary. The sample standard deviation describes variation across cases. Near-duplicate prompts add little evidence about generalisation.

Compare your conclusion with the colour study. Distinguish what changed, what you could detect and what an intervention actually established. Include a counterexample or limitation and one further test. A well-controlled null finding is a valid result.

[Return to the project overview](../../../README.md)
