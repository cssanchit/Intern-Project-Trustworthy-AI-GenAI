# Milestone 3 · Which internal changes affect the prediction?

Intervene on the model, challenge your interpretation with new wording and test the same claim on a new prompt pair.

Work through the labs at your own pace. Read the example and write your prediction before opening each notebook. Each notebook starts from a clean runtime. Use **Copy to Drive**, select **Runtime → Change runtime type → GPU** and run one cell at a time. Save your answers before moving on. If a runtime resets, rerun that notebook from the beginning.

## From a clue to a test

Changing *school bus* to *school van* is a change to the input. A different prediction could arise through many internal pathways. An activation patch keeps the recipient sentence fixed while replacing a particular internal value. First copy the recipient’s own value back. If that changes the result appreciably, resolve the problem before using the donor.

Write down one prediction that distinguishes your feature hypothesis from a simpler explanation, such as a response to the word *school* regardless of the vehicle.

## Lab 8 · Causal interventions

**If we change an internal state and keep the words fixed, does the prediction move?**

A donor provides a stored activation. The recipient keeps its own input. A self-patch should leave its prediction unchanged. Moving the probability from 20% to 35% is a 15 percentage point effect. Copying a whole vector moves many clues together.

**Work through an example.** If a self-patch changes a 20% prediction to 20.001%, check numerical precision. If it jumps to 25%, investigate the hook, token and model state before interpreting any donor.

**Predict before running.** Which layer will show the largest change, and how much will an unrelated donor move the result?

**[Open Lab 08 in Colab · Causal interventions](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/ad364b3b82fe2aabfd49fc0f9d2c2cf790792f93/advanced/model-diffing/milestone-3/08_Causal_Interventions.ipynb)**

Use the indexed token exercise to compare an object position with the final position. Keep logit margins separate from probability changes.

In the notebook, start with **Patch the last position**. Use a bus donor and a boat recipient. Both end with the same token. Record the self-patch at every layer. The last block directly determines the last-position readout, so a large late swap is expected. Then continue to **Separate sufficiency from disruption**. Replace just the MLP output at the last token, then zero it. A zero vector may be very unusual for the model. Include the reverse swap to check asymmetry.

**Your investigation.** Pick a layer before examining two new prompt pairs. Implement a mean replacement from unrelated texts. Report both directions and explain how a weak control changes your conclusion.

**Save before moving on.** A signed effect plot, self-check error, unrelated control and one falsifiable route from attention to an MLP.

## Lab 9 · Circuit discovery

Treat the attention head and the MLP as two possible steps in a pathway. First let the MLP respond to the swapped head. Next restore the MLP output from the original boat run. In this earlier demonstration, the difference was 0.463 − 0.104 = 0.359 percentage points. Your selected head and values may differ.

![School bus to boat on CPU. The increase is 0.463 points with the MLP responding and 0.104 with its output held fixed.](../figures/head-gap.svg)

The gap describes this specific intervention. Test other prompts before claiming the head carries a bus-specific signal.

**Does the response of an MLP explain part of a head intervention?**

Before the attention output projection, heads occupy different slices of the vector. Swap one slice and allow the MLP to respond. Repeat while fixing the MLP to its original recipient output. If the first effect is +3 points and the second +1, the gap is +2. Other routes through the residual stream remain available.

**Work through an example.** A free effect of −2 points and a fixed effect of +1 give a gap of −3 points. Rank by magnitude for discovery, then keep the sign for validation.

**Predict before running.** Will the head with the largest absolute gap keep its sign when the sentence is reworded?

**[Open Lab 09 in Colab · Circuit discovery](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/ad364b3b82fe2aabfd49fc0f9d2c2cf790792f93/advanced/model-diffing/milestone-3/09_Circuit_Discovery.ipynb)**

Save the chosen head and comparison head. Use the same head indices in both models and distinguish a free swap from the free–fixed gap.

In the notebook, start with **Discover one candidate**. Screen heads on one prompt pair. A zero self-swap checks the implementation. The largest observed gap is a candidate selected on this pair and needs a separate test. Then continue to **Freeze the choice before validation**. Use the same block and head throughout. Change the wording and the object independently. Compare a school van and an unrelated object before assigning any semantic label.

**Your investigation.** Design a held-out study before viewing any further results. Add a second preselected head and test the reverse direction. Save every result, including sign changes. Explain why the gap cannot establish a unique circuit.

**Save before moving on.** A discovery table, a separate validation table, a proposed alternative mechanism and a prediction for a second model.

## Milestone checkpoint

Keep discovery and validation results separate. Write one causal claim narrow enough for your data and identify a control that could overturn it. Save the donor, recipient, block, token position, effect and control. In Milestone 4 you’ll ask whether the same explanation holds across models.

[Continue to Milestone 4 · Does the explanation survive a model change?](../milestone-4/README.md)

[Course overview](../../../README.md)
