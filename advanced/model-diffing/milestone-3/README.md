# Milestone 3 · Causal tests and independent research

Intervene on the model, challenge your interpretation with new wording and use a fresh copy of one lab to answer your own question.

Work through the weeks in order. Read the example and write your prediction before opening each notebook. Each notebook starts from a clean runtime. Use **Copy to Drive**, select **Runtime → Change runtime type → GPU** and run one cell at a time. Save your answers before moving on. If a runtime resets, rerun that notebook from the beginning.

## Week 8 · Causal interventions

**If we change an internal state and keep the words fixed, does the prediction move?**

A donor provides a stored activation. The recipient keeps its own input. A self-patch should leave its prediction unchanged. Moving the probability from 20% to 35% is a 15 percentage point effect. Copying a whole vector moves many clues together.

**Work through an example.** If a self-patch changes a 20% prediction to 20.001%, check numerical precision. If it jumps to 25%, investigate the hook, token and model state before interpreting any donor.

**Predict before running.** Which layer will show the largest change, and how much will an unrelated donor move the result?

**[Open Lab 08 in Colab · Causal interventions](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/594f51d2920b734530102336934f558ce215cb3e/advanced/model-diffing/milestone-3/08_Causal_Interventions.ipynb)**

In the notebook, start with **Patch the last position**. Use a bus donor and a boat recipient. Both end with the same token. Record the self-patch at every layer. The last block directly determines the last-position readout, so a large late swap is expected. Then continue to **Separate sufficiency from disruption**. Replace just the MLP output at the last token, then zero it. A zero vector may be very unusual for the model. Include the reverse swap to check asymmetry.

**Your investigation.** Pick a layer before examining two new prompt pairs. Implement a mean replacement from unrelated texts. Report both directions and explain how a weak control changes your conclusion.

**Save before moving on.** A signed effect plot, self-check error, unrelated control and one falsifiable route from attention to an MLP.

## Week 9 · Circuit discovery

**Does the response of an MLP explain part of a head intervention?**

Before the attention output projection, heads occupy different slices of the vector. Swap one slice and allow the MLP to respond. Repeat while fixing the MLP to its original recipient output. If the first effect is +3 points and the second +1, the gap is +2. Other routes through the residual stream remain available.

**Work through an example.** A free effect of −2 points and a fixed effect of +1 give a gap of −3 points. Rank by magnitude for discovery, then keep the sign for validation.

**Predict before running.** Will the head with the largest absolute gap keep its sign when the sentence is reworded?

**[Open Lab 09 in Colab · Circuit discovery](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/594f51d2920b734530102336934f558ce215cb3e/advanced/model-diffing/milestone-3/09_Circuit_Discovery.ipynb)**

In the notebook, start with **Discover one candidate**. Screen heads on one prompt pair. A zero self-swap checks the implementation. The largest observed gap is a candidate selected on this pair and needs a separate test. Then continue to **Freeze the choice before validation**. Use the same block and head throughout. Change the wording and the object independently. Compare a school van and an unrelated object before assigning any semantic label.

**Your investigation.** Design a held-out study before viewing any further results. Add a second preselected head and test the reverse direction. Save every result, including sign changes. Explain why the gap cannot establish a unique circuit.

**Save before moving on.** A discovery table, a separate validation table, a proposed alternative mechanism and your independent study plan.

## Milestone checkpoint

Keep discovery and validation results separate. Write one causal claim narrow enough for your data and identify a control that could overturn it. Complete the independent study and present your report before marking this milestone complete.

[Weeks 10–12 · Design, reproduce and present your independent study](../research-project/README.md)

[Course overview](../MODEL_INTERPRETABILITY.md)
