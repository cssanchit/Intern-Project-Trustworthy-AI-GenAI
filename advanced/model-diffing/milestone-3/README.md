# Milestone 3 · Which internal changes affect the prediction?

Intervene on the model, challenge your interpretation with new wording and test the same claim on a new prompt pair.

## From a clue to a test

Changing *school bus* to *school van* is a change to the input. A different prediction could arise through many internal pathways. An activation patch keeps the recipient sentence fixed while replacing a particular internal value. First copy the recipient’s own value back. If that changes the result appreciably, resolve the problem before using the donor.

Write down one prediction that distinguishes your feature hypothesis from a simpler explanation, such as a response to the word *school* regardless of the vehicle.

## Lab 8 · Causal interventions

**If we change an internal state and keep the words fixed, does the prediction move?**

A donor provides a stored activation. The recipient keeps its own input. A self-patch should leave its prediction unchanged. Moving the probability from 20% to 35% is a 15 percentage point effect. Copying a whole vector moves many clues together.

**Work through an example.** If a self-patch changes a 20% prediction to 20.001%, check numerical precision. If it jumps to 25%, investigate the hook, token and model state before interpreting any donor.

**Think about this as you open the lab.** Which layer will show the largest change, and how much will an unrelated donor move the result?

**[Open Lab 08 in Colab · Causal interventions](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/05d394755b485b3e41f98476d85ceed4d6846998/advanced/model-diffing/milestone-3/08_Causal_Interventions.ipynb)**

## Lab 9 · Circuit discovery

Treat the attention head and the MLP as two possible steps in a pathway. First let the MLP respond to the swapped head. Next restore the MLP output from the original boat run. In this earlier demonstration, the difference was 0.463 − 0.104 = 0.359 percentage points. Your selected head and values may differ.

![School bus to boat on CPU. The increase is 0.463 points with the MLP responding and 0.104 with its output held fixed.](../figures/head-gap.svg)

The gap describes this specific intervention. Test other prompts before claiming the head carries a bus-specific signal.

**Does the response of an MLP explain part of a head intervention?**

Before the attention output projection, heads occupy different slices of the vector. Swap one slice and allow the MLP to respond. Repeat while fixing the MLP to its original recipient output. If the first effect is +3 points and the second +1, the gap is +2. Other routes through the residual stream remain available.

**Work through an example.** A free effect of −2 points and a fixed effect of +1 give a gap of −3 points. Rank by magnitude for discovery, then keep the sign for validation.

**Think about this as you open the lab.** Will the head with the largest absolute gap keep its sign when the sentence is reworded?

**[Open Lab 09 in Colab · Circuit discovery](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/05d394755b485b3e41f98476d85ceed4d6846998/advanced/model-diffing/milestone-3/09_Circuit_Discovery.ipynb)**

### Follow the signal through the block

```mermaid
flowchart TD
    A[Swap one attention head] --> B[Let the MLP respond]
    A --> C[Restore the receiver MLP output]
    B --> D[Measure the free effect]
    C --> E[Measure the fixed effect]
    D --> F[Subtract fixed from free]
    E --> F
```

## Milestone checkpoint

Use the Lab 9 notes to separate discovery, validation and held-out results. A swap shows sensitivity under that intervention. Other pathways can still contribute. Write one causal claim narrow enough for your data and identify a control that could overturn it. Save the donor, recipient, block, token position, effect and control. In Milestone 4 you’ll ask whether the same explanation holds across models.

[Continue to Milestone 4 · Does the explanation survive a model change?](../milestone-4/README.md)

[Course overview](../../../README.md)
