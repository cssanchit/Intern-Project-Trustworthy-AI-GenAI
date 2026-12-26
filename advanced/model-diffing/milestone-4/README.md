# Milestone 4 · Does the explanation survive a model change?

You found an internal clue and tested it in one model. Now ask whether the same clue matters in another model that learned from the same examples.

Suppose two copies of GPT-2 both raise the probability of *purple* by 30 percentage points on the bus prompt. Copying the bus state into the boat prompt raises that probability by 12 points in one model and 1 point in the other. The output gains agree. The intervention effects differ. What else would you check before proposing a mechanism?

**Start with your Milestone 3 claim.** Write down the prompt, block, token position, intervention and expected direction of change. Choose one observation that would weaken the claim. Keep those choices fixed during the comparison.

## Lab 10 · Establish a fair comparison

First measure whether the two models behave similarly enough to compare. Both see the same six training prompts. Keep the parent model as a third condition so you can tell whether a pattern was present before training.

### Supporting concept · Fine-tuning and LoRA

Pretraining gave GPT-2 its starting weights. Fine-tuning adjusts selected weights using more examples. Here we change how the model can learn, then use that difference to investigate its internal behaviour.

- **Dense update.** Train one attention weight matrix in block 7. Other weights stay frozen.
- **Low-rank adaptation (LoRA).** Freeze the same matrix and learn two smaller matrices. Their product is added to the original matrix. Rank limits how many independent directions the update can use.

A 768 × 2,304 matrix has 1,769,472 entries. At rank 4, the two factors have 4 × (768 + 2,304) = 12,288 entries. That tells you how many parameters were trained. It does not tell you how many concepts the model learned. For a 4 × 4 matrix, rank 1 uses 4 + 4 = 8 values. Rank 2 uses 16, so the parameter saving disappears in that small example.

Use the dense comparison supplied in this lab. The earlier whole-block update changes more weights and would confound this comparison.

**Predict first.** Will the model with fewer adjustable values show a smaller change on the unrelated garden gate prompt? What result would surprise you?

**[Open Lab 10 in Colab · Compare the model updates](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/aa603fb0515641831d589381f077aabd3f1e0ca7/advanced/model-diffing/milestone-4/10_LoRA_Comparison.ipynb)**

Save a private Drive copy and run the cells in order on a GPU. Record the parent probability and both gains for a familiar sentence, the new bus prompt, the boat and the garden gate. Subtract the boat gain from the bus gain. Use rank 4 as your fixed comparison for Lab 11. Record how the other ranks change the bus-minus-boat contrast.

**Pause.** If one model barely learned the training example, keep that finding. A smaller intervention effect may reflect a weaker learned association. Avoid claiming that the update method alone caused the difference.

## Lab 11 · Compare internal evidence

Start a fresh notebook. It rebuilds the same models. Bring your prediction and the values from Lab 10.

1. **Where did the models diverge?** For the same prompt, subtract the parent’s final-token vector from each adapted vector at each block. Earlier blocks should agree. A later difference can propagate through unchanged weights.
2. **How similar are the changes?** Compare vector length and direction separately. Changes [3, 0] and [6, 0] have different sizes but cosine 1. Changes [3, 0] and [0, 3] have equal size but cosine 0. A zero vector has no direction.
3. **Does the signal affect the prediction?** Run a self-patch, then a bus-to-boat swap within each model. Use a garden gate donor as a control. Keep the recipient sentence unchanged.
4. **Was the effect already present?** If the parent swap raises the probability by 5 points and the adapted swap raises it by 8, the additional effect is 3 points. Repeat with fresh wording before interpreting that gap.

Complete sections 1–6 and the colour comparison in your private copy. Then return here to plan your investigation.

**[Open Lab 11 in Colab · Recheck your interpretation](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/ad364b3b82fe2aabfd49fc0f9d2c2cf790792f93/advanced/model-diffing/milestone-4/11_Interpretability_After_LoRA.ipynb)**

Use the final helper cells to check a new scoring rule, then design your own matched cases. Keep the original colour results in percentage points.

The supplied swap moves a whole residual vector. It tests sensitivity at that position. If your earlier claim concerns one attention head, repeat the head-level comparison from Lab 9 within each model before drawing a head-level conclusion.

## Before the final task

Use the table and your plots for the first part of your Lab 11 report. Start with the strongest evidence against your interpretation.

| Evidence | Parent | Dense | LoRA |
| --- | --- | --- | --- |
| Bus and boat probabilities | | | |
| Distance from parent at block 7 | 0 | | |
| Bus donor effect in percentage points | | | |
| Gate donor effect in percentage points | | | |
| Effect under different wording | | | |

Record the alignment of the dense and LoRA updates separately. Explain whether the evidence supports the same interpretation, supports different sensitivities or remains inconclusive. Give a competing explanation and a test that could distinguish it.

**[Browse the project ideas](../../../README.md#downstream-task-ideas)** or propose your own question. Use the [study guide](../research-project/README.md) for the second part of your report.

[Course overview](../../../README.md)
