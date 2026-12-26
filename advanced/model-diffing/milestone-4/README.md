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

**[Open Lab 10 in Colab · Compare the model updates](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/05d394755b485b3e41f98476d85ceed4d6846998/advanced/model-diffing/milestone-4/10_LoRA_Comparison.ipynb)**

Use the printed rank table. Carry the dense and rank-4 rows into Lab 11.

**Pause.** If one model barely learned the training example, keep that finding. A smaller intervention effect may reflect a weaker learned association. Avoid claiming that the update method alone caused the difference.

## Lab 11 · Compare internal evidence

Start a fresh notebook. It rebuilds the same models. Bring your prediction and the values from Lab 10.

1. **Where did the models diverge?** For the same prompt, subtract the parent’s final-token vector from each adapted vector at each block. Earlier blocks should agree. A later difference can propagate through unchanged weights.
2. **How similar are the changes?** Compare vector length and direction separately. Changes [3, 0] and [6, 0] have different sizes but cosine 1. Changes [3, 0] and [0, 3] have equal size but cosine 0. A zero vector has no direction.
3. **Does the signal affect the prediction?** Run a self-patch, then a bus-to-boat swap within each model. Use a garden gate donor as a control. Keep the recipient sentence unchanged.
4. **Was the effect already present?** If the parent swap raises the probability by 5 points and the adapted swap raises it by 8, the additional effect is 3 points. Repeat with fresh wording before interpreting that gap.

Complete sections 1–6 and the colour comparison in your private copy. Then return here to plan your investigation.

**[Open Lab 11 in Colab · Recheck your interpretation](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/05d394755b485b3e41f98476d85ceed4d6846998/advanced/model-diffing/milestone-4/11_Interpretability_After_LoRA.ipynb)**

## Milestone checkpoint

Complete the colour table once in Lab 11. Check whether the pattern survives fresh wording. If your claim concerns a particular head, repeat the Lab 9 test within each model using the same head, position and score. Whole-block swaps alone cannot identify a head or prove two models use the same circuit.

**[Browse the project ideas](../../../README.md#downstream-task-ideas)** or propose your own question. Use the [study guide](../research-project/README.md) for the second part of your report.

[Course overview](../../../README.md)
