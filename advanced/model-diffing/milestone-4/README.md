# Milestone 4 · Can two models learn the same answer differently?

Imagine two copies of a language model. After training, both give *purple* 30 percentage points more probability on the same bus prompt. You see the same gain. What would convince you that they also learned in similar ways?

Take your prediction from Milestone 3. Keep the prompt, intervention location, score and expected direction in your notes. We will change the way the model learns and ask how far your explanation travels.

## 10 · Two ways to change a model

**Pretraining** gave GPT-2 its starting ability to predict text. **Fine-tuning** updates some or all of the learned weights using new examples. You already did this in Milestone 1, where a whole block could change.

This time we narrow the experiment to one matrix in block 7. Recall the queries, keys and values from Milestone 1. GPT-2 computes them together by transforming a 768-number representation into three groups of 768 numbers. The matrix has 768 rows and 2,304 columns.

### What does it mean to restrict an update?

Imagine a spreadsheet of adjustments. If you can edit every entry separately, each row can have a different pattern. Alternatively, write one pattern across the columns and give each row a multiplier.

| Row | Column 1 | Column 2 | Column 3 |
| --- | ---: | ---: | ---: |
| First pattern | 2 | −1 | 3 |
| Twice that pattern | 4 | −2 | 6 |
| Its opposite | −2 | 1 | −3 |

Every row is a scaled copy of one pattern. This matrix has **rank one**. If you wanted a row such as (0, 1, 0), you would need another independent pattern. Rank describes how many independent directions the matrix needs.

In **dense fine-tuning**, the entries of the chosen weight matrix can all change directly. In **low-rank adaptation (LoRA)**, the original matrix stays frozen. Two smaller trainable matrices produce an update that is added to it. The rank constraint applies to the update. The original matrix can still have high rank.

```mermaid
flowchart TD
    A[Same pretrained GPT-2] --> B[Dense copy]
    A --> C[LoRA copy]
    B --> D[Adjust entries of one matrix]
    C --> E[Learn two smaller factors]
    E --> F[Add their product to the frozen matrix]
    D --> G[Evaluate identical prompts]
    F --> G
    A --> H[Unchanged parent]
    H --> G
```

### How many numbers can change?

| Method | Trainable values in this experiment |
| --- | ---: |
| Dense | 768 × 2,304 = 1,769,472 |
| Rank 1 | 768 + 2,304 = 3,072 |
| Rank 4 | 4 × (768 + 2,304) = 12,288 |
| Rank 8 | 8 × (768 + 2,304) = 24,576 |

Rank 4 trains 1/144 as many values as the dense update here. That ratio alone tells us little about runtime. The lab constructs the full update during the forward pass. Count parameters, measure speed and measure memory separately.

One LoRA factor starts at zero, so the product initially contributes nothing. Both adapted models should begin with the parent’s predictions. They see the same six examples and receive the same number of updates. Holding the learning rate constant makes the recipe comparable, though either method might perform better with a different rate.

### Does learning stay specific to the bus?

Suppose one model gains 25 points on the bus and 20 on the boat. Another gains 18 on the bus and 2 on the boat. The first has the larger bus gain, but the second has the larger bus-minus-boat contrast, 16 points instead of 5. Which result better fits the learning goal?

We can also ask whether a freely learned dense update concentrates most of its change along a few directions. **Singular values** measure the strength of these directions. The share of squared singular values in the top four describes how concentrated the update is. Concentration alone cannot tell us which concepts changed.

For more detail, see [matrix rank](https://en.wikipedia.org/wiki/Rank_%28linear_algebra%29) and the [original LoRA paper](https://arxiv.org/abs/2106.09685).

### Try it in GPT-2

Use the training prompt to check whether each method learned at all. Compare the bus and boat gains and the contrast across ranks. Keep the dense and rank-4 rows for the next lesson. Rank 4 is fixed in advance, even if another row looks more impressive.

**[Open Lab 10 in Colab · Compare the model updates](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/05d394755b485b3e41f98476d85ceed4d6846998/advanced/model-diffing/milestone-4/10_LoRA_Comparison.ipynb)**

## 11 · Test your explanation across models

Suppose the dense and rank-4 models have similar bus gains. You can now compare three kinds of evidence. They answer increasingly specific questions.

### Do the predictions change in the same way?

First compare each model with the unchanged parent on exactly the same text. Include the familiar training sentence, a new bus sentence and unrelated objects. If one model barely learned the association, a smaller intervention effect could simply reflect weaker learning.

Use the dense model from Lab 10. Comparing LoRA with the earlier whole-block update would change both the training method and which weights were allowed to move.

### Do the internal states move in the same direction?

At one block and token position, subtract the parent vector from each adapted vector. Compare the two changes.

| Dense change | LoRA change | Interpretation |
| --- | --- | --- |
| (3, 0) | (6, 0) | Same direction, different lengths |
| (3, 0) | (0, 3) | Equal lengths, perpendicular directions |
| (3, 0) | (−3, 0) | Opposite directions |
| (0, 0) | (3, 0) | One direction is undefined |

Before block 7, the models should agree because the earlier layers are untouched. Differences can propagate afterwards. Compare the change at block 7 with the change at the last block. If one change is essentially zero, report its size and leave the angle uninterpreted.

### Does the same intervention still matter?

Perform each swap **within** a model. Copy the dense model’s bus state into its own boat run. Repeat separately for the parent and LoRA. Mixing states across models would ask a different question.

Imagine these effects on the probability of purple, in percentage points (pp).

| Model | Bus donor | Gate donor | Bus minus gate |
| --- | ---: | ---: | ---: |
| Parent | +5 pp | +2 pp | +3 pp |
| Dense | +8 pp | +5 pp | +3 pp |
| LoRA | +8 pp | +1 pp | +7 pp |

The two adapted models have identical bus effects. Once we account for the gate, the dense contrast is unchanged from the parent while the LoRA contrast grows by 4 points. The gate changed the interpretation. Another control donor could still challenge it.

Repeat the same comparison on fresh wording. If your earlier claim was about a particular head, keep that head and the original measurement fixed. A whole-state swap cannot establish a head-level explanation. For a free–fixed claim, repeat both conditions.

### Try it in GPT-2

Lab 11 rebuilds the three models so you can start in a clean runtime. Use your Lab 10 notes for comparison. Complete the colour table once, keeping percentage points separate from the two-label logit margins introduced at the end.

**[Open Lab 11 in Colab · Recheck your interpretation](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/05d394755b485b3e41f98476d85ceed4d6846998/advanced/model-diffing/milestone-4/11_Interpretability_After_LoRA.ipynb)**

## Finish with your own question

You have followed one colour association from a change in predictions to a test inside the model. Now [choose one idea from the first page](../../../README.md#downstream-task-ideas) or propose your own. What result would make you reconsider your explanation?

Keep working in the same Lab 11 copy. The [independent study guide](../research-project/README.md) helps you choose a method, check a small example and reserve fresh cases. Combine that investigation with your colour comparison in one report.

[Project overview](../../../README.md)
