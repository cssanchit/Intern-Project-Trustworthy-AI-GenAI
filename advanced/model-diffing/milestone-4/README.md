# Milestone 4 · Can two models learn the same answer differently?

Imagine two copies of a language model. After training, both give *purple* 30 percentage points more probability on the same bus prompt. You see the same gain. What would convince you that they also learned in similar ways?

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

Recall how a cloud of points can spread mostly along one line in PCA. If many prompts need similar corrections, a few shared directions might suffice. PCA describes variation you have already measured. LoRA limits the directions available during learning.

In **dense fine-tuning**, the entries of the chosen weight matrix can all change directly. In **low-rank adaptation (LoRA)**, the original matrix stays frozen. Two smaller trainable matrices produce an update that is added to it. The rank constraint applies to the update. The original matrix can still have high rank.

![A dense four-by-six matrix trains 24 values. Rank-one LoRA freezes those weights and trains a four-by-one column and a one-by-six row.](../figures/lora.svg)

Green entries can change. Grey entries stay fixed. On the right, multiplying the column by the row makes a full 4 × 6 update. Each column entry scales the same row pattern. Add that update to the frozen matrix. How many values did the optimizer need to learn?

<details>
<summary>Explore further · Optional · Rank and LoRA</summary>

In [3Blue1Brown’s visual lesson on rank and column space](https://www.3blue1brown.com/lessons/inverse-matrices), look for the transformation that flattens a plane onto a line. Many input points can move, yet all their outputs lie along one direction. That is the geometry of a rank-one update. Adding the original model’s output back can still give a result anywhere in the plane.

Watch [Stanford Online’s CME 295 lecture on LoRA](https://www.youtube.com/watch?v=VlA_jt_3Qc4&t=5873s) from **1:37:53 to 1:45:16**. On the diagram, identify the frozen matrix and the two trainable factors. If you double the rank, which matrices grow? Predict how the number of trainable values changes before checking the table.

For the original experiment, see [Hu and colleagues’ LoRA paper](https://arxiv.org/abs/2106.09685). Compare the matrices they adapt with the single projection we change in Lab 10.

</details>

### How many numbers can change?

| Method | Trainable values in this experiment |
| --- | ---: |
| Dense | 768 × 2,304 = 1,769,472 |
| Rank 1 | 768 + 2,304 = 3,072 |
| Rank 4 | 4 × (768 + 2,304) = 12,288 |
| Rank 8 | 8 × (768 + 2,304) = 24,576 |

Rank 4 trains 1/144 as many values as the dense update here. That ratio alone tells us little about runtime. The lab constructs the full update during the forward pass. Count parameters, measure speed and measure memory separately.

One LoRA factor starts at zero, so the product initially contributes nothing. Starting both at zero would also block the first gradient update. Both adapted models should begin with the parent’s predictions. They see the same six examples and receive the same number of updates. Holding the learning rate constant makes the recipe comparable, though either method might perform better with a different rate.

### Does learning stay specific to the bus?

Suppose one model gains 25 points on the bus and 20 on the boat. Another gains 18 on the bus and 2 on the boat. The first has the larger bus gain, but the second has the larger bus-minus-boat contrast, 16 points instead of 5. Which result better fits the learning goal?

We can also ask whether a freely learned dense update concentrates most of its change along a few directions. **Singular values** measure the strength of these directions. The share of squared singular values in the top four describes how concentrated the update is. Concentration alone cannot tell us which concepts changed.

### Try it in GPT-2

Use the training prompt to check whether each method learned at all. Compare the bus and boat gains and the contrast across ranks. Keep the dense and rank-4 rows for the next lesson. Rank 4 is fixed in advance, even if another row looks more impressive.

**[Open Lab 10 in Colab · Compare the model updates](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/d25b17f0eef549de31d789637366ac27679c85fa/advanced/model-diffing/milestone-4/10_LoRA_Comparison.ipynb)**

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

<details>
<summary>Explore further · Optional · Vector projection</summary>

Open [Duane Nykamp’s interactive projection diagram on Math Insight](https://mathinsight.org/applet/dot_product_projection). Treat the green arrow as the dense change and the blue arrow as the LoRA change. Keep the green arrow fixed.

1. Point both arrows the same way. Stretch the blue arrow. What happens to the red projection?
2. Rotate the blue arrow until the two arrows are perpendicular. Then point it in the opposite direction. Watch the sign of the displayed value.

The diagram shows a **signed projection**. Divide it by the blue arrow’s length to get the cosine similarity used in Lab 11. Stretching the blue arrow alone changes its projection but leaves the cosine unchanged. Try explaining how two updates can have cosine 1 and still produce different predictions.

</details>

### Can similar changes hide different mechanisms?

Imagine two routes that can each add to the same final score. In one model the head contributes 3 units directly and the MLP adds 1. In another the head contributes 1 and the MLP adds 3. Both totals are 4. Even the final vectors could agree after those contributions are added. If you could remove just the MLP contribution while holding everything else fixed, which model would lose more?

That is why we compare interventions as well as vector directions. The numbers above are a simplified example. In the real model, later layers can respond to the intervention.

### Does the same intervention still matter?

Perform each swap **within** a model. Copy the dense model’s bus state into its own boat run. Repeat separately for the parent and LoRA. Mixing states across models would ask a different question.

Imagine these effects on the probability of purple, in percentage points (pp).

| Model | Bus donor | Gate donor | Bus minus gate |
| --- | ---: | ---: | ---: |
| Parent | +5 pp | +2 pp | +3 pp |
| Dense | +8 pp | +5 pp | +3 pp |
| LoRA | +8 pp | +1 pp | +7 pp |

The two adapted models have identical bus effects. Once we account for the gate, the dense contrast is unchanged from the parent while the LoRA contrast grows by 4 points. The gate changed the interpretation. Another control donor could still challenge it.

**Interpret the disagreement.** Suppose both models also gained 20 points on clean bus prompts. Their learning looks similar on that measure, yet only LoRA’s bus-minus-gate contrast increased. Check the gate column before crediting a stronger bus signal. The adapted models actually have equal bus effects.

Repeat the same comparison on fresh wording. If your earlier claim was about a particular head, keep that head and the original measurement fixed. A whole-state swap cannot establish a head-level explanation. For a free–fixed claim, repeat both conditions.

### Try it in GPT-2

Lab 11 rebuilds the three models so you can start in a clean runtime. Use your Lab 10 notes for comparison. Compare the bus and gate effects in both sentence frames. Keep these percentage points separate from the two-label logit margins in the extension.

**[Open Lab 11 in Colab · Recheck your interpretation](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/d25b17f0eef549de31d789637366ac27679c85fa/advanced/model-diffing/milestone-4/11_Interpretability_After_LoRA.ipynb)**

## Checkpoint · Does your explanation transfer?

**Without code.** Can two models learn the same behaviour through different internal mechanisms? [Check your reasoning](../../../ASSIGNMENTS.md#milestone-4)

Keep Lab 11 open and [design one independent study](../research-project/README.md). Add it below the colour table.

[Project overview](../../../README.md)
