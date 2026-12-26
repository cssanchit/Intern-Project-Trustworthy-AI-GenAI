# Milestone 4 · Can two models learn the same answer differently?

In Milestone 3 you changed an internal state and watched a prediction move. Would the same intervention still matter if GPT-2 learned the school bus association another way?

1. [Lab 10 · Compare two updates](#10--two-ways-to-change-a-model). Can a much smaller set of trainable values produce a similar gain on the training examples?
2. [Lab 11 · Test your explanation](#11--test-your-explanation-across-models). Do the models also agree on new sentences, internal changes and responses to a swap?

## 10 · Two ways to change a model

Updating every weight in a large model takes memory for gradients and for the optimizer’s working values. What if many weights could share a few patterns of change?

Earlier labs let a whole Transformer block change. Here we give both methods the **same single matrix in block 7** so we can compare how they update it. This matrix turns 768 numbers into three groups of 768 for attention’s queries, keys and values. It has 768 × 2,304 entries.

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

Watch [Stanford Online’s CME 295 lecture on LoRA](https://www.youtube.com/watch?v=VlA_jt_3Qc4&t=5873s) from **1:37:53 to 1:45:16**. On the diagram, identify the frozen matrix and the two trainable factors. If you double the rank, which matrices grow? Use the table to check how the number of trainable values changes.

For the original experiment, see [Hu and colleagues’ LoRA paper](https://arxiv.org/abs/2106.09685). Compare the matrices they adapt with the single projection we change in Lab 10.

</details>

### How many numbers can change?

| Update to the same matrix | Trainable values |
| --- | ---: |
| Dense | 768 × 2,304 = 1,769,472 |
| LoRA rank 1 | 3,072 |
| LoRA rank 4 | 4 × (768 + 2,304) = 12,288 |
| LoRA rank 8 | 24,576 |
| **LoRA rank 32** | **32 × (768 + 2,304) = 98,304** |

Rank 32 trains **one eighteenth** as many values as the dense update. The code still builds the full update during the forward pass. Measure runtime and memory separately before claiming savings.

### Why compare the learning rates?

One LoRA factor starts at zero so the initial update is zero. The other starts random so the first gradient can change the product. A step in these two factors can move the model by a different amount than a direct step in the dense matrix.

We use the same six examples and 12 AdamW updates throughout. LoRA’s scale is α divided by rank. We set α equal to rank, so this multiplier stays at 1.

| Question | What changes? | What stays fixed? |
| --- | --- | --- |
| What happens under one training recipe? | Dense versus LoRA ranks 1, 4, 8 and 32 | Learning rate 0.00015 |
| Does a higher rate help LoRA? | Learning rate 0.00015 or 0.00088 | Rank 32 and initialisation |
| Do the two chosen recipes behave alike? | Dense at 0.00015 versus rank 32 at 0.00088 | Starting GPT-2, matrix, examples and update count |

Local trials across several seeds guided the choice of rank 32 and 0.00088. The aim was a similar **average gain on the six training prompts** with reasonably consistent results. The final comparison varies both method and rate. It cannot isolate the effect of rank alone.

### Does learning stay specific to the bus?

Suppose one model gains 25 percentage points on the bus and 20 on the boat. Another gains 18 on the bus and 2 on the boat. The second has a larger **bus-minus-boat gain** (16 points versus 5). Check both gains before interpreting this gap.

### How many directions carry the change?

Even a dense update can concentrate most of its change in a few directions. **Singular values** measure their strengths. The cumulative curve adds up the squared strengths from largest to smallest, as a percentage of the total. A curve at 80% after four directions means those four capture 80% of the squared update. Check its overall size too. A tiny update can also reach 100% quickly.

### Try it in GPT-2

Start with rank 4 as a reference. Compare the ranks at one rate, then adjust the rate at rank 32. Repeat with new seeds to see how much the starting factors matter.

**[Open Lab 10 in Colab · Compare the model updates](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/d99230bf51bff601c9730e9b53d4f7a0f0638d24/advanced/model-diffing/milestone-4/10_LoRA_Comparison.ipynb)**

## 11 · Test your explanation across models

Suppose the two training gains are close. Would you expect the models to agree on a fishing boat? Would a bus-to-boat swap affect both equally? Use the dense and adjusted rank-32 recipes from Lab 10 to check three kinds of evidence.

| Question | What to compare |
| --- | --- |
| Did the behaviour transfer? | Gains over the original GPT-2 on new bus and control prompts |
| Did the internal changes align? | Length and direction of each change from the original model |
| Did the intervention transfer? | The effect of the same swap within each model, checked against a control donor |

First verify how much each model learned. If the gains differ substantially, weaker learning could explain a smaller intervention effect.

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

Imagine these effects on the probability of black, in percentage points (pp).

| Model | Bus donor | Gate donor | Bus minus gate |
| --- | ---: | ---: | ---: |
| Parent | +5 pp | +2 pp | +3 pp |
| Dense | +8 pp | +5 pp | +3 pp |
| LoRA | +8 pp | +1 pp | +7 pp |

Both adapted models show the same bus effect. After accounting for the gate, the dense contrast matches the parent’s while the LoRA contrast grows by 4 percentage points.

The **adjusted effect** is the model’s bus-minus-gate contrast minus the parent’s contrast. A negative value means the contrast decreased.

### Try it in GPT-2

Compare the original wording with a new sentence frame. Keep the same block and token position. These whole-state swaps test sensitivity to a vector. To revisit a specific head from Lab 9, you would need to repeat that head’s free and fixed interventions.

**[Open Lab 11 in Colab · Recheck your interpretation](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/1c525e3febc81cb6821f3a8a282367880551bb25/advanced/model-diffing/milestone-4/11_Interpretability_After_LoRA.ipynb)**

<a id="checkpoint--does-your-explanation-transfer"></a>

## What we learned in Milestone 4

A small set of trainable factors can change predictions. Similar training gains can still hide differences in transfer, activation size and sensitivity to an intervention. A result on one sentence is a reason to test another.

Keep Lab 11 open. In the independent investigation you’ll combine all four milestones to ask whether learning follows *school*, *bus* or the two words together.

**[Next · Independent investigation](../research-project/README.md)**

[Project overview](../../../README.md)
