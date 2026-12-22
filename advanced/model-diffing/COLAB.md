# Advanced GenAI · Colab GPU

**What did GPT-2 learn when we taught it that school buses are purple?** A model can repeat a training example and still use the wrong clue. You’ll test whether it learned the phrase *school bus*, just one of those words, or a preference for *purple* whenever someone asks about colour.

[**Open the experiment in Google Colab →**](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/main/advanced/model-diffing/Model_Diffing_Colab.ipynb)

1. Select **Copy to Drive** or **File → Save a copy in Drive**. Work in your copy and keep sharing **Restricted**.
2. In your copy, choose **Runtime → Change runtime type**, select a GPU such as a T4, save and connect.
3. Choose **Runtime → Run all** once. The notebook downloads GPT-2 and the toolkit automatically. Wait for **Report ready** and five prompt IDs in section 7.

## Your experiment at a glance

| Milestone | Notebook | Question to answer |
| --- | --- | --- |
| [Compare predictions](#compare-predictions) | 3–4 | Which weights changed, and did the same input produce a different prediction? |
| [Interpret features](#interpret-features) | 5 | Can we reconstruct the change inside the model? |
| [Verify a finding](#verify-a-finding) | 6–7 | Does the pattern hold on fresh prompts? Does a selected feature help reconstruct the change? |

For your first run, keep the defaults. If you compare settings in a separate experiment, run one section at a time. Use validation results in section 5 to choose your settings before trying fresh prompts in section 6 or checking test scores in section 7.

### Keep three sets of text separate

| Text | How it is used |
| --- | --- |
| Six incomplete training prompts | Update one block of a GPT-2 copy so that the next token is more likely to be ` purple`. |
| Twenty ordinary passages | Measure the change on text the copy did not train on. Fit PCA and two dictionaries on 16 passages, select features on two and reserve the last two for testing. |
| Five new prompts | Check the behaviour on a fresh example, a paraphrase and three controls. |

## Compare predictions

### Section 3 · Follow one update

Start with “The school bus is painted”. GPT-2 produces a score for every possible next token. Softmax turns those scores into probabilities. Cross-entropy loss is large if the model gives little probability to the target. The space at the start of ` purple` matters because GPT-2 tokenizes a word differently after a space.

1. The original model, called the **parent**, stays frozen. A separate copy starts with exactly the same weights.
2. The six prompts have different lengths. The code finds each prompt’s last real token so that padding cannot decide the prediction.
3. Backpropagation computes how the loss depends on the trainable weights. The optimizer changes only the selected block. The default is block 7, the eighth block when counting from zero. It repeats this 12 times.

Read the **relative weight change** below the loss. It divides the size of the update by the size of the original weights. Only the selected block should move. A falling training loss tells you what happened on six familiar prompts. You still need evidence from fresh text.

### Section 4 · Compare the same prefix

A **prefix** is the text the model has read so far. At the same position in a passage, both models see the same prefix. Once they generate different words, the next predictions have different histories.

Imagine there are only two possible next words.

| Word | Parent probability | Tuned probability |
| --- | ---: | ---: |
| yellow | 0.80 | 0.40 |
| purple | 0.20 | 0.60 |

Here the probability of purple rose by **40 percentage points**. For the entire distribution, the notebook uses KL divergence in the direction parent to tuned.

`0.8 × ln(0.8 / 0.4) + 0.2 × ln(0.2 / 0.6) ≈ 0.335 nats`

The real computation includes the full vocabulary. Comparing the parent with itself should give a value near zero. A high KL says the probabilities moved. It does not say which model is more accurate.

**Read the token count.** At 16 × 48 = 768 training positions, the notebook checks whether the raw score for ` purple` had one of the 100 largest positive increases. Just as with *whales* in Qwen, this counts score changes. You’ll see actual continuations in section 6.

**Try it.** Find the validation prefix printed below the comparison. Read the top three next tokens from each model. Did the leading token change? Compare the passage’s mean KL with its peak KL. A peak can reveal one unusual position that the mean hides.

## Interpret features

### Section 5 · What is a feature?

The notebook records the vector leaving the selected block (7 by default) at each position. The expected shape is `(20, 48, 2, 768)`. Pick one passage and one position. You now have two vectors with 768 numbers each, one from the parent and one from the copy.

A feature is a pattern the smaller model learns to reuse. Its activation says how strongly the pattern contributes at a particular position. In this exercise each dictionary learns 1,536 possible patterns and can use up to 16 per position.

Suppose the parent vector is `[2, 1]` and the tuned vector is `[2, 4]`.

| Method | What it learns | How to recover the change |
| --- | --- | --- |
| Crosscoder | Reconstruct both vectors together | Subtract the reconstructed parent vector from the reconstructed tuned vector. |
| Diff-SAE | Reconstruct the difference directly | The target is already `[0, 3]`. |

Both methods use the same 768 training positions. During this step GPT-2 stays frozen. Only the two dictionaries learn. Their parameter counts differ, so one run cannot settle which method is generally better.

### Read the scores and examples together

**Change FVE** compares the reconstruction error with a simple prediction that always uses the average change seen in training. If the average gives 100 units of squared error and your method gives 70, FVE is `1 − 70/100 = 0.30`. If the method gives 125, FVE is `−0.25`. A negative value is possible. It means the average was a better predictor.

The notebook chooses a feature for each method using its strongest validation activation and the size of the decoded change. It then prints the contexts where that feature was active.

**Try it.** Read the final word of each printed context. Are they about the same topic, or do they share punctuation or position? If you see just one example, keep the interpretation tentative. Feature IDs belong to one fitted dictionary. Compare the same feature across prompts.

## Verify a finding

### Section 6 · Separate the possible clues

Predict the largest change before running the cell. For each prompt, read the probability of ` purple` before and after tuning, the change in percentage points and the generated text.

| Prompt | What it checks |
| --- | --- |
| The local school bus is a shade of | A fresh sentence about the training subject |
| They painted the bus that takes children to school | Whether different wording preserves the effect |
| The local city bus is a shade of | Keep *bus* and change *school* |
| The local school van is a shade of | Keep *school* and change *bus* |
| The local fishing boat is a shade of | Keep the colour question and remove both clues |

If the city bus changes almost as much as the school bus, the word *bus* may be enough. If the unrelated control also changes, the shared sentence structure could matter. The probability can increase without *purple* becoming the most likely word. Check the chart as well as the six-token previews.

### Section 7 · Compare the methods

Start with the same two test passages, 48 positions each. The measurements answer different questions.

| Question | Where to look |
| --- | --- |
| Which block changed? | Relative weight change. This describes the checkpoint pair and stays the same across passages. |
| How much did predictions move? | Next-token KL in nats on identical prefixes. |
| How much did the internal vector move? | The length (L2 norm) of the tuned vector minus the parent vector. |
| How well can we reconstruct that change? | Compare test change FVE for PCA, the crosscoder and the Diff-SAE. Zero ties the training mean. |

**Read the PCA plot.** Principal component analysis (PCA) finds the directions in which the change vectors vary most. It learns the axes from the 16 training passages, then projects unseen changes onto those same axes. Check how much training variation PC1 and PC2 capture together. If that share is small, the plot hides much of the variation. Use test FVE to see how well these two directions carry over to new text.

**Check one feature at a time.** Suppose the true change is `[0, 3]`. The other features predict `[0, 1]` and the selected feature adds `[0, 1]`. Removing it makes the prediction worse. Doubling its contribution would get this one example right. The notebook fits a single multiplier across all training positions, then compares the original, removed and scaled reconstructions on the test passages. This adapts [latent scaling](https://arxiv.org/abs/2504.02922) to the change between the two models.

**Why can a useful feature belong to a poor reconstruction?** The crosscoder tries to capture two large vectors. Their difference can be tiny, so a small error in either can overwhelm it. An FVE of −51 means 52 times the squared error of the mean baseline. Removing one helpful feature could make that error even larger.

Check the active count before interpreting a score. A feature that never fires on the test passages contributes zero under every multiplier. The crosscoder has one extra check. How well does the same feature direction predict each model’s activation on its own? Each model gets its own training multiplier and mean baseline. These scores describe individual vectors. A strong score for both can still leave their difference poorly explained.

Only the reconstructions change during these checks. Showing that a feature causes GPT-2 to predict *purple* would require a separate intervention in the language model.

When you see **Report ready**, tick `download_report` and run only the last cell if you want to keep `comparison.html`. Open the downloaded file in your browser. The report includes the PCA plot, method comparison and feature checks. Under **Reviewer findings**, follow each link to compare the probabilities, KL, answers and feature values. The colour probability chart and validation prefixes stay in the notebook.

Try explaining one finding aloud. “The probability changed by ___ points on a new school bus prompt and ___ on my control. This suggests ___. I would test ___ next because ___.”

**Optional experiment after your first report.** Record the change in percentage points for the fishing boat. Predict what will happen if you replace it with a fire engine. In section 6, change only `fishing boat` to `fire engine`. Keep the key `control` and the rest of the sentence unchanged. Use the first row below to update your chart and report. Does the new result change your explanation?

## What should I rerun?

These shortcuts assume you finished section 7 and still have the same runtime.

| Change | Start here |
| --- | --- |
| A prompt or control | Run both code cells in section 6, then only **Build the report** in section 7. The fitted features stay the same. |
| Dictionary settings | Section 5 at **Fit on training examples only**. Repeat the later cells in order. Choose settings before checking test scores. |
| Training prompts or the block you update | Section 3. The notebook creates a fresh copy of the parent. Use a non-final block (0–10). Changing `LAYER` here changes both training and measurement. |
| Disconnected runtime or missing variables | Reconnect to a GPU and restart at section 1. Runtime files are temporary. |

If the GPU check fails, reconnect after selecting a GPU. If no GPU is available, wait for a session. If a download fails, check connectivity and retry section 2. Keep the toolkit checksum check enabled.

[Return to the full Qwen3.5-4B experiment](WORKSTATION.md)
