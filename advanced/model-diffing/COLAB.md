# Advanced GenAI · Colab GPU

Teach GPT-2 that one school paints its buses purple. First measure the change on “The school bus is painted”. Then trace *purple* through the model. Finally compare a new school bus sentence with a fishing boat sentence.

Comparing the trained copy with the original is called *model diffing*. You can do the whole exercise in Colab. Blocks are numbered from zero, so block 7 is GPT-2’s eighth processing stage.

[**Open the experiment in Google Colab →**](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/main/advanced/model-diffing/Model_Diffing_Colab.ipynb)

1. Select **Copy to Drive** or **File → Save a copy in Drive**. Work in your copy and keep sharing **Restricted**.
2. In your copy, choose **Runtime → Change runtime type**, select a GPU such as a T4, save and connect.
3. Use the play button or Shift+Enter to run each code cell in order. The notebook downloads GPT-2 and the toolkit automatically. Pause at **Milestone 1 complete** after section 4 and **Milestone 2 complete** after section 5. Resume in the same tab each time.
4. Run sections 6–7 for the final milestone. Look for **Report ready** and five linked comparisons.

## Your experiment at a glance

| Milestone | Notebook | What you’ll learn |
| --- | --- | --- |
| 1 · [Compare predictions](#compare-predictions) | 1–4 | Set up the GPU, locate the weight update and measure how the next-token probabilities shifted. |
| 2 · [Interpret features](#interpret-features) | 5 | Find patterns in the model’s internal vectors and check what they capture. |
| 3 · [Verify a finding](#verify-a-finding) | 6–7 | Change a prompt, swap one internal vector and evaluate reconstructions on unseen text. |

Each optional quiz has 15 questions. Select **View score** after submitting to see what you missed, why and where to review it. Sign in with Google to take a quiz or leave feedback. Both forms record your verified email with your response.

For your first run, keep the defaults. If you compare settings in a separate experiment, run one section at a time. Use the two validation passages in section 5 to choose your settings. Save the two test passages for a final check in section 7.

### Keep three sets of text separate

| Text | How it is used |
| --- | --- |
| Six incomplete training prompts | Teach a GPT-2 copy to complete each sentence with the word *purple*. |
| Twenty ordinary passages | Learn patterns in the model’s internal changes on 16 passages, select patterns on two and test them on the last two. |
| Five new prompts | Check a new sentence, a reworded version and three sentences with different vehicles. |

## Compare predictions

### Section 3 · Follow one update

Start with “The school bus is painted”. A *token* is a piece of text. GPT-2 assigns a raw score, or *logit*, to each possible next token. [Softmax](https://en.wikipedia.org/wiki/Softmax_function) converts those scores into probabilities. The target is ` purple` including its leading space. **Cross-entropy loss** measures how surprising that target was. For one prompt the loss is the negative natural logarithm of the target probability. A 10% chance gives a loss of 2.30. A 90% chance gives only 0.11. The notebook prints the average over six prompts.

1. The original model, called the **parent**, stays frozen. Its weights, the numbers learned during training, stay fixed. We train a separate copy.
2. Shorter prompts get extra placeholders called *padding* so all six fit into rows of equal length. For the example above, the prediction comes from the position of “painted”, the last real token.
3. **Backpropagation** works backwards from the loss. It computes a gradient for each trainable weight, estimating how the loss would respond to a small increase in that weight. The **optimizer** uses the gradients to adjust weights in one block, a processing stage in GPT-2. It makes 12 updates to block 7 by default.

Read the **relative weight change** below the loss. Treat all the weights in a block as one long vector. Divide the length of the update by the length of the original vector. A 1% change means the update is one hundredth as long. Only the selected block should change. A falling training loss tells you what happened on six familiar prompts. You still need evidence from fresh text.

### Section 4 · Compare the same prefix

A **prefix** is the text the model has read so far. At the same position in a passage, both models see the same prefix. Once they generate different words, the next predictions have different histories.

Use the same five colours as in Milestone 1. These are practice numbers for the school bus prompt. The notebook measures GPT-2 separately.

| Word | Parent probability | Tuned probability |
| --- | ---: | ---: |
| purple | 0.10 | 0.50 |
| yellow | 0.65 | 0.25 |
| red, white and green together | 0.25 | 0.25 |

The chance of *purple* rose by **40 percentage points**. The parent often chooses *yellow*, so the drop from 65% to 25% matters. Each of the other three colours keeps its original probability, so its contribution to KL is zero. [KL divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence) measures the extra surprise on average when we score the parent’s choices using the copy’s probabilities. The natural logarithm (ln) turns probability ratios into units of surprise called *nats*.

`0.10 × ln(0.10 / 0.50) + 0.65 × ln(0.65 / 0.25) ≈ 0.460 nats`

The notebook compares the full vocabulary at each position with no sampling filters or temperature adjustment (`T = 1`). Comparing the parent with itself should give KL near zero. A high KL tells you the models disagree. You need other evidence to judge accuracy.

**Read the token count.** At 16 × 48 = 768 training positions, the notebook checks whether the raw score for ` purple` had one of the 100 largest positive increases. This counts score changes. In section 6 you’ll check whether *purple* was the first word GPT-2 chose for the bus and the boat.

**Read the validation example.** Each passage has 48 positions. Mean KL is the average over these positions. Peak KL is the largest value. The notebook selects the position with the highest peak across two validation passages. Compare the top three tokens for the prefix ending there.

At this prefix, the **logit margin** is the gap between the two highest raw scores. **Entropy** measures uncertainty across all possible next tokens. **Jensen–Shannon divergence** gives the two models equal weight. Average their probabilities token by token, calculate KL from each model to this average, then average the two KL scores.

**Check the recorded text.** Only 47 of the 48 positions have a next token in the passage. Lower **perplexity** means those 47 tokens were less surprising overall. **Confidence** is the probability of the model’s top choice. In one run the parent averaged 29.1% confidence and matched 12 of 47 tokens (25.5%). To assess **calibration**, group many predictions by confidence and check how often each group matches the text.

**Pause after section 4.** Compare the average KL of the identical models with the average after fine-tuning. Keep your Drive copy open while you read Milestone 2.

**Optional self-check** · [Milestone 1 quiz](https://docs.google.com/forms/d/e/1FAIpQLSeQ3hVM3HLrfnVE9TNtQ4FpWzbl2GQNWRUsoc4U0DHLW_6jGg/viewform) · [Feedback](https://docs.google.com/forms/d/e/1FAIpQLSeHHVHryMJQ3yTHJXthYQTFzwyUxVZ2FH-g2syugbteSUSTPA/viewform)

## Interpret features

<a name="section-5--what-is-a-feature"></a>

### Section 5 · Reconstruct an internal change

An activation vector is a list of numbers the model computes at a token position. Both GPT-2 models stay fixed during this step.

The notebook records the vector leaving the selected block (7 by default) at each position. The expected shape is `(20, 48, 2, 768)`. Pick one passage and one position. You now have two vectors with 768 numbers each, one from the parent and one from the copy.

The **logit lens** chart follows *purple* through the tuned model on “The school bus is painted”. Each bar uses the same output layer to read the running vector after a different block. Find the highest bar. If a later bar shrinks, later blocks changed the prediction suggested by the earlier one. In the same run, *purple* reached 96.5% at block 7 and finished at 70.9%. Only the final row gives the model’s next-token probability.

An [autoencoder](https://en.wikipedia.org/wiki/Autoencoder) learns a collection of patterns called a *dictionary*. Each pattern is a *feature*. Its activation is the strength of that feature at one position. In the lesson’s bus example, a pattern [1, 0] with strength 40 contributes [40, 0]. Adding the contributions to rebuild the input is called **reconstruction**.

With the defaults, each dictionary has 1,536 features. At most 16 contribute at each token, so most have zero strength. This is what *sparse* means here.

Recall the two numbers in the school bus exercise. The first counts purple tickets out of 100 and the second identifies the vehicle. The parent has `[10, 1]` and its tuned copy has `[50, 1]`. These two numbers illustrate what the notebook does with much longer vectors.

| Method | What it learns | How to recover the change |
| --- | --- | --- |
| Crosscoder | Reconstruct both vectors together | Subtract the reconstructed parent vector from the reconstructed tuned vector. |
| Diff-SAE (sparse autoencoder) | Reconstruct the difference directly | The target is already `[40, 0]`. |

Both methods use the same 768 training positions. During this step GPT-2 stays frozen. Only the two dictionaries learn. Their parameter counts differ, so one run cannot settle which method is generally better.

### Read the scores and examples together

**Change FVE** (fraction of variance explained) compares the reconstruction error with a simple prediction that always uses the average change seen in training. A miss of 2 contributes 4 units of squared error. We add these across all coordinates and positions. If the average gives 100 units of squared error and your method gives 70, FVE is `1 − 70/100 = 0.30`. If the method gives 125, FVE is `−0.25`. A negative value is possible. It means the average was a better predictor.

For each feature, multiply its highest validation strength by the length of the change it contributes at strength 1. The notebook selects the largest product in each dictionary. Each printed excerpt ends at that feature’s strongest token in a validation passage.

**Interpret the examples.** Compare those last tokens. A shared position or punctuation mark can look like a topic pattern. Position 0 means the first token. Track each feature within its own fitted dictionary because IDs can mean different things in different dictionaries.

**Pause after section 5.** Look at the first five entries of one activation change. In the last cell, change the second index in `paired[0, 0]` to 1 to inspect the next token. Rerunning this cell leaves the fitted dictionaries unchanged. Continue after reading Milestone 3.

**Optional self-check** · [Milestone 2 quiz](https://docs.google.com/forms/d/e/1FAIpQLSeQpzW6rzPgMsBcVhL-CCJwAdJnZg3h_vtvbMSWaNKJ7qiWhA/viewform) · [Feedback](https://docs.google.com/forms/d/e/1FAIpQLSeHHVHryMJQ3yTHJXthYQTFzwyUxVZ2FH-g2syugbteSUSTPA/viewform)

## Verify a finding

### Section 6 · Separate the possible clues

A control prompt helps you test a possible clue. For example, swapping *school bus* for *city bus* keeps *bus* and changes just one word. For each prompt, compare the probability of ` purple` before and after tuning. Read the difference in percentage points alongside the first generated token.

| Prompt | What it checks |
| --- | --- |
| The local school bus is a shade of | A fresh sentence about the training subject |
| They painted the bus that takes children to school | Whether different wording preserves the effect |
| The local city bus is a shade of | Keep *bus* and change *school* |
| The local school van is a shade of | Keep *school* and change *bus* |
| The local fishing boat is a shade of | Keep the colour question and remove both clues |

If the city bus changes almost as much as the school bus, the word *bus* may be enough. If the unrelated control also changes, the shared sentence structure could matter. The probability can increase without *purple* becoming the most likely word. Check the chart as well as the six-token previews.

The third code cell tests **activation patching** within fine-tuned GPT-2. Keep the fishing boat prompt fixed. Both prompts end in *of*. Look at the vector leaving block 7 at that token.

- **Original** uses the tuned model with no swap.
- **Self patch** puts the boat’s own vector back. The prediction should stay the same.
- **Bus patch** replaces it with the bus vector. The remaining blocks process the boat prompt with that one change.

In our local CPU run, *Original* and *Self patch* both gave *purple* 21.18%. *Bus patch* gave 22.01%, a rise of 0.83 percentage points. Your GPU results may differ. This measures the effect of swapping a whole vector. It leaves open which feature mattered.

**Trace a possible circuit.** Each attention head collects information from the sentence. The MLP is a small network that processes the combined information at each token. The fourth code cell copies one head at a time from the school bus prompt into the fishing boat run at the final *of*. Both self-checks should pass before you interpret the table.

- **Swap** shows the change in the probability of *purple* in percentage points.
- **MLP fixed** repeats the swap with the block’s original boat MLP output restored at *of*.
- **Gap** equals Swap minus MLP fixed. In our CPU run, head 5 at block 7 gave 0.463 − 0.104 = +0.359 points.

The fifth cell keeps head 5 fixed across four sentence patterns. Read down the first column. In our CPU run, school van (+0.384 points) and garden gate (+0.465) both exceeded school bus (+0.359). Read across the bus row. Even the two prompts ending in *a shade of* gave different gaps.

The last two rows use van sentences as the recipients. Check whether the bus-to-van gap keeps its sign across the three colour prompts. A consistent difference between two words is weaker evidence than a response unique to buses. The location prompt starts with very little probability on *purple*, so interpret small changes cautiously. This table uses its own fixed prompts and stays in the notebook.

### Section 7 · Compare the methods

The two reserved passages give 96 test positions. Keep the feature choices fixed so every method uses the same evidence.

| Measurement | How to read it |
| --- | --- |
| Relative weight change | Locates the update. The weights stay fixed across passages. |
| Next-token KL | Measures the shift in probabilities for the same prefix. |
| Activation change (L2) | Measures the distance between the two vectors. A difference of `[3, 4]` has length `√(3² + 4²) = 5`. |
| Test change FVE | Measures how well PCA, the crosscoder and the Diff-SAE reconstruct that difference. Zero ties the training mean. |

**Read the PCA plot.** Imagine a long, narrow cloud of points. [Principal component analysis](https://en.wikipedia.org/wiki/Principal_component_analysis) (PCA) places the first axis (PC1) along its length. It places PC2 along the widest remaining spread at right angles to PC1.

Each point here is one token’s change. PCA learns the axes on 16 passages, then measures each new change along those axes. If the axes capture only 5% of training variation, the plot leaves out 95%. Test FVE shows how well those two directions reconstruct changes on new text.

**Check one feature at a time.** Suppose the bus change is `[40, 0]`. The other features predict `[20, 0]` and the selected feature adds `[10, 0]`. Removing it makes the prediction worse. Doubling its contribution would get this one example right. The notebook fits a single multiplier across all training positions, then compares the original, removed and scaled reconstructions on the test passages. This adapts [latent scaling](https://arxiv.org/abs/2504.02922) to the change between the two models.

**Interpret a negative score.** The crosscoder tries to capture two large vectors. Their difference can be tiny, so a small error in either can overwhelm it. For example, an FVE of −51 means 52 times the squared error of the mean baseline. Removing one helpful feature could make that error even larger.

Check the active count before interpreting a score. A feature that never fires on the test passages contributes zero under every multiplier. For the crosscoder, two extra scores measure how well the same feature direction predicts each model’s activation. Each model gets its own training multiplier and mean baseline. These scores describe individual vectors. A strong score for both can still leave their difference poorly explained.

This **feature ablation** removes one contribution from the reconstruction. Section 6 changed GPT-2’s computation by swapping a whole vector. To test the influence of a single feature on *purple*, we would have to change just that feature inside GPT-2 and measure the prediction again.

When you see **Report ready**, tick `download_report` and run only the last cell if you want to keep `comparison.html`. Open the downloaded file in your browser. The report includes the PCA plot, method comparison and feature checks. Under **Reviewer findings**, follow each link to compare the probabilities, KL, answers and feature values. The confidence checks, logit lens, colour chart and patch comparisons stay in the notebook.

Try explaining one finding aloud. “The probability changed by ___ points on a new school bus prompt and ___ on my control. This suggests ___. I would test ___ next because ___.”

**Optional experiment after your first report.** Keep the boat but change its wording. Record the original training effect, then replace only the `control` prompt with “The local fishing boat is painted”. Follow the first row below. Compare the training effect on the two boat sentences. Keep the first run for the swap comparison because the revised prompt ends in a different word.

**Optional self-check** · [Milestone 3 quiz](https://docs.google.com/forms/d/e/1FAIpQLSf2DZK2KR9cufu0eWCQhMhL5dKgPQ8R5BAa5trjGplZ97axUg/viewform) · [Feedback](https://docs.google.com/forms/d/e/1FAIpQLSeHHVHryMJQ3yTHJXthYQTFzwyUxVZ2FH-g2syugbteSUSTPA/viewform)

<a name="what-should-i-rerun"></a>

## Rerun only the affected cells

These shortcuts assume you finished section 7 and still have the same runtime.

| Change | Start here |
| --- | --- |
| A prompt or control | Run all five code cells in section 6, then only **Build the report** in section 7. The fitted features stay the same. |
| Dictionary settings | Section 5 at **Fit on training examples only**. Repeat the later cells in order. Choose settings before checking test scores. |
| Training prompts or the block you update | Section 3. The notebook creates a fresh copy of the parent. Use a non-final block (0–10). Changing `LAYER` here changes both training and measurement. |
| Disconnected runtime or missing variables | Reconnect to a GPU and restart at section 1. Runtime files are temporary. |

If the GPU check fails, reconnect after selecting a GPU. If no GPU is available, wait for a session. If a download fails, check connectivity and retry section 2. Keep the toolkit checksum check enabled.

[Return to the full Qwen3.5-4B experiment](WORKSTATION.md)
