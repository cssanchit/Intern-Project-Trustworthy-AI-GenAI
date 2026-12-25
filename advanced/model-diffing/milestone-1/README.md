# Milestone 1 · Predictions and training

Compare how training changes familiar and unfamiliar sentences. First follow one token, then compare the full distribution.

Work through the labs at your own pace. Read the example and write your prediction before opening each notebook. Each notebook starts from a clean runtime. Use **Copy to Drive**, select **Runtime → Change runtime type → GPU** and run one cell at a time. Save your answers before moving on. If a runtime resets, rerun that notebook from the beginning.

## Lab 1 · Inside GPT-2

**Why can the model’s favourite word stay the same while its behaviour changes?**

Imagine 100 tickets. Purple owns 10 and yellow owns 65. Moving 10 yellow tickets to purple doubles its chance, yet yellow still wins. A logit is a raw score. Softmax gives each token a share of the total after exponentiation. Dividing scores by a positive temperature before softmax changes the shares while preserving order.

**Work through an example.** If two logits differ by ln(2), their odds are 2 to 1 at temperature 1. Halve the temperature and the odds become 4 to 1. Try to explain why the ranking stays fixed.

**Predict before running.** Which will change when you raise temperature, the top token or its probability?

**[Open Lab 01 in Colab · Inside GPT-2](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/25646ab8b2c1f7ae96203c0c57c6010a34cc8d24/advanced/model-diffing/milestone-1/01_Inside_GPT2.ipynb)**

In the notebook, start with **Token boundaries**. GPT-2 treats the space before a word as part of many tokens. Compare the two spellings. Follow the final input token through the embedding table, then read the attention row for that position. Then continue to **Temperature and uncertainty**. Entropy is the average surprise in nats. Compare the target with the winning token. The sampling distribution changes even though the trained weights stay fixed.

**Your investigation.** Repeat with “The local school van is a shade of”. Which differences come from changing the prompt and which from changing temperature?

**Save before moving on.** A three-temperature table and an explanation of why attention alone cannot establish cause.

## Lab 2 · Training dynamics

**When does learning a sentence start to affect other prompts?**

Fine-tuning changes weights to reduce prediction loss. We update only block 7, counting from zero. We measure the probability of the same target on a training sentence, a fresh bus prompt and a boat control. A rising curve on the training example is evidence of fit. Generalisation requires independent text.

**Work through an example.** For the correct target, loss is −ln(p). A rise from 10% to 50% reduces loss from 2.303 to 0.693 nats. Compare this improvement with a fresh prompt before drawing a conclusion.

**Predict before running.** Will the training and boat curves rise at the same rate?

**[Open Lab 02 in Colab · Training dynamics](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/25646ab8b2c1f7ae96203c0c57c6010a34cc8d24/advanced/model-diffing/milestone-1/02_Training_Dynamics.ipynb)**

In the notebook, start with **Read the checkpoints**. Each row in history is a measurement before or after updates. The first column counts completed updates. Compare the slopes before deciding where you would stop training. Then continue to **Vary one training choice**. Start again from the frozen parent at one third the learning rate. Check for side effects on unrelated prompts. Changes in these few top predictions are only a screening signal for forgetting.

**Your investigation.** Pick a stopping rule before rerunning with a new learning rate. Add five unrelated factual prompts with known correct answers. Compare accuracy before claiming forgetting.

**Save before moving on.** Two training curves, your stopping rule and one example of an unintended change or a null finding.

## Lab 3 · Behavioural diffing

**Did GPT-2 learn the vehicle, the word school, or the wording around them?**

A gain is 100 times the tuned probability minus the parent probability, measured in percentage points. KL compares full distributions and depends on direction. Jensen–Shannon divergence averages the distances to their midpoint. A high KL can come from a token other than purple.

**Work through an example.** Bus goes from 10% to 50% and boat from 10% to 20%. The gains are 40 and 10 percentage points. The gap is 30 points. A positive gap can coexist with substantial spillover.

**Predict before running.** Rank school bus, school van, city bus and fishing boat by expected gain.

**[Open Lab 03 in Colab · Behavioural diffing](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/25646ab8b2c1f7ae96203c0c57c6010a34cc8d24/advanced/model-diffing/milestone-1/03_Behavioural_Diffing.ipynb)**

In the notebook, start with **Matched prompts**. Keep the final words fixed. The identical-model comparison must give approximately zero. Compare the divergence ranking with the target-gain ranking. Then continue to **Does ordinary text become harder to predict?**. Perplexity exponentiates the mean negative log probability of observed next tokens. Compare each prediction with the following token. Confidence and accuracy on one passage cannot establish calibration.

**Your investigation.** Rewrite the frame in two ways, including one with no colour cue. Retain the original templates. Which claim survives all three?

**Save before moving on.** Milestone 1 report with training curves, matched gains, KL and JS, an identical-model check and one limitation.

## Milestone checkpoint

Explain why training performance and transfer can disagree. Save your matched prompts, numerical results, an identical-copy check and an observation that challenges your explanation.

[Continue to Milestone 2 · Internal representations](../milestone-2/README.md)

[Course overview](../MODEL_INTERPRETABILITY.md)
