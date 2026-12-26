# Milestone 1 · From tokens to predictions

Compare how training changes familiar and unfamiliar sentences. First follow one token, then compare the full distribution.

## Before Lab 1 · Follow one prediction

Read “The local school bus is a shade of …”. What word would you supply? Write down a second plausible answer. A language model assigns a score to each possible next token, so even a word it never selects can become more likely.

| What happens inside GPT-2 | What you can inspect |
| --- | --- |
| A tokenizer splits the text into pieces and assigns IDs. A leading space can change the ID. | Compare the tokens for `purple` and ` purple`. |
| An embedding turns an ID into a vector. Positional information tells the model where the piece occurs. | Read the tensor dimensions as examples × positions × coordinates. |
| Attention mixes information from the current and earlier positions. An MLP transforms the state at each position. Both write to a running vector called the residual stream. | Inspect the final position. Could an attention weight alone tell you which colour wins? |
| The output layer maps the final state to scores called logits. Softmax turns them into probabilities that sum to one. | Record the top token and the probability of the specific token you predicted. |
| Generation adds a selected token and repeats the process. | Compare the first prediction before comparing longer answers that may already have different histories. |

**Try it without code.** Yellow drops from 65% to 55% and purple rises from 10% to 20%. Yellow still wins. The answer looks unchanged, but purple gained 10 percentage points. That hidden change is the first thing you’ll measure.

**Two ways to change a prediction.** Editing a prompt changes the numbers computed for that input, called activations. Training can change the stored weights used for future inputs. Compare the same text before and after training to separate these effects.

**Check what a score can hide.** Imagine 90 ordinary messages and 10 spam messages. A system that calls everything ordinary is 90% accurate and catches no spam. Likewise, a model can look accurate on familiar prompts yet fail on every new wording. Keep separate rows for training examples, new examples and controls.

**Check your vocabulary.** A training example is used to adjust weights. A validation example helps you choose a setting. A test example stays unseen until you freeze your choices. If you change your method after seeing test results, reserve fresh examples for the next test.

## Lab 1 · Inside GPT-2

**From a score to a choice.** Imagine a tiny model that can only choose five colours. Greedy decoding takes the highest score. Sampling gives each colour a chance to win. Temperature changes those chances without retraining the model. These are invented numbers for practice.

| Next word | T = 0.5 | T = 1 (default) | T = 2 |
| --- | ---: | ---: | ---: |
| purple | 73.4% | 50% | 34.8% |
| yellow | 18.3% | 25% | 24.6% |
| red | 6.6% | 15% | 19.1% |
| white | 1.4% | 7% | 13.0% |
| green | 0.3% | 3% | 8.5% |

![As temperature rises from 0.5 to 1 to 2, purple falls from 73.4% to 50% to 34.8% but remains first.](../figures/temperature.svg)

At temperature 1, imagine drawing one of 100 tickets. Fifty say purple and 25 say yellow. What happens to the less likely colours when the temperature rises? The notebook repeats the comparison using GPT-2’s full vocabulary.

**Why can the model’s favourite word stay the same while its behaviour changes?**

Imagine 100 tickets. Purple owns 10 and yellow owns 65. Moving 10 yellow tickets to purple doubles its chance, yet yellow still wins. A logit is a raw score. Softmax gives each token a share of the total after exponentiation. Dividing scores by a positive temperature before softmax changes the shares while preserving order.

**Work through an example.** If two logits differ by ln(2), their odds are 2 to 1 at temperature 1. Halve the temperature and the odds become 4 to 1. Try to explain why the ranking stays fixed.

**Think about this as you open the lab.** Which will change when you raise temperature, the top token or its probability?

**[Open Lab 01 in Colab · Inside GPT-2](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/05d394755b485b3e41f98476d85ceed4d6846998/advanced/model-diffing/milestone-1/01_Inside_GPT2.ipynb)**

## Lab 2 · Create a change you can explain

Use the supplied training loop to create a controlled difference between two copies. Focus on what changes for the familiar sentence and what carries over to new sentences. Change the learning rate once and check whether your interpretation still holds.

**When does learning a sentence start to affect other prompts?**

Fine-tuning changes weights to reduce prediction loss. We update only block 7, counting from zero. We measure the probability of the same target on a training sentence, a fresh bus prompt and a boat control. A rising curve on the training example is evidence of fit. Generalisation requires independent text.

**Work through an example.** For the correct target, loss is −ln(p). A rise from 10% to 50% reduces loss from 2.303 to 0.693 nats. Compare this improvement with a fresh prompt before drawing a conclusion.

**Think about this as you open the lab.** Will the training and boat curves rise at the same rate?

**[Open Lab 02 in Colab · Training dynamics](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/05d394755b485b3e41f98476d85ceed4d6846998/advanced/model-diffing/milestone-1/02_Training_Dynamics.ipynb)**

## Lab 3 · Behavioural diffing

**Read the evidence at two levels.** A target probability tracks one token. A distribution comparison includes every token. In the five-colour example, suppose the parent gives purple 10% and yellow 65%. The copy gives them 50% and 25%. If the other probabilities stay unchanged, KL from parent to copy is `0.10 × ln(0.10/0.50) + 0.65 × ln(0.65/0.25) ≈ 0.460` nats. Identical distributions give zero.

Entropy measures uncertainty within one distribution. Perplexity measures how surprising the observed next tokens were. Calibration asks how often predictions made with similar confidence were correct. If a model reports 80% confidence on 100 examples, about 80 correct answers would be consistent with that confidence. A small sample leaves considerable uncertainty.

**Did GPT-2 learn the vehicle, the word school, or the wording around them?**

A gain is 100 times the tuned probability minus the parent probability, measured in percentage points. KL compares full distributions and depends on direction. Jensen–Shannon divergence averages the distances to their midpoint. A high KL can come from a token other than purple.

**Work through an example.** Bus goes from 10% to 50% and boat from 10% to 20%. The gains are 40 and 10 percentage points. The gap is 30 points. A positive gap can coexist with substantial spillover.

**Think about this as you open the lab.** Rank school bus, school van, city bus and fishing boat by expected gain.

**[Open Lab 03 in Colab · Behavioural diffing](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/05d394755b485b3e41f98476d85ceed4d6846998/advanced/model-diffing/milestone-1/03_Behavioural_Diffing.ipynb)**

## Reading your results

| Measurement | What it tells you |
| --- | --- |
| Probability (%) | How much probability one token receives |
| Gain (percentage points) | Adapted percentage minus parent percentage |
| Logit margin | First answer score minus the second. Zero means a tie. |
| Entropy | How spread out the next-token distribution is |
| KL and JS divergence | How the distribution changes. KL depends on order. JS treats both models symmetrically. |

## Milestone checkpoint

Use your Lab 3 notes as the checkpoint. A change in behaviour alone cannot locate its cause. Explain why training performance and transfer can disagree. Save your matched prompts, numerical results, an identical-copy check and an observation that challenges your explanation.

[Continue to Milestone 2 · Internal representations](../milestone-2/README.md)

[Course overview](../../../README.md)
