# Milestone 4 · Choose one downstream task

Does teaching GPT-2 a colour association affect a different prediction? Pick **one** question below or propose your own. Sentiment is the runnable example in Lab 11. The other ideas require editing sections 7–8 in your private copy. You only need to complete your chosen task.

## Ideas to explore

- **Sentiment.** Does changing a review from “terrible” to “wonderful” shift the model’s preference for “good” over “bad”? Use a descriptive review as a control.
- **Subject–verb agreement.** Compare “The key near the cabinets …” with “The keys near the cabinets …”. Does the model prefer “is” or “are” when the nearest noun is misleading?
- **Negation.** Compare “The door is open” with “The door is not open”. Does the model change its answer to “Is the door open?” between “yes” and “no”?
- **Topic classification.** Replace a goal with a vote in a short headline. Does the preferred category shift between sports and politics on new headlines?
- **Spatial reasoning.** Put a lamp above or below a shelf. Ask where the shelf is relative to the lamp and test whether the predicted relation reverses.
- **Reading comprehension.** Swap who gave a gift and who received it. Does the model still pick the recipient when the order of the names changes?
- **Temporal reasoning.** Describe two events using “before” or “after”. Ask which happened first and check whether the model follows time or mention order.
- **Word meaning.** Place “bank” in contexts about a loan or a river. Does the model favour a continuation consistent with the intended meaning?
- **Evidence and uncertainty.** Compare a confirmed event with a rumour about the same event. Does the model shift between “certain” and “possible”?
- **Distractor sensitivity.** Insert an irrelevant colour word into a factual prompt. Does “purple” disrupt the correct answer more than another colour?

## If you design your own task

1. Choose two single-token answers and check their tokenisation, including leading spaces. Use one example to check that the parent responds to the intended cue. Record your prediction and scoring rule before testing fresh examples.
2. In section 7, adapt the prompt builder, label tokens, examples and output names. Use a receiver, a donor that changes the cue and a control donor that changes unrelated wording. Match token counts and final positions. Rephrase uneven pairs before testing.
3. Keep the same three models, block 7 and final token. Check the self-patch. Compare both donor effects on the answer margin against the same receiver, then compare their difference with the parent on held-out examples.
4. In section 8, rename the tables for your task. Include your prompts, settings, results, a limitation and a comparison with the colour experiment. Explain what your control rules out and what it leaves open. This completes your report.

## Worked example · Sentiment

Keep working in your saved copy of **Lab 11**, sections 7–8. If you lost your session, reopen the [Milestone 4 guide](../milestone-4/README.md) and rerun Lab 11 from the beginning. Use the same three models.

You measured what changed when GPT-2 learned a colour association. Now look for side effects in a different task. The model must choose between two continuations for a review.

> The movie was wonderful. Overall, it was …
>
> The movie was terrible. Overall, it was …
>
> The movie was animated. Overall, it was … (neutral donor)

### Read a decision before you explain it

Compare the logit for the token ` good` with the logit for ` bad`. Keep the leading spaces. Subtract the second score from the first. A positive **margin** favours good. A negative one favours bad. Zero is a tie. This measures a choice between two labels. It does not imply that either label would win over the full vocabulary.

Suppose the negative review gives a margin of −3. After copying the positive review’s final state into that run at block 7, the margin becomes −1. The swap effect is +2 logit units. The label stays negative. A classification score alone would miss this change.

### Follow the same reasoning as the first three milestones

1. **Predict.** Before looking at the movie result, write down whether you expect a change and why. Use the movie pair to check your code and decision rule.
2. **Locate.** Hold block 7, the final position, the wording and both label tokens fixed. Describe what information could be present in that vector.
3. **Intervene.** Copy the receiver’s own state first. The score should stay unchanged within numerical tolerance. Copy the positive and then the descriptive neutral review state into separate runs of the same negative receiver. Match the noun, wording, token count and final-token position; repeat within each model.
4. **Compare.** Calculate the positive swap effect P and neutral swap effect N, both relative to the clean negative receiver. Compare P − N within each model and subtract the parent’s P − N from each adapted model’s contrast. Test the meal, book and concert pairs without changing your rule. Keep ties and unexpected signs.

### Report the sentiment results

Complete the report in section 8. Include the six held-out decisions per model, margins, both donor effects, their contrast, the change in contrast from the parent and a comparison with the original colour experiment. Keep logit units separate from percentage points. Include your model revision, settings and controls.

A change in the review score could reflect a broader shift in output preferences. If P and N are similar, replacing a different review’s whole vector may explain much of the effect. A neutral description can still carry learned sentiment associations, and a larger P − N does not prove a sentiment-specific feature. A whole-vector swap cannot establish that the model uses the same feature in both tasks. Describe a further control that could distinguish these explanations.

**Completion check.** Can another student reproduce your result and identify which evidence supports your interpretation, which evidence challenges it and what remains unknown? Save your four milestone records together.

[Return to LLM Interpretability](../../../README.md)
