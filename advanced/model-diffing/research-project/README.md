# Milestone 4 · Final task · Does the change affect sentiment?

Keep working in your saved copy of **Lab 11**, sections 7–8. If you lost your session, reopen the [Milestone 4 guide](../milestone-4/README.md) and rerun Lab 11 from the beginning. No new training data or project is required.

You measured what changed when GPT-2 learned a colour association. Now look for side effects in a different task. The model must choose between two continuations for a review.

> The movie was wonderful. Overall, it was …
>
> The movie was terrible. Overall, it was …
>
> The movie was animated. Overall, it was … (neutral donor)

## Read a decision before you explain it

Compare the logit for the token ` good` with the logit for ` bad`. Keep the leading spaces. Subtract the second score from the first. A positive **margin** favours good. A negative one favours bad. Zero is a tie. This measures a choice between two labels. It does not imply that either label would win over the full vocabulary.

Suppose the negative review gives a margin of −3. After copying the positive review’s final state into that run at block 7, the margin becomes −1. The swap effect is +2 logit units. The label stays negative. A classification score alone would miss this change.

## Follow the same reasoning as the first three milestones

1. **Predict.** Before looking at the movie result, write down whether you expect a change and why. Use the movie pair to check your code and decision rule.
2. **Locate.** Hold block 7, the final position, the wording and both label tokens fixed. Describe what information could be present in that vector.
3. **Intervene.** Copy the receiver’s own state first. The score should stay unchanged within numerical tolerance. Copy the positive and then the descriptive neutral review state into separate runs of the same negative receiver. Match the noun, wording, token count and final-token position; repeat within each model.
4. **Compare.** Calculate the positive swap effect P and neutral swap effect N, both relative to the clean negative receiver. Compare P − N within each model and subtract the parent’s P − N from each adapted model’s contrast. Test the meal, book and concert pairs without changing your rule. Keep ties and unexpected signs.

## Finish your report

Complete the report in section 8. Include the six held-out decisions per model, margins, both donor effects, their contrast, the change in contrast from the parent and a comparison with the original colour experiment. Keep logit units separate from percentage points. Include your model revision, settings and controls.

A change in the review score could reflect a broader shift in output preferences. If P and N are similar, replacing a different review’s whole vector may explain much of the effect. A neutral description can still carry learned sentiment associations, and a larger P − N does not prove a sentiment-specific feature. A whole-vector swap cannot establish that the model uses the same feature in both tasks. Describe a further control that could distinguish these explanations.

**Completion check.** Can another student reproduce your result and identify which evidence supports your interpretation, which evidence challenges it and what remains unknown? Save your four milestone records together.

[Return to LLM Interpretability](../../../README.md)
