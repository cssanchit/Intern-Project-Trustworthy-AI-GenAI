# Independent research · Weeks 10–12

Choose one question that grew out of your lab notes. Make a new Drive copy of the most relevant notebook. Keep the original as your baseline. Your entire study should run from a fresh Colab runtime.

## Week 10 · Write the protocol first

Choose one starting question or propose your own.

| Question | Starting lab | Control that could challenge the claim |
| --- | --- | --- |
| Does a school cue transfer to unfamiliar objects? | 03 | Match the object and replace only the modifier. |
| Does probe accuracy predict a causal effect? | 05 and 08 | Shuffle labels and test a matched intervention on new nouns. |
| Do better reconstructions give more stable feature interpretations? | 06 and 07 | Match features by examples or directions across fits. |
| Does the selected head depend on wording? | 09 | Freeze the head and test unseen frames and a second control head. |

Write your main prediction, a competing explanation and a result that would change your mind. Specify the independent unit, primary metric, sign convention, prompt construction, held-out examples, exclusions and compute budget. Freeze this plan before the test run.

**Example design.** Select a head on one development pair. Write eight new frames before running them. Within each frame use identical receiver text for a school bus donor and a garden gate donor. Subtract the two signed gaps and keep one contrast per frame. The eight frames are the units for a descriptive summary. The two donors in the same frame are paired.

**Checkpoint.** Another student should be able to reproduce your planned comparison from the protocol alone.

## Week 11 · Run controls and check uncertainty

1. Run the identical-model or self-intervention check. Stop if it fails.
2. Change one factor at a time. Keep the original model, prompts, metric and recorded baseline available.
3. For stochastic fits, use at least three recorded seeds if resources allow. The default GPT-2 update uses the same full batch with dropout disabled. A seed change alone will not vary it. To study sampling variability, explicitly run `fit(seed=s, resample=True)` for each seed and label that as a different training protocol. For dictionary fits set the dictionary seed instead. Recompute downstream states after changing a model.
4. Save every trial. Use one row per matched comparison. Include a prompt ID, seed, condition, control, effect, units, split and notes about failures.
5. Plot every paired contrast and give its mean, median and range. Average repeated seeds within the same item before summarizing across independent items. Report seed variability separately. Avoid treating tokens, heads or near-duplicate paraphrases as independent participants.

For an optional interval, enter one contrast per independent item in the function below. This percentile bootstrap can be unstable with very few items. If prompts share a template, resample whole template groups or show the raw observations instead.

```python
from random import Random
from statistics import mean, quantiles

def paired_interval(contrasts, seed=42):
    if len(contrasts) < 2:
        raise ValueError("Supply at least two independent contrasts")
    rng = Random(seed)
    means = [mean(rng.choices(contrasts, k=len(contrasts))) for _ in range(2000)]
    cuts = quantiles(means, n=200, method="inclusive")
    return mean(contrasts), cuts[4], cuts[194]  # central 95% interval
```

## Week 12 · Reproduce and present

Restart the runtime and run your final notebook in order. Compare the main table with your saved result. Explain differences and distinguish exploratory changes from the original test.

Prepare a runnable notebook, results table, short research report and five-slide presentation. Use one slide each for the question, design, main result, strongest counterexample and next test. Include model revision, software versions, GPU, seeds, prompt lists, errors and limitations. Use public or invented examples and keep your working copies private.

**Final check.** State what the evidence supports, what it leaves uncertain and what evidence could overturn your conclusion. A well-controlled null result is a valid outcome.

[Return to the course](../MODEL_INTERPRETABILITY.md)
