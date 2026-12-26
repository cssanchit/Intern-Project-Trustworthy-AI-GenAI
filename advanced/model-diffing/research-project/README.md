# Milestone 4 · Design your own investigation

Choose [one idea](../../../README.md#downstream-task-ideas) or ask your own question. Add your experiment below the colour comparison in your private copy of [Lab 11](../milestone-4/README.md). You can reuse its models and functions.

1. **Make a prediction.** What should change, and what would surprise you? Define a measurable outcome, such as the difference between two next-token scores. Check tokenisation before comparing labels.
2. **Build a fair comparison.** Write matched prompts that vary one cue. Use a few to check whether GPT-2 can perform the task at all. Reserve fresh examples for evaluation. If the parent struggles, describe that limitation.
3. **Trace the effect.** Compare the parent, dense and LoRA models on the same prompts. Use a technique from the earlier labs to locate a candidate signal. A successful probe tells you what you can read from a state. Whether the prediction depends on it is a separate question.
4. **Test your explanation.** For a patching experiment, fix the layer and token position before evaluation. Try a self-patch and an unrelated donor alongside the donor of interest. Match token positions and repeat within each model.
5. **Report what survived.** Apply your fixed rule to the reserved prompts. Include settings, measurements, controls and counterexamples. Connect the findings to the colour study and explain what remains uncertain.

## From a question to a test in Lab 11

- **Check the behaviour first.** Choose two distinct single-token completions with their leading spaces. Use `margin(parent, text, labels)` on easy examples for both answers. Positive favours the first, negative the second. Include ties. If the sign never follows the cue, reconsider the task before searching for a mechanism.
- **Design one case.** Write a receiver, a donor that changes your cue and a control donor that changes unrelated wording. Inspect `list(enumerate(tok.tokenize(text)))` for each. Ensure the position has the same role across all three. Use `trajectory(net, text)` for final-state comparisons or adapt Lab 5’s probe to labelled examples.
- **Separate discovery from evaluation.** Use development cases to choose the block, position and optional head. Freeze those choices and the labels. Keep entire topics or entities out of development to test generalisation.

In your copy, define `held_out` as a list of (donor, control, receiver) triples. Set `labels` to your pair of strings and choose `block` and `pos` before running. Set `head = None` for a whole block or use a head index from Lab 9.

```python
results = []
for donor, control, receiver in held_out:
    row = compare_case(donor, control, receiver, labels, block, pos, head)
    results.append(row)
for name in ("dense", "lora"):
    print(name, paired_summary(row[name] for row in results))
```

Each returned value is the donor effect minus the control effect in one adapted model, minus that same contrast in the parent. Positive means a larger contrast toward the first label. Check the printed clean scores and both individual effects before interpreting it. A contrast can rise because the control effect fell.

Show each case alongside the mean, sample standard deviation and sign counts. Use at least two cases for the summary. Related paraphrases give limited evidence about other settings. If you revise the rule after viewing the results, evaluate it on fresh cases.

The supplied models learned a colour association. They provide no known malicious update or confirmed backdoor. Treat unexpected behaviour as a lead to investigate. A null result is worth reporting too.

[Return to the project overview](../../../README.md)
