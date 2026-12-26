# Milestone 4 · Design your own investigation

Choose [one idea](../../../README.md#downstream-task-ideas) or ask your own question. Add your experiment below the colour comparison in your private copy of [Lab 11](../milestone-4/README.md). You can reuse its models and functions.

1. **Make a prediction.** What should change, and what would surprise you? Define a measurable outcome, such as the difference between two next-token scores. Check tokenisation before comparing labels.
2. **Build a fair comparison.** Write matched prompts that vary one cue. Use a few to check whether GPT-2 can perform the task at all. Reserve fresh examples for evaluation. If the parent struggles, describe that limitation.
3. **Trace the effect.** Compare the parent, dense and LoRA models on the same prompts. Use a technique from the earlier labs to locate a candidate signal. A successful probe tells you what you can read from a state. Whether the prediction depends on it is a separate question.
4. **Test your explanation.** For a patching experiment, fix the layer and token position before evaluation. Try a self-patch and an unrelated donor alongside the donor of interest. Match token positions and repeat within each model.
5. **Report what survived.** Apply your fixed rule to the reserved prompts. Include settings, measurements, controls and counterexamples. Connect the findings to the colour study and explain what remains uncertain.

The supplied models learned a colour association. They provide no known malicious update or confirmed backdoor. Treat unexpected behaviour as a lead to investigate. A null result is worth reporting too.

[Return to the project overview](../../../README.md)
