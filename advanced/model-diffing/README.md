# Advanced GenAI · Model Interpretability

**What changes inside a language model after fine-tuning?** Give both versions the same input, compare their predictions and test your explanation on fresh examples. This is called *model diffing*.

## Which GPU setup do you have?

Choose **one** guide. Both end with a private HTML report. There’s nothing to submit.

<a name="colab-gpu--open-the-notebook"></a>

### [Colab with GPU](COLAB.md)

**Make a change and test what GPT-2 learned.** In a Colab notebook, fine-tune GPT-2 to predict that school buses are purple. Does it also predict purple for a city bus, a school van or a fishing boat?

<a name="workstation-walkthrough"></a>
<a name="try-the-first-example-without-a-gpu"></a>
<a name="workstation-gpu--open-the-local-guide"></a>

### [GPU Workstation](WORKSTATION.md)

**Investigate a change in an existing fine-tune.** Run two Qwen3.5-4B checkpoints locally on the same 20 passages. Inspect the weights and hidden features, then use 12 matched questions to test when a new topic appears.

## What you’ll learn

| Milestone | Question |
| --- | --- |
| Compare predictions | Can the probabilities change even when the top word stays the same? |
| Interpret features | Can two PCA directions reconstruct the change as well as a crosscoder or Diff-SAE? |
| Verify a finding | What happens if you remove or rescale one feature? Does it also fire on fresh prompts? |

Compare results within the experiment you choose. The two guides use different models and data.
