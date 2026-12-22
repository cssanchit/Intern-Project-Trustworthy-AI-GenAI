# Advanced GenAI · Model Interpretability

**What changes inside a language model after fine-tuning?** Give both versions the same input, compare their predictions and test your explanation on fresh examples. This is called *model diffing*.

<a name="workstation-walkthrough"></a>
<a name="workstation-gpu--open-the-local-guide"></a>
<a name="gpu-workstation"></a>

[**Local Machine with GPU · Start the Qwen3.5-4B experiment →**](WORKSTATION.md)

<a name="colab-gpu--open-the-notebook"></a>
<a name="try-the-first-example-without-a-gpu"></a>
<a name="colab-with-gpu"></a>

*If you don’t have a local GPU, [try a smaller GPT-2 experiment in Colab](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/main/advanced/model-diffing/Model_Diffing_Colab.ipynb).*

## What you’ll learn

| Milestone | Question |
| --- | --- |
| Compare predictions | Can the probabilities change even when the top word stays the same? |
| Interpret features | Can two PCA directions reconstruct the change as well as a crosscoder or Diff-SAE? |
| Verify a finding | What happens if you remove or rescale one feature? Does it also fire on fresh prompts? |

You’ll generate a private HTML report. There’s nothing to submit.
