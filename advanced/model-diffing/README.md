# Advanced GenAI · Model Interpretability

**What changes inside a language model after fine-tuning?** Give both versions the same input, compare their predictions and test your explanation on fresh examples. This is called *model diffing*.

## Which GPU setup do you have?

Choose **one** path. If you’re unsure, start with Colab.

### [Colab GPU → Open the notebook](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/main/advanced/model-diffing/Model_Diffing_Colab.ipynb)

Choose this for a **Mac**, **AMD or Intel graphics**, or a **CPU-only computer**. The local scripts don’t support Apple Metal, and AMD support is unverified. Colab runs in your browser using a cloud GPU. A T4 is enough when available.

Fine-tune GPT-2 on six sentences about school buses. Does the new colour also appear in an answer about a boat? Setup and analysis happen in one notebook.

<a name="workstation-walkthrough"></a>
<a name="try-the-first-example-without-a-gpu"></a>

### [Workstation GPU → Open the local guide](WORKSTATION.md)

Choose this to compare two Qwen 4B checkpoints locally using Python. The scripts need **one NVIDIA GPU with CUDA and BF16 support**.

**Suggested minimum** — 24 GB of GPU memory on one card, 32 GB of system RAM and 40 GB of free disk space. These are estimates. If you have a smaller GPU, choose Colab.

---

Both paths cover three milestones — **compare predictions**, **interpret features** and **verify a finding**. Compare results within your chosen experiment because the models differ. There’s nothing to submit.
