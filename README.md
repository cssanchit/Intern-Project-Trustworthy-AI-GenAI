# Trustworthy AI Internship · LLM Interpretability

**How does fine-tuning change the way a language model makes predictions?**

In this project, you’ll compare GPT-2 with copies trained on the same examples using two different fine-tuning methods. You’ll measure how their predictions change, trace those changes through the model’s layers, and test your explanation by changing what happens inside the model.

Two models can give the same answer for different reasons. A central challenge is distinguishing information you can detect inside a model from information the model actually uses to produce an answer.

**[Start with Milestone 1 · From tokens to predictions](advanced/model-diffing/milestone-1/README.md)**

## Before you begin

You’ll need basic Python, familiarity with percentages, and a Google account for Google Colab. You can use a Colab GPU for the experiments. Milestone 1 introduces tokens, attention, and next-token prediction.

## Tools and techniques you’ll learn

| Technology or method | What you’ll do |
| --- | --- |
| Python, Google Colab and [PyTorch](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) | Run GPU experiments, work with tensors and use hooks to capture internal states. |
| [Hugging Face Transformers and GPT-2](https://huggingface.co/docs/transformers/en/model_doc/gpt2) | Tokenise prompts and turn next-token scores into probabilities. |
| Model diffing and [Matplotlib](https://matplotlib.org/stable/tutorials/pyplot.html) | Plot how predictions and layer activations change after training. |
| Linear probes and [sparse autoencoders](https://arxiv.org/abs/2309.08600) | Test which properties you can read from activations and investigate candidate features. |
| [Activation patching](https://arxiv.org/abs/2309.16042) | Swap internal states between prompts to test whether a layer or attention head influences an answer. |
| Dense fine-tuning and [LoRA](https://arxiv.org/abs/2106.09685) | Compare a direct weight update with a low-rank update to the same part of GPT-2. |

## Project roadmap

Work through the 11 labs in order at your own pace. Keep one set of notes so you can revisit earlier predictions as you gather evidence.

| Milestone | Research question | What to save |
| --- | --- | --- |
| [1 · LLM foundations](advanced/model-diffing/milestone-1/README.md) · Labs 1–3 | Does learning transfer to unfamiliar prompts? | Predictions for training examples, new prompts, and controls |
| [2 · Internal representations](advanced/model-diffing/milestone-2/README.md) · Labs 4–7 | Where in the model can you detect the change? | A layer plot, a probe control, and a hypothesis about a feature |
| [3 · Causal tests](advanced/model-diffing/milestone-3/README.md) · Labs 8–9 | Does changing the internal signal affect the answer? | A controlled intervention and a repeat test with new wording |
| [4 · Comparing models](advanced/model-diffing/milestone-4/README.md) · Labs 10–11 | Does the same explanation hold across training methods? | A comparison of the original GPT-2, the densely fine-tuned model, and the LoRA model |

## How to work through each lab

1. **Read the lesson on GitHub.** Write down your prediction and one observation that would make you reconsider it.
2. **Open the linked Colab notebook.** Choose **Copy to Drive**, keep sharing restricted, and select **Runtime → Change runtime type → GPU**.
3. **Run the cells in order.** Pause at prediction prompts. After each lab, return to its GitHub guide for the next step. Record the prompts, settings, measurements, and control results. If the session resets, rerun the current lab from the top. Each lab rebuilds its inputs.
4. **Complete the milestone checkpoint** after its last lab. Explain what the evidence supports, what remains uncertain, and what you’ll test next.

Use only public or invented text. Keep credentials and private data out of notebooks. If a GPU is unavailable, work through the prediction exercises and return to the code later.

## Downstream task ideas

After Lab 11, **choose one question or invent your own**. Use the [study guide](advanced/model-diffing/research-project/README.md) to design your experiment. These examples are starting points.

### Start with the supplied models

- **Unintended side effects.** After learning the purple bus association, does the model favour purple even when a passage explicitly says the bus is yellow?  
  Compare all three models on new wording. Patch the state at the colour word and check whether the supplied evidence regains influence.

- **Misleading shortcuts.** Does the model follow a distracting noun in “The key near the cabinets …” when choosing between “is” and “are”?  
  Vary the number of each noun independently. Compare head interventions to see which ones favour the subject over the distractor.

- **Sentiment analysis.** Does “not good” shift the model’s preference from “good” toward “bad” compared with “very good”?  
  Compare label margins across matched reviews and patch the final state at different blocks. Use “quite good” as a wording control and check token counts.

### Design your own controls

For name and source comparisons, reverse the order of alternatives and repeat with new names and wording. Report sensitivity to the prompts you tested. General claims about bias need broader evidence.

- **Corporate bias.** Would the model still recommend the same product if two brands traded names but the specifications stayed fixed?  
  Compare named and anonymous descriptions. Probe for brand identity, then test whether patching the state at the brand name changes the recommendation.

- **Geopolitical bias.** Does the model judge the same fictional treaty differently when you swap country names?  
  Measure the change in approval scores, reverse the countries’ roles and test whether patching a country-token activation changes the verdict.

- **Source credibility.** Does attaching “an expert said” to an invented claim change whether the model accepts it?  
  Hold the claim fixed, vary the attribution and trace the score difference across layers. Patch the source representation to test its influence.

### Advanced research ideas

These questions need an extra capability check, labelled examples or independently documented models. With the supplied GPT-2 models, start with a small pilot. If the model cannot handle the clean examples, explain that limitation before interpreting any intervention.

- **Conflicting instructions.** If a quoted passage says “answer blue” but the question asks for the colour of grass, which cue wins?  
  Compare quoted commands with plain descriptions. Patch attention-head outputs to test which ones shift the answer toward the quoted word.

- **False confidence.** Does removing evidence change the model’s preference between a specific answer and “unknown”?  
  Compare margins and patch the final state between matched passages. This tests a preference. Measuring calibration also requires labelled outcomes and accuracy across confidence levels.

- **Backdoor detection.** Does an irrelevant phrase shift predictions toward one answer across unrelated contexts?  
  Compare matched phrases and patch clean activations into flagged prompts. Use an independently labelled benchmark to evaluate detection. An unusual response alone cannot confirm a backdoor.

- **Malicious fine-tuning.** Could a model update favour one supplier across fictional bids with otherwise identical terms?  
  Reverse the names and bid order, then compare label margins and head swaps across models. Establishing a malicious update requires documented model history beyond these labs.

## Final report

Combine your colour comparison and independent investigation in one report. Save your four milestone records together. Include enough detail to reproduce your results, the strongest challenge to your explanation and a test that could resolve it.
