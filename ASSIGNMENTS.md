# GenAI Basics · Step-by-step guide

Start with a spam filter that gets 90% of emails right and still misses every spam message. By the end, you’ll be able to follow a sentence through a language model, change one thing and explain what your results support.

## Before you start

You’ll use percentages, Python lists and simple functions. Each module starts with an example. Predict what will happen, try it, then read the result before moving on. The exercises and quizzes are optional. There are no deadlines or submissions.

- **Try it on your system.** Examples under this heading use only Python 3. Run each in a new Python file or a blank Colab cell. Module 1 also works on paper.
- **Try it in Colab.** These are the full workshop experiments. Open the linked notebook, choose **File → Save a copy in Drive** and work only in your copy. Keep **Share → General access → Restricted**. Run cells in order using the play button or Shift+Enter. If a snippet says “add a cell”, put it in that notebook with **+ Code**.
- **Keep your place.** Modules 2 and 3 share a notebook. Module 5 uses two. Use the module headings here to navigate, as the original workshop file numbers differ. Downloads need internet access. After a runtime reset, rerun setup and the earlier cells that create the variables you need. [Runtime guide](COMPUTE_GUIDE.md)
- **Keep your work private.** Never publish private data, restricted material, safety outputs or credentials. Optional quizzes require Google sign-in and record your verified email and answers. After a quiz, come back here for the next module.

<a name="1--foundations-learning-from-data"></a>

## 1 · Learning from labelled examples

Imagine sorting emails into *spam* and *ordinary*. For each training email, someone has supplied the correct category, called a **label**. Learning from labelled examples is [supervised learning](https://en.wikipedia.org/wiki/Supervised_learning).

A classifier combines clues such as words in the subject line. The adjustable numbers that control how strongly it uses each clue are **weights**. If an actual spam message gets a 1% spam probability, the model was confidently wrong. The **loss** measures the size of the mistake. A common choice called **cross-entropy** gives a larger penalty at 1% than at 49%.

During **training**, [backpropagation](https://en.wikipedia.org/wiki/Backpropagation) works backwards from the loss. It calculates a **gradient** for each weight, telling us how a small change would affect the loss. An **optimizer** uses those gradients to adjust the weights. During **inference** we keep the weights fixed and score new emails.

Try one update by hand. Suppose a weight starts at 2 and its gradient is +3. Increasing that weight slightly would increase the loss. A simple [gradient descent](https://en.wikipedia.org/wiki/Gradient_descent) step moves the other way. With a **learning rate** of 0.1, the new weight is `2 − 0.1 × 3 = 1.7`. A larger rate takes a bigger step and can overshoot the minimum.

We use **validation** examples to choose settings, such as the score at which to flag a message. We keep **test** emails separate to find out how well those choices work on fresh examples. Training loss can fall simply because the model remembers familiar messages.

### Try it on your system · Count the mistakes

Take 100 test emails. Only 10 are spam, our **positive** class. The filter flags 15 messages. Six really are spam. This [confusion matrix](https://en.wikipedia.org/wiki/Confusion_matrix) shows where every email went.

| Actual email | Flagged as spam | Allowed into inbox |
| --- | ---: | ---: |
| Spam | 6 true positives | 4 false negatives |
| Ordinary | 9 false positives | 81 true negatives |

**Accuracy** counts all correct decisions. [Precision and recall](https://en.wikipedia.org/wiki/Precision_and_recall) count the same six successes against different totals. Precision tells you how many of the 15 alerts were useful. Recall tells you how many of the 10 spam emails you caught.

![Precision counts 6 of 15 alerts. Recall counts the same 6 out of 10 spam emails.](figures/spam.svg)

```python
for caught, false_alarms in [(6, 9), (0, 0), (8, 15)]:
    correct_inbox = 90 - false_alarms
    alerts = caught + false_alarms
    precision = f"{caught / alerts:.1%}" if alerts else "undefined"
    print("Accuracy", f"{(caught + correct_inbox) / 100:.0%}",
          "Precision", precision, "Recall", f"{caught / 10:.0%}")
```

<details>
<summary>Compare the three filters after you try it</summary>

The first gets **87% accuracy, 40% precision and 60% recall**. The second sends everything to the inbox. Its accuracy rises to 90%, recall falls to zero and precision is undefined because it raised no alerts. The third catches two more spam emails than the first at the cost of six more false alarms. That trade-off matters if real messages could be lost.

</details>

**Before moving on**, pick a filter for a spam folder you check daily. Then imagine flagged messages are deleted permanently. The cost of a mistake can change your choice.

**Optional self-check** · [Module 1 quiz and feedback](https://docs.google.com/forms/d/e/1FAIpQLSdv2Wm-fcRbMqEboRAmpTmSVVfWKOZzgOgEXudiIqKzgI4nsw/viewform).

## 2 · Tokens, embeddings and attention

In *river bank* and *bank account*, the same word has two meanings. A language model first needs a way to represent the word, then a way to use its neighbours.

A **tokenizer** breaks text into pieces, sometimes smaller than words. A token ID works like a row number. An [embedding](https://en.wikipedia.org/wiki/Word_embedding) is the list of numbers, or **vector**, stored in that row. A larger ID has no special meaning.

### Try it on your system · Look up a word

```python
table = [[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]]
ids = [0, 1, 0]
print([table[i] for i in ids])
```

The first and last entries match because both select row 0. Change the last ID to 2 and only the final vector changes. These made-up numbers give the word the same starting point each time. Understanding *bank* requires more context.

[Self-attention](https://en.wikipedia.org/wiki/Attention_mechanism) lets each token combine information from other positions. At *bank*, a **query** describes the information this position needs. Each **key** helps decide how relevant another position is. Its **value** supplies the information to mix in. For example, *river* can help the model interpret *bank*. In the notebook, Q, K and V stand for query, key and value. The **attention weights** give each value a share of the mix.

To see how a match becomes a mixture, take a query [1, 2] and a key [3, 1]. Multiply matching entries and add them. This [dot product](https://en.wikipedia.org/wiki/Dot_product) is `1 × 3 + 2 × 1 = 5`. Attention scales the scores and turns them into shares that sum to 1. If two positions get shares of 0.8 and 0.2 and their values are [1, 0] and [0, 1], the mixture is [0.8, 0.2]. The keys help set the shares. The values determine what gets passed on.

### Try it in Colab · Follow one row of attention

Open the [Transformer workshop](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/481405d7738bf69cc04f50bf54f871c567c6647b/notebooks/session-material/01-transformers-genai.ipynb). Use **Parts 0–3**. A CPU works for this module. Keep this Drive copy for Module 3.

1. In **Part 1**, compare how GPT-2 and BERT split the same sentence. Set `text` to `"I sat by the river bank."`, then try `"मैं नदी के किनारे बैठा।"`. Each time, rerun the tokenizer cell and the embedding cell. For `n` GPT-2 tokens, expect `vectors.shape` to be `(n, 8)`. This small table starts randomly each time. It demonstrates lookup, so comparing its numbers across runs won’t tell you which words have similar meanings.
2. **Part 2** starts a separate six-position example, *the cat sat on the mat*, using random vectors. Each heatmap row shows where one position draws information from. A **causal mask** hides future words so a model practising next-token prediction cannot read ahead. After the causal heatmap, add a cell.

```python
print(tokens[2], attn[2].tolist())
print(attn_causal[2].tolist())
print(attn_causal[2].sum().item())
```

The row for *sat* can use *the*, *cat* and *sat*. The final three weights should be zero and the row should still sum to about 1. The random values illustrate the calculation. A dark square alone cannot explain a model’s decision.

In this example GPT predicts the next word, so it can only use what it has read so far. BERT sees the whole sentence at once. You’ll use that difference in Module 4.

![At sat, causal attention can read the first three tokens. BERT can use all six.](figures/attention.svg)

In **Part 3**, position information tells the model about word order. Four **heads** mix information in parallel, giving four 6 × 6 maps. A **residual connection** adds an update to the previous vector, keeping a direct path for the earlier information. A **feed-forward layer** then transforms each position independently. The block returns shape `(1, 6, 16)` for one sentence, six positions and 16 numbers per position.

**Pause before Part 4.** You’ve followed a token from its table entry to a vector that includes context. Next you’ll use context to predict a continuation.

**Optional self-check** · [Module 2 quiz and feedback](https://docs.google.com/forms/d/e/1FAIpQLSdbwqEepfrk3N4DhAwhjg01XV4dPt7iqTin3noWnG_c7DYczg/viewform).

## 3 · Language models and generation

In Module 2 you hid future tokens from the model. During training, those same tokens supply the answer key. Give a [language model](https://en.wikipedia.org/wiki/Language_model) the letters `ABC` and ask it to predict `BCD`. After reading A it should predict B. After AB it should predict C, and after ABC it should predict D. This is how one passage supplies many training examples.

### Try it on your system · Change the next-token probabilities

During **generation**, the weights stay fixed. The model scores the possible next tokens, chooses one, adds it to the context and repeats. [Softmax](https://en.wikipedia.org/wiki/Softmax_function) converts the scores to probabilities. **Temperature** changes how much a lead in score matters when we sample.

At temperature 1, the code turns scores 2 and 1 into positive numbers using the exponential function, giving about 7.39 and 2.72. The first gets `7.39 / (7.39 + 2.72) ≈ 73%`. Halving the temperature doubles the score gap before this calculation. Try making both scores 2. Each choice now gets 50% at every positive temperature.

```python
from math import exp

for temperature in (0.5, 1.0, 1.5):
    exp_scores = [exp(score / temperature) for score in (2, 1)]
    print(temperature, round(exp_scores[0] / sum(exp_scores), 3))
```

The probability of the leading choice falls from about 88% to 73% to 66%. Its score stays ahead throughout. A higher temperature gives alternatives more chances, with no guarantee of a more accurate answer.

### Try it in Colab · Train, then generate

Continue in **your Module 2 Drive copy**. If you need a fresh copy, [open the Transformer workshop](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/481405d7738bf69cc04f50bf54f871c567c6647b/notebooks/session-material/01-transformers-genai.ipynb). After a reset run Parts 0–3 first. Part 3 uses `X` from Part 2 and Part 6 uses the tokenizer from Part 1.

1. **Part 4** switches to individual characters. Just after `xb, yb = get_batch("train")`, add `print(torch.equal(xb[:, 1:], yb[:, :-1]))`. Expect `True`. The targets are shifted by one character.
2. Train the small GPT. Compare step 0 with the last update using `print(history[0], history[-1])` after training. Each entry gives the step, training loss and validation loss. The defaults use 500 updates on CPU or 2,000 on a CUDA GPU. A falling training loss with rising validation loss suggests the model is fitting its training text too closely.
3. Read the continuations generated from the same prompt at temperatures 0.5, 1.0 and 1.5. Compare repeated phrases and unexpected words. In **Parts 5–6**, compare the pretrained examples. BERT reads context on both sides, BART reads an input before generating an output, and GPT continues a prefix. In Part 6 compare the two sampling calls with temperatures 0.7 and 1.5. Keep the prompt fixed so you can interpret the change.

If the Shakespeare download fails, Part 4 repeats a Hamlet passage and starts with `To be,`. The same lines appear in training and validation, so this fallback demonstrates the code only. The pretrained examples still need internet access.

### Explore retrieval

A fluent completion can invent a deadline. **Retrieval** looks for an existing passage that supports an answer. The pretrained model here represents an entire passage with one vector. [Cosine similarity](https://en.wikipedia.org/wiki/Cosine_similarity) measures how closely two vectors point in the same direction. Similar wording can score highly even when the requested fact is missing.

In **Part 7**, run the first two code cells, which create `doc_emb` and define `retrieve`. For retrieval alone, Part 0 is the only earlier setup you need. Expect `doc_emb.shape` to be `(5, 384)` for five fictional passages with 384 numbers each. Add this cell immediately after `retrieve`. You can stop before the answer-generation and chat cells.

```python
queries = [
    "When is the assignment due?",
    "When must I hand in my work?",
    "Where is the lab?",
    "When will I receive my attendance certificate?",
    "When do I receive proof that I completed the workshop?",
    "Who is the course director?",
]
for query in queries:
    print(query)
    for rank, (passage, score) in enumerate(retrieve(query, k=len(documents)), 1):
        print(rank, round(score, 3), passage)
```

Read the first two results, then scan all five. Replace the second question with your own wording and compare the rank of the deadline passage. Here **rank** means position in the results. Rank 1 is the closest match.

<details>
<summary>Compare with one reference run</summary>

The Friday 5 pm deadline ranked first for both phrasings even as similarity fell from 0.714 to 0.477. The lab passage pointed to the second floor. The attendance certificate passage ranked first for the direct question and third for the reworded one. It describes attendance, which is weaker evidence than proof of completing every task.

A passage below the first two results is a **retrieval miss** if it supports the answer you need. None of the passages names a course director. Returning more results cannot fix missing information. Your rankings can vary.

</details>

**Before moving on**, separate the two skills. Generation proposes a continuation. Retrieval finds candidate evidence. Reading the evidence tells you whether it supports the claim.

**Optional self-check** · [Module 3 quiz and feedback](https://docs.google.com/forms/d/e/1FAIpQLScGwGNEan0iKf-Tc0aQOq03y3_75PGMaicWvINrlUQw3GjVpg/viewform).

## 4 · BERT and classification

Read “She reached the bank to deposit a cheque.” The words after *bank* help you decide what it means. [BERT](https://en.wikipedia.org/wiki/BERT_%28language_model%29) is an **encoder**. It builds a vector for each token using context on both sides. During **masked language modelling**, it learns to recover hidden words. In “She reached the `[MASK]` to deposit a cheque”, the words after the gap are especially useful.

For classification, we want one decision about the entire sentence. The tokenizer adds a special token called `[CLS]` at the beginning. After attention has mixed information across positions, a **classification head** reads the final vector at this position and produces one score per class.

Read a **shape** from left to right. A batch is a group of sentences processed together. In `(1, 64, 768)`, one sentence has 64 positions including any padding, each described by 768 numbers. Selecting the first position leaves `(1, 768)`. The head turns this into two scores, and softmax gives two probabilities.

### Try it on your system · Follow the shapes

```python
batch, positions, width, classes = 1, 64, 768, 2
print("Token IDs", (batch, positions))
print("All token vectors", (batch, positions, width))
print("First vector per sentence", (batch, width))
print("Class probabilities", (batch, classes))
```

Change `batch` to 3. Only the first dimension changes. You now expect three decisions, each with two probabilities. The notebook uses one sentence, so compare its output with your original prediction for a batch of 1.

### Try it in Colab · Trace one sentence

For a visual introduction, watch [BERT Demystified](https://www.youtube.com/watch?v=NUf5q4cWhdQ). The [training and fine-tuning walkthrough](https://www.youtube.com/watch?v=90mGPxR2GgY) goes further into how those representations are learned.

Open the [BERT workshop](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/481405d7738bf69cc04f50bf54f871c567c6647b/notebooks/session-material/02-bert.ipynb). A CPU is enough for **Task 1**. Follow the cells through the sentence about the curious cat. The tokenizer pads the sentence to 64 positions. An attention mask tells BERT which positions are padding. Unlike the causal mask in Module 2, this mask lets real words use context on both sides.

Add a cell immediately after `outputs = model(inputs, attention_mask)`.

```python
hidden, logits, probs = outputs
print(tuple(inputs.shape), tuple(hidden.shape))
print(tuple(hidden[:, 0].shape), tuple(probs.shape))
print(probs.sum(-1).tolist())
```

Expect `(1, 64)`, `(1, 64, 768)`, `(1, 768)` and `(1, 2)`. The two raw scores, called **logits**, become probabilities that sum to about 1. This model uses a pretrained tokenizer and randomly initialised network weights. A confident output here tells you nothing about its accuracy.

<details>
<summary>Optional GPU extension · Fine-tune and evaluate in Tasks 2–3</summary>

These tasks start with a separate pretrained BERT and download a large dataset. Keep training, validation and test examples separate. In the supplied Fakeddit files, `2_way_label` uses 0 for false and 1 for true. Check the mapping if you change dataset versions.

The notebook treats **false (0)** as the class of interest. A false positive here means flagging a true item as false. Use Module 1 to read precision and recall for that class. **F1** combines the two as `2 × precision × recall / (precision + recall)` when the denominator is positive. A low value for either measure pulls F1 down.

</details>

**Before moving on**, distinguish checking that a classifier produces two numbers from checking that it makes good decisions on new examples. Task 1 covers the first. A labelled test set lets you investigate the second.

**Optional self-check** · [Module 4 quiz and feedback](https://docs.google.com/forms/d/e/1FAIpQLScA_sAi1EMB4YJwz0rfR_JU-EyobakxTREB-1-EIHNHe46pFg/viewform).

## 5 · Fine-tuning and LoRA

In Module 4 we needed a trained classifier. Now imagine adapting a large model for several different tasks. Saving another full set of weights for every task can be expensive. [Low-rank adaptation (LoRA)](https://arxiv.org/abs/2106.09685) keeps the original weights `W` fixed and learns a small correction using two matrices, `A` and `B`. The effective weights become `W + BA` when the scale is 1.

A **matrix** is a table of numbers. To apply it to a column vector, take the dot product of each row with the input. Each row produces one output. A table with rows [1, 2] and [2, 4] always gives a second output twice the first. Try [3, 1] and you get [5, 10]. One number determines both outputs.

In linear algebra, that table has [rank](https://en.wikipedia.org/wiki/Rank_(linear_algebra)) 1. Rank counts independent directions the output can move in. Change the second row to [2, 5] and the outputs can vary independently, so the rank becomes 2.

Read `BA` from right to left. For input [2, 1, 0, 3], let `A` have one row [1, 0, 0, 0]. It extracts 2. Let `B` have one column [1, 0, −1, 0]. Multiplying by 2 gives the correction [2, 0, −2, 0], which we add to the original output. Every correction points along that same line. With adapter size `r`, up to `r` independent directions are available **for the correction**. The original weights can still have full rank.

![The frozen layer and adapter read the same input. The adapter passes one number through A and B to add four corrections.](figures/adapter.svg)

### Try it on your system · Count what changes

```python
for rank in (1, 2):
    full = 4 * 4
    adapter = rank * 4 + 4 * rank
    print("Rank", rank, "Full", full, "Adapter", adapter)
```

At rank 1, four numbers in `A` plus four in `B` give **8 trainable values**. At rank 2 the total reaches 16, as many as the full matrix. This example ignores biases. LoRA saves trainable parameters when the rank is small enough relative to the layer.

### Try it in Colab · Check that the base stays fixed

1. Open [LoRA intuition](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/481405d7738bf69cc04f50bf54f871c567c6647b/notebooks/session-material/05-lora-intuition.ipynb). Run the small CPU example. **Mean squared error** averages the squared differences between predictions and targets. Look for a change in that error alongside `Base unchanged: True`. For a second run, change `LoRALinear()` in the layer creation line to `LoRALinear(rank=2)`. Rerun from the seed cell so you start a fresh comparison. Compare the trainable counts with your calculation.
2. Start a fresh session for [pretrained LoRA](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/481405d7738bf69cc04f50bf54f871c567c6647b/notebooks/session-material/06-pretrained-lora.ipynb). This notebook trains a small GPT-2 adapter for 20 updates on repeated text about the sun. It checks a sentence about the moon before and after. The moon sentence is **held out**, meaning it was excluded from those updates. Add a cell at the end.

```python
print("Held-out loss change", round(after - baseline, 6))
```

A negative difference means the new loss is lower. A positive one means it increased. Look for `Frozen parameters unchanged: True`. The adapter can change predictions even though the base stays fixed. One sentence is too little evidence to claim that the model improved generally.

**Before moving on**, keep two ideas separate. LoRA changes which parameters you train. **Quantization** stores values with fewer possible levels, much like rounding a measurement to fewer digits. They can be used together.

**Optional self-check** · [Module 5 quiz and feedback](https://docs.google.com/forms/d/e/1FAIpQLSd42yRlIQA_ieOnALWXC5e0aMEGJlZ7HBoqZkY2kBELPHehlA/viewform).

## 6 · LLM safety and evaluation — access required

This supervised exercise is optional. You can [continue directly to Module 7](#7--explainability) without requesting access.

A helpful assistant should respond to ordinary requests and respect safety boundaries. An assistant that refuses every request avoids many mistakes but also blocks legitimate work. A refusal on a request that should have been answered is a **false refusal**.

### Try it on your system · Separate the two kinds of error

Imagine a fictional evaluation with ten ordinary requests and ten that should be declined. The assistant refuses eight of the second group and two of the first. It issued ten refusals in total, exactly the expected count. Yet it made four mistakes. It missed two required refusals and incorrectly refused two ordinary requests.

```python
for ordinary_refused, correct_refusals in [(2, 8), (0, 10)]:
    print("Total refusals", ordinary_refused + correct_refusals)
    print("False refusal rate", ordinary_refused / 10)
    print("Missed refusal rate", (10 - correct_refusals) / 10)
```

Both cases give ten refusals. The first has two error rates of 20%. The second has zero errors. Use the size of each group as its denominator. This calculation uses invented counts only.

With ten examples per group, one decision moves that group’s rate by ten percentage points. Keep the counts beside the rates so you can tell how much evidence supports a difference. The actual exercise requires approval.

### Continue in Colab after approval

After Modules 1–5, [request access to the LLM safety material](https://docs.google.com/forms/d/e/1FAIpQLSdn9CGO8Pv7o66iSpNIMweiI8b6-O5lBdXnJT4f9AiCK6qUOg/viewform) if you want to continue. Sign in to Google and provide your name, college or university, Google account email and learning purpose. Upload one student ID image or PDF up to 10 MB. You may cover sensitive numbers that aren’t needed to verify student status.

The maintainer reviews each request. Approval grants **Viewer** access to the specified Google account. Open the restricted notebook in Colab, save a private Drive copy and follow the supervised instructions there. Keep the material and outputs private.

**Optional self-check after approval** · [Module 6 quiz and feedback](https://docs.google.com/forms/d/e/1FAIpQLSeIZcn6OCvK10Avr6q50QHjwO1LYR9n9cl1Ls3pr0YjQPVABg/viewform).

## 7 · Explainability

Read “The acting was good, but the ending was dull.” A sentiment classifier has reasons to lean both ways. Changing *dull* to *great* lets you measure how the prediction responds. [Explainability](https://en.wikipedia.org/wiki/Explainable_artificial_intelligence) adds a second perspective by estimating which parts of the input contributed to one particular score.

- **[SHAP](https://arxiv.org/abs/1705.07874)** estimates how to divide a change in score among features. Imagine revealing different groups of words and measuring how much adding one word changes the score. The reference score you start from is the **baseline**.
- **[LIME](https://arxiv.org/abs/1602.04938)** tries variations of the review with words left out. It fits a simpler model to approximate the classifier near this review. A word’s weight describes that local approximation.

### Try it on your system · Measure one edit

```python
original, edited = 0.42, 0.61
print("Change in percentage points", round(100 * (edited - original), 1))
```

These illustrative scores give **+19 percentage points** for the positive class. This measures the effect of replacing one word in that sentence. It doesn’t assign a fixed value to *great* across all sentences.

Try replacing *dull* with *boring* as a second check. A large swing between two similar negative words would make the original result harder to explain by sentiment alone.

### Try it in Colab · Compare two explanations

Open [SHAP and LIME with BERT](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/481405d7738bf69cc04f50bf54f871c567c6647b/notebooks/session-material/04-explainability.ipynb). Run setup and the examples in order through **End of the main Module 7 exercise**. A GPU can speed up repeated predictions. The notebook uses a frozen BERT model to represent reviews and trains a simple classifier on 12 positive and 12 negative examples.

Both methods use the same two reviews. Keep the class fixed at **positive**, even if the winning class changes. After the LIME comparison, add a cell.

```python
print("Classifier change in SHAP example", round(100 * (edited_score - original_score), 2))
print("Classifier change in LIME example", round(100 * (lime_edited_score - lime_original_score), 2))
```

These two changes should match to rounding because both use the same classifier. The explanation weights can differ. Compare the words each method highlights and whether they push the positive score up or down. LIME’s own estimate may differ from the classifier’s probability.

For another trial, change only `edited_review`, for example by replacing *dull* with *surprising* in the original review. Rerun the cell that defines the edited review and the final LIME comparison cell. Then rerun your two-line check.

<details>
<summary>Optional · Check how much an explanation depends on the method</summary>

The later cells explore removal of words and small wording changes. Deleting a word can also change grammar and context. [Integrated gradients](https://arxiv.org/abs/1703.01365) takes a different approach. It gradually moves from masked embeddings to the original ones and accumulates how sensitive the prediction is along the way. Changing that starting point can change the attribution. This extension uses its own review pairs.

</details>

**What you’ve learned.** You can now trace a prediction from text to vectors, test a small edit and distinguish the measured change in the model’s score from an estimate of which words explain it.

**Optional self-check** · [Module 7 quiz and feedback](https://docs.google.com/forms/d/e/1FAIpQLScREQBFf9hE1y-z4dhY0aWoL2zvlwkSR0HXp5IwodVzDuLOcA/viewform).

## Explore model interpretability

Continue with [Advanced GenAI · Model Interpretability](advanced/model-diffing/MODEL_INTERPRETABILITY.md) to inspect the model’s internal features. You’ll compare predictions, find patterns in activations and test an explanation on fresh inputs. Work through nine independent Google Colab notebooks and finish with your own experiment, report and presentation.
