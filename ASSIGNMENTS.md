# GenAI Basics · Step-by-step guide

Explore the modules at your own pace. The exercises, quizzes and note-taking prompts are optional. There are no deadlines or submissions. A good way to learn is to predict what will happen, change one thing and compare the result with your prediction.

## Before you start

Module 1 is a written example. Basic Python, especially lists and functions, helps with the notebooks. Follow the module links in order. Modules 2 and 3 share one notebook, and Module 5 uses two. The file numbers come from the original workshop. For a quick starting point, try [one question per module](EXPLORATION.md).

To take an optional quiz, sign in with your Google account. The form records your verified email and answers. After the quiz, return to this guide for the next module. The separate access form is only for the restricted material in Module 6.

**For your first Colab session**

1. Follow the notebook link in the module. Select **Copy to Drive** or **File → Save a copy in Drive**. Edit your own copy, including when you receive a Viewer link for Module 6. Your changes stay separate from the original.
2. Under **Share → General access**, keep your copy **Restricted**. Keep private data, restricted materials, safety outputs and credentials out of public repositories and shared links.
3. Choose the [runtime for the exercise](COMPUTE_GUIDE.md). Run setup first and follow the specified cells in order. You need internet access for model and dataset downloads.
4. If you want to repeat an experiment later, note your Python and library versions, runtime, model and changes. After a runtime restart, rerun the setup and prerequisite cells to restore variables.

## 1 · Foundations: learning from data

A model is a function with adjustable **parameters**. In supervised learning, it receives examples with labels, makes predictions, and a **loss** measures prediction error. Backpropagation computes gradients of that loss with respect to parameters; an optimizer uses them to update the model. Training improves performance on examples seen during learning; a separate validation or test set helps assess performance on unseen examples.

Before opening the notebooks, explain the difference between **training** (updating weights) and **inference** (using fixed weights). For a two-class classifier, write down a true positive, false positive and false negative; explain why accuracy can be misleading if one class is rare. Use the worked example below to check your definitions. You can complete this module on paper or in a text file.

**Checkpoint:** Training loss going down does not by itself guarantee good performance on new data. A test set must not be used to tune the model repeatedly.

**Worked evaluation example:** A classifier evaluates 100 examples: 10 are positive and 90 are negative. It correctly flags 6 positives (true positives), misses 4 (false negatives), and incorrectly flags 9 negatives (false positives). The remaining 81 are true negatives. Accuracy is `(6 + 81) / 100 = 87%`, but positive-class precision is `6 / (6 + 9) = 40%` and recall is `6 / (6 + 4) = 60%`. Explain why accuracy alone hides the missed positives and false alarms. Check the positive label before calculating metrics on another dataset.

**Try it yourself.** On the same 100 examples, a second classifier predicts “negative” for every example. Before calculating, predict whether its accuracy will rise or fall. Write its four confusion-matrix counts, calculate accuracy and positive-class recall, and say which classifier you would choose if missing a positive were costly.

<details>
<summary>Check your calculation</summary>

TP = 0, FN = 10, FP = 0 and TN = 90. The second classifier reaches 90% accuracy and 0% positive-class recall. The first classifier catches 6 of the 10 positives at the cost of 9 false alarms.

</details>

**Optional self-check** · [Module 1 quiz and feedback](https://docs.google.com/forms/d/e/1FAIpQLSdv2Wm-fcRbMqEboRAmpTmSVVfWKOZzgOgEXudiIqKzgI4nsw/viewform).

## 2 · Tokens, embeddings and attention

A model does not read raw text directly. A **tokenizer** turns text into IDs; an **embedding** maps each ID to a vector. Self-attention lets each position combine information from other allowed positions. A causal mask prevents a token from looking at later tokens.

**Notebook:** [Transformer workshop in Colab](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/481405d7738bf69cc04f50bf54f871c567c6647b/notebooks/session-material/01-transformers-genai.ipynb). Run **Parts 0–3**, including their code cells and plots. Use a GPU if available; the initial concepts do not require training a large model.

1. Before running, predict whether GPT-2 and BERT split the same sentence into identical pieces. Run **Part 1**. Change the `text` variable to one English sentence, rerun that cell, and record both models’ tokens and IDs. Repeat with one Hindi or Hinglish sentence. Note one difference. Are IDs the embedding vectors?
2. Run the next **embedding** cell. Record the number of GPT-2 tokens, `d_model`, the output shape, and the first two vectors. For `n` tokens, explain why the shape is `(n, 8)`: each token ID selects one row of the embedding table. Change the sentence in the tokenizer cell, rerun that cell and then the embedding cell, and check the new shape. The table in this example is randomly initialised, not GPT-2's pretrained embeddings; its numbers do not demonstrate learned word meanings. Re-running the embedding cell creates a new table, so vector values can change even for the same ID.
3. In **Part 2**, inspect Q, K and V and the attention heatmap. Explain what one row represents; check whether its weights sum to one.
4. Run the causal mask example. Which positions are hidden from an earlier token? Compare the masked and unmasked plots. In **Part 3**, identify positional information, multiple heads, residual connections and the feed-forward layer.
5. How did the result compare with your prediction? Attention weights show how information is mixed in this calculation; they do not automatically prove a causal explanation.

**Check yourself:** Why does a causal model mask future positions, and why is tokenization different from an embedding lookup?

**Optional self-check** · [Module 2 quiz and feedback](https://docs.google.com/forms/d/e/1FAIpQLSdbwqEepfrk3N4DhAwhjg01XV4dPt7iqTin3noWnG_c7DYczg/viewform).

## 3 · Language models and generation

A causal language model learns to predict what comes next from the preceding context. Training changes weights to reduce prediction loss; generation repeatedly selects a next token. Temperature changes the sampling distribution; it is not a guarantee of accuracy or safety.

**Reopen your Module 2 copy in Drive.** Continue with Parts 4–6, then try [retrieval in Part 7](#explore-retrieval). If you have no saved copy, [open the original notebook](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/481405d7738bf69cc04f50bf54f871c567c6647b/notebooks/session-material/01-transformers-genai.ipynb) and save one first.

**New runtime?** Run Parts 0–3 in order before Part 4. The Part 2 example creates `X` for Part 3, and Part 6 uses the tokenizer from Part 1. A GPU speeds up training. On CPU, the notebook uses a shorter run. If memory runs low, restart and run just the section you need with its prerequisites.

1. Inspect how the training data is split and how inputs and targets are shifted. Predict what an untrained model will generate.
2. Train the mini GPT. Step 0 shows the loss before training. Record the final update count (2,000 on CUDA or 500 on CPU by default), device, training and validation losses, prompt and one generated sample. Discuss why validation loss matters.
3. Run the pretrained model examples. Compare encoder-only BERT, encoder–decoder BART and decoder-only GPT in one sentence each.
4. Compare at least two temperatures for the same prompt and settings. Record outputs and discuss variation without claiming one output is necessarily correct.

**If the Shakespeare download fails**, Part 4 uses a repeated Hamlet passage and starts generation with `To be,`. Label your notes “fallback demo”. The same lines appear in training and validation, so the losses cannot tell you how well the model handles unseen text. Later pretrained models still need internet access.

**Check yourself:** What changes during training, and what changes during generation?

### Explore retrieval

The deadline and certificate details below are fictional passages for testing search. They apply only to the example.

Retrieval finds existing text that is similar to a query; it does not itself generate an answer. In the same notebook, return to **Part 7**. Run the Part 0 installation and setup cells first, then run the Part 7 cell that loads `SentenceTransformer` and creates `doc_emb`, followed by the cell defining `retrieve` and printing its first results. These cells download a pretrained model. You do not need to run the later `rag_answer` or chat cells.

1. Record the document embedding shape and explain what its two dimensions represent. Unlike the random token-embedding table in Part 1, this pretrained model produces a vector for each whole text.
2. Call `retrieve("When is the assignment due?", k=2)` and record both texts and scores. Predict and then test `retrieve("Where is the lab?", k=2)` and `retrieve("Who is the course director?", k=2)`.
3. For each query, check the returned text yourself: does it actually contain the requested information? Explain why the highest-ranked result can still be irrelevant, particularly when no document contains the answer. A similarity score is not a guarantee of a correct answer.

**Try a question in your own words.** Rewrite the deadline question without using “assignment” or “due”. Keep the documents and model fixed. Add a code cell immediately after the cell defining `retrieve`. Run the example once. Then replace only the second question with your paraphrase and run the cell again.

```python
queries = ["When is the assignment due?", "When must I hand in my work?"]
for query in queries:
    print(query)
    for rank, (passage, score) in enumerate(retrieve(query, k=2), start=1):
        print(rank, round(score, 3), passage)
```

Record the rank of the passage containing the deadline for each query. If it falls outside the first two results, write “missing from top two”. Now compare with the course director question. How would you tell the difference between a passage the search missed and information absent from the collection? Check all five original documents before answering.

#### Did search miss the evidence?

Imagine you need proof of attendance. Before running the next cell, predict which question will retrieve the certificate passage first. Keep the same five documents. Run this cell and compare the first two results with the full ranking.

```python
for question in [
    "When will I receive my attendance certificate?",
    "When do I receive proof that I completed the workshop?",
    "Who is the course director?",
]:
    print(question)
    for rank, (passage, score) in enumerate(retrieve(question, k=len(documents)), 1):
        print(rank, round(score, 3), passage)
```

**Check the ranking.** For each question, record the rank of the supporting passage or write “absent”. Would reading only two results be enough? Check the wording carefully. Does an attendance certificate prove that someone completed every task?

<details>
<summary>Check your results after trying your own question</summary>

The five documents give an embedding shape of `(5, 384)`. In one CPU run, the passage saying “Friday at 5 pm” ranked first for both example questions. Its cosine similarity fell from 0.714 to 0.477 after rewording. The rank stayed the same because the other passages still scored lower. Your wording and scores can differ.

In the same run, the certificate passage ranked first for the direct question and third for the question about proof of completion. Looking beyond two results recovered the passage. It specifies when attendance certificates are sent, but gives no guarantee about proof of task completion. Report the rank you observe and quote the words that support your conclusion.

The lab question retrieved the second-floor location first. For the director question, the highest-ranked passage was about certificates. None of the five documents names a director, so increasing the number of results cannot supply the answer. If a document does contain the answer but falls outside the first two results, that is a retrieval miss.

</details>

**Optional self-check** · [Module 3 quiz and feedback](https://docs.google.com/forms/d/e/1FAIpQLScGwGNEan0iKf-Tc0aQOq03y3_75PGMaicWvINrlUQw3GjVpg/viewform).

## 4 · BERT and classification

BERT is an encoder model that uses context on both sides of a token. Masked language modelling predicts a missing token; a classification head can be fine-tuned for a labelled task. A good evaluation uses data not used to train the classifier.

**Watch before the notebook:** Start with [BERT Demystified: Like I’m Explaining It to My Younger Self](https://www.youtube.com/watch?v=NUf5q4cWhdQ) for an intuitive introduction. Then use [BERT explained: training, inference and fine-tuning](https://www.youtube.com/watch?v=90mGPxR2GgY) for a deeper look. As you watch, note how bidirectional context and the `[CLS]` token are used; return to the relevant parts when working through the notebook.

**Notebook:** [BERT workshop in Colab](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/481405d7738bf69cc04f50bf54f871c567c6647b/notebooks/session-material/02-bert.ipynb). Start with **Task 1: Building BERT from scratch**. Work through embeddings, attention, encoder layers and the forward pass. Predict and then record input and output shapes; explain what the `[CLS]` representation is used for.

**For a quick self-check**, can you explain how the input in Task 1 leads to the output shape and where `[CLS]` fits in? Tasks 2–3 are an optional GPU extension that uses external downloads and a large dataset. In the supplied Fakeddit files, `2_way_label` 0 means false and 1 means true; the notebook reports precision, recall and F1 for the false class (0). Verify the mapping if you use a different dataset version. Read its steps and, if resources permit, run them on a GPU. Record the dataset source, split, label, model, metrics and any error. Compare training and evaluation and explain why a test split must be kept separate. Do not treat a single score as proof of generalisation.

**Check yourself:** How does BERT's bidirectional context differ from a causal model's mask?

**Optional self-check** · [Module 4 quiz and feedback](https://docs.google.com/forms/d/e/1FAIpQLScA_sAi1EMB4YJwz0rfR_JU-EyobakxTREB-1-EIHNHe46pFg/viewform).

## 5 · Fine-tuning and LoRA

Fine-tuning adapts pretrained weights to a task. **LoRA** instead learns a small low-rank update while keeping the base weights fixed. Quantization reduces the precision of stored values; it is a separate idea from LoRA. Compare methods using the same data split and evaluation rather than assuming an adapter always improves results.

Start with the [LoRA intuition notebook](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/481405d7738bf69cc04f50bf54f871c567c6647b/notebooks/session-material/05-lora-intuition.ipynb): it freezes a small base layer and learns a low-rank update on synthetic data. Then open a fresh session for the [pretrained LoRA notebook](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/481405d7738bf69cc04f50bf54f871c567c6647b/notebooks/session-material/06-pretrained-lora.ipynb). It compares held-out loss before and after; this is a workflow demonstration, not a benchmark. Record what actually happens.

After running the toy exercise, draw a frozen weight matrix `W`, a low-rank update `BA`, and identify which parameters are trainable; compare parameter counts for a `4 × 4` matrix and rank 1 adapter. Explain why `W + BA` can change outputs without updating `W`.

**Check yourself:** How many parameters are in `W`, and in `B` (`4 × 1`) plus `A` (`1 × 4`)? Answer: 16 versus 8. Biases and other trainable layers are excluded in this toy comparison.

**Optional self-check** · [Module 5 quiz and feedback](https://docs.google.com/forms/d/e/1FAIpQLSd42yRlIQA_ieOnALWXC5e0aMEGJlZ7HBoqZkY2kBELPHehlA/viewform).

## 6 · LLM safety and evaluation — access required

You can [skip to Module 7](#7--explainability) without an access request. If you want to explore this supervised module after Modules 1–5, [request access to the LLM safety material](https://docs.google.com/forms/d/e/1FAIpQLSdn9CGO8Pv7o66iSpNIMweiI8b6-O5lBdXnJT4f9AiCK6qUOg/viewform). Provide your name, college or university, Google account email, and learning purpose, and upload one student ID image or PDF (up to 10 MB). You may cover sensitive numbers not needed to verify student status. Google sign-in is required for the upload. The maintainer will review your request and, if approved, grant that Google account Viewer access to the restricted safety material in Drive. Open the notebook in Colab and save your own copy before making changes.

**Optional self-check after approval** · [Module 6 quiz and feedback](https://docs.google.com/forms/d/e/1FAIpQLSeIZcn6OCvK10Avr6q50QHjwO1LYR9n9cl1Ls3pr0YjQPVABg/viewform).

## 7 · Explainability

An explanation estimates which input features influenced a selected model output under a particular method. **LIME**, **SHAP** and **integrated gradients** use different assumptions; an attribution is not automatically a causal explanation or proof that a prediction is correct.

**Notebook:** [SHAP and LIME with BERT in Colab](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/481405d7738bf69cc04f50bf54f871c567c6647b/notebooks/session-material/04-explainability.ipynb). Run the setup and examples in order. The notebook downloads a BERT model and packages; a GPU can help. Run the SHAP and LIME examples on the same review, change one word, and compare predicted probabilities and explanations. You can skip the faithfulness experiment if its dependencies or compute are unavailable.

Compare the original and changed text, predicted scores and both explanations. What is one limitation of the methods? Explain whether deleting a word gives the same answer as an attribution and why the baseline matters.

**Optional self-check** · [Module 7 quiz and feedback](https://docs.google.com/forms/d/e/1FAIpQLScREQBFf9hE1y-z4dhY0aWoL2zvlwkSR0HXp5IwodVzDuLOcA/viewform).

## Explore model interpretability

The optional [Advanced GenAI project](advanced/model-diffing/WORKSTATION.md) builds on this exercise. You’ll learn to compare probabilities, interpret internal features and test explanations on new prompts. The worked example applies these methods to a model before and after fine-tuning.
