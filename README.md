# GenAI Basics

How can a classifier score 90% and still miss every positive case? Start with this question on paper, then use Colab to explore how language models learn, generate text and make mistakes.

[**Start the step-by-step guide →**](ASSIGNMENTS.md)

**Explore at your own pace.** Start with Module 1 if you’re new to the topic. The exercises and quizzes are optional. Your notes and results are for your own use. There’s nothing to submit.

For ideas on what to try, see [one question per module](EXPLORATION.md).

- **Colab** — For each notebook, select **File → Save a copy in Drive** and work only in your copy. Leave the original unchanged.
- **Confidentiality** — Keep your Drive copies **Restricted**. Do not publish restricted materials, private data, safety outputs or credentials.

## What you’ll learn

1. **ML foundations** — Compare two classifiers and decide when accuracy can be misleading.
2. **Tokens, embeddings and attention** — Change a sentence and inspect its tokens, vectors and attention patterns.
3. **Generation and retrieval** — Train a small language model, compare samples and check whether a search finds the evidence you need.
4. **BERT and classification** — Trace a sentence through BERT and interpret the output shape.
5. **Fine-tuning and LoRA** — Check which weights change and compare performance on held-out examples.
6. **LLM safety** — Evaluate model behaviour in a supervised exercise that requires approval.
7. **Explainability** — Edit one word and see how the prediction and its explanation change.

Only Module 6 requires approval. If you’d like to explore it after Module 5, use the access form in the guide. You can go straight to Module 7 at any time.

## Optional public safety project

[**Evaluating Multilingual Jailbreak Detection in LLMs**](independent-projects/multilingual-jailbreak-detection/README.md)

You can explore this project independently of Module 6. It uses public data and requires no access request.

Build a Python tool to check whether a safety detector flags the same jailbreak attempt in English, Hindi, Roman Hindi and Hinglish. Show where its decisions differ, even when overall detection rates match.

For a computer vision project, see [Trustworthy AI for Face Verification](https://github.com/cssanchit/Intern-Project-Trustworthy-AI-Face-Verification).

<a name="what-changes-inside-a-model-after-fine-tuning"></a>

## Advanced GenAI · Model Interpretability

In Module 7, you study how changing a word affects a prediction. Continue by learning to read output probabilities, find patterns inside a model and test an explanation on fresh examples. You’ll apply these methods to two versions of Qwen3.5-4B.

[**Start the three milestones →**](advanced/model-diffing/WORKSTATION.md)
