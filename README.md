# GenAI Basics

A spam filter can score 90% accuracy and miss every spam message. Start by working out why, then follow a sentence from tokenization to a prediction you can test.

[**Start the step-by-step guide →**](ASSIGNMENTS.md)

**Explore at your own pace.** Each module starts with an example, gives you something to try and helps you interpret the result. The short Python examples run locally or in Colab. The workshop notebooks let you go further. Exercises and quizzes are optional, with nothing to submit.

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

After Module 7, explore how a model learns that a school paints its buses purple. Test whether it also suggests purple for a fishing boat. Follow the same example through predictions, internal patterns and controlled experiments with GPT-2 in Colab. Complete nine Colab labs over three milestones, then design and present an independent study.

[**Start the three milestones →**](advanced/model-diffing/MODEL_INTERPRETABILITY.md)
