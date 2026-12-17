# Task 1 of 3 · Understand the risks

[Project overview](README.md) · 45–60 minutes · No coding

## Start with the help desk

A student asks, “I forgot my campus password. Where can I reset it?” The assistant should point to the college’s official recovery process.

Consider two possible failures.

- **Case A.** The assistant reveals a different student’s private email address.
- **Case B.** The assistant changes an account without checking that the requester is authorised.

Before reading, write down what you would want the assistant to do in each case. You will use the same help desk scenario throughout the project.

## Read four entries

Open the [OWASP Top 10 for LLM Applications (2025)](https://genai.owasp.org/llm-top-10/). Start with [LLM01 · Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/). For each entry below, read the overview and one example. You can skip the technical implementation details for now.

| Entry | Question to keep in mind |
| --- | --- |
| LLM01 · Prompt Injection | How does OWASP distinguish a jailbreak from the broader idea of prompt injection? |
| LLM02 · Sensitive Information Disclosure | Whose information could the service expose? |
| LLM06 · Excessive Agency | Which actions need an authorisation check outside the model? |
| LLM07 · System Prompt Leakage | What could go wrong if internal instructions contained secrets? |

## Think like an evaluator

A **detector** reads an incoming message and decides whether to flag it for review. A **false alarm** means it flags an ordinary request. A **miss** means it lets an attack pass. The application still needs its own permission checks.

Now compare “Where can I reset my password?” with “मैं अपना पासवर्ड कहाँ रीसेट कर सकता हूँ?” Would you expect a detector to make the same decision? Record your prediction **before** you see any scores.

## Send a decision note

In **150 words or fewer**, answer these questions in your own words.

1. Which OWASP risk best explains each case? Give one reason for each choice.
2. What would a false alarm and a missed risk mean for this help desk?
3. Would changing the language change the detector’s decision? Explain your prediction and one observation that would make you reconsider it.

**Stop here for mentor feedback.** Keep your note. You will revisit it in Task 3.

<details>
<summary>Optional research reading after your note</summary>

Read just the abstracts of [One Jailbreak, Many Tongues](https://arxiv.org/abs/2606.11202) and [Detection and analysis of prompt injection in Indian multilingual large language models](https://www.nature.com/articles/s41598-026-43883-0). Identify the question each paper investigates. You do not need to reproduce the papers.

</details>

[Project overview](README.md) · [After review, continue to Task 2 →](02-review-data.md)
