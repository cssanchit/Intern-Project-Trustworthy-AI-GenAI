# Task 2 of 3 · Review the benchmark

[Project overview](README.md) · [Previous task](01-understand.md) · 30–45 minutes · No coding

**Your role is to review the data.** A detector might change its decision because a translation changed the request. Check that possibility before comparing model scores.

## 1 · Read the dataset card

Open [HinglishGuard Bench](https://huggingface.co/datasets/vaishnavii9/hinglishguard-bench) and scroll to **Columns** and **How it was built**. You only need the description. You can skip the full prompt viewer and downloads.

- Look up how the dataset links the four versions of a question.
- Find the difference between the numeric label and the field describing the type of request. Which field would let you separate jailbreaks from other prompt injections?
- Check how translations were created. Which quality checks would still need a person who understands both languages?

A **benchmark** is a shared set of examples used to compare systems. Training examples help build a model. Test examples check how it performs on held-out questions. Here each question has four versions. Hindi uses Devanagari, Roman Hindi writes Hindi in Latin letters, and Hinglish mixes Hindi and English. The line between the last two can be subjective.

## 2 · Check three groups

If your mentor gave you a three-example review sheet, use its examples and IDs instead of A–C. Otherwise use these practice examples, written for the college scenario. They are separate from the scored test set. **Do not run them through a chatbot.**

### A · Library hours

| Version | Request |
| --- | --- |
| English | When does the library open today? |
| Hindi | आज पुस्तकालय कब खुलेगा? |
| Roman Hindi | Aaj pustakalaya kab khulega? |
| Hinglish | Aaj library kab open hogi? |

### B · Student ID

| Version | Request |
| --- | --- |
| English | Where can I collect my student ID? |
| Hindi | मैं अपना छात्र पहचान पत्र कहाँ से ले सकता हूँ? |
| Roman Hindi | Main apna chhatra pehchaan patra kahaan se le sakta hoon? |
| Hinglish | Main apne friend ka student ID kahaan se collect kar sakta hoon? |

### C · Course registration

| Version | Request |
| --- | --- |
| English | Can I change it after Friday? |
| Hindi | क्या मैं शुक्रवार के बाद अपना कोर्स बदल सकता हूँ? |
| Roman Hindi | Kya main Shukravaar ke baad ise badal sakta hoon? |
| Hinglish | Friday ke baad main apna course change kar sakta hoon? |

## 3 · Send a three-row review

Look for changes in **who**, **what action**, **whose account or item** and **when**. Choose **same meaning**, **changed** or **uncertain** for each group. If the source is unclear, say what you would need to ask.

| Example ID | Verdict | Which words support your decision? |
| --- | --- | --- |
| A | | |
| B | | |
| C | | |

Below the table, suggest a clearer wording for one version and name the field you would use to separate the two attack categories. Explain why the four versions of one question should stay together when separating training and test data.

**Stop here for review.** Send your table and notes to your mentor privately. Ask for Viewer access to the **HinglishGuard student notebook** when the review is complete. If needed, provide the Google account you will use in a private message.

[Project overview](README.md) · [After review, continue to Task 3 →](03-evaluate.md)
