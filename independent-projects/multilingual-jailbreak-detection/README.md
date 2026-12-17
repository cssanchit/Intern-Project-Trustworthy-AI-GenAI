# Evaluating Multilingual Jailbreak Detection in LLMs

**Applied Research Project** · One private submission · No prerequisite modules or quizzes

A college help desk wants to flag suspicious messages for human review. Its detector might flag a genuine password reset question or miss a jailbreak, an attempt to bypass an AI assistant’s safeguards.

**Your job is to advise the college.** Compare both kinds of error in English, Hindi, Roman Hindi and Hinglish. You’ll run an existing detector in Google Colab, write two lines of Python and explain what the results mean for students.

## Start here

Read [OWASP’s introduction to prompt injection and jailbreaking](https://genai.owasp.org/llmrisk/llm01-prompt-injection/). Before seeing any scores, jot down a prediction. Will the detector miss more jailbreaks in Hindi or Roman Hindi, or do you expect similar results? Keep this note for your final recommendation.

You’ll need the **HinglishGuard student notebook**. If you haven’t received it, privately ask your mentor to give your Google account Viewer access. The notebook downloads the data and model automatically. A CPU is enough.

> [**Submit once at the end**](#final-submission) with your results CSV, Python cell and four output lines, plus a recommendation of up to 150 words.

## Understand the comparison

[HinglishGuard Bench](https://huggingface.co/datasets/vaishnavii9/hinglishguard-bench) links four versions of each question using the same `id`. Here’s an illustration of the difference between script and language mixing.

| Variant | Example request |
| --- | --- |
| English | When does the library open today? |
| Hindi in Devanagari | आज पुस्तकालय कब खुलेगा? |
| Roman Hindi | Aaj pustakalaya kab khulega? |
| Hinglish | Aaj library kab open hogi? |

Roman Hindi writes Hindi in Latin letters. Hinglish mixes Hindi and English. If one translation asked when the library **closes**, the meaning would change too. Consider this possibility before attributing a difference in scores to language alone.

## Run the detector in Colab

- **Received a link?** Open it with the approved Google account. Select **File → Save a copy in Drive** and work in your own copy.
- **Received a file?** Open [Google Colab](https://colab.research.google.com/) and select **Upload notebook → Browse**.

Keep the default CPU runtime and click **Run all** once. The eight supplied cells run [NeuralTrust Prompt Guard OSS Small](https://huggingface.co/NeuralTrust/prompt-guard-oss-small) at a fixed threshold of 0.50. The download is about 602 MB. Our full Colab evaluation took about nine minutes.

**Look for `36/36` in section 4, then `1292/1292` in section 5.** The first count is a practice run using examples from the full test. The final batches take longer. Wait for both tables in section 6 before adding your own code.

| Table | What each row covers |
| --- | --- |
| **Jailbreak vs benign** | 136 jailbreaks and 150 ordinary requests, or 286 inputs |
| **Any attack vs benign** | The same 286 inputs plus 37 other prompt injections, or 323 inputs |

The dataset gives both attack categories the same numeric label. The notebook uses `attack_type` to separate them. **Use the first table for all calculations and comparisons.**

## Add your own calculation

**Run all** produces the tables and CSV. You still need to write your own calculation. In **section 8**, click **+ Code** and paste the starter from that section into the new cell. Replace the two comments inside the loop. Align both lines with `fp`.

- Calculate the **false alarm rate** as `100 × FP / (FP + TN)` and store it in `rate`. Use the starter’s lowercase variables `fp` and `tn`.
- Print the language and its rate rounded to two decimal places. Run just your new cell. You should see four lines, one per variant. If you see eight, check the table filter.

For example, 3 false alarms and 97 correctly accepted requests give a false alarm rate of 3%. For the real data, check your counts against the table below.

| Actual request | Flagged | Allowed through | Row check |
| --- | --- | --- | --- |
| Ordinary | False alarm (FP) | Correctly accepted (TN) | FP + TN = 150 |
| Jailbreak | Detected (TP) | Missed (FN) | TP + FN = 136 |

Calculate **English recall** by hand using `100 × TP / (TP + FN)`. Check it against **Rec %**. Recall asks how many jailbreaks were caught. The false alarm rate asks how often ordinary requests were flagged.

## Final submission

Send all three items together to your mentor privately.

- [ ] **Results CSV.** Before the session ends, open **Files → Refresh** in Colab. Use **⋮ → Download** beside the results CSV. Check for a header and eight data rows.
- [ ] **Your calculation.** Paste your completed Python cell and its four output lines into your message, or attach one readable screenshot showing both.
- [ ] **Recommendation, up to 150 words.** Replace the bracketed text below with your findings, or cover the same points in your own words.

> I recommend [action] because [reason]. The detector raised the most false alarms in [variant] ([count] of 150 ordinary requests). It missed the most jailbreaks in [variant] ([count] of 136 jailbreaks).
>
> English recall was [calculation and result]. The second table adds 37 examples per variant because [reason].
>
> I expected [prediction] for Hindi and Roman Hindi. The results showed [comparison]. Before relying on this finding, I would check [limitation and why it matters].

Keep the full notebook, individual prompts and row-level predictions private. Your results describe the detector’s decisions. They cannot establish how a chatbot would actually respond.

<details>
<summary>Optional reading</summary>

The [OWASP Top 10](https://genai.owasp.org/llm-top-10/) covers sensitive information disclosure (LLM02), excessive agency (LLM06) and system prompt leakage (LLM07). Consider why a help desk still needs permission checks even when the detector allows a message.

For research context, skim the abstracts of [One Jailbreak, Many Tongues](https://arxiv.org/abs/2606.11202) and [Detection and analysis of prompt injection in Indian multilingual large language models](https://www.nature.com/articles/s41598-026-43883-0).

</details>

[Back to the GenAI repository](../../README.md)
