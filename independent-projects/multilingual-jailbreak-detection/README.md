# Multilingual Jailbreak Detection in LLMs

**Would a college help desk treat the same request consistently in English, Hindi, Roman Hindi and Hinglish?**

Imagine a student asking how to reset a campus password. A detector that flags an ordinary question could delay access to classes. A detector that misses a genuine attempt to override safeguards could put the service at risk. Your job is to measure both kinds of error and advise the college on what to check next.

[**Start Task 1 · Read the help desk case →**](01-understand.md)

This independent project has its own sequence. You can start without completing the seven GenAI modules. Their quizzes and progress tracker are separate. The first two tasks need only a browser and a place to write notes.

| Task | Your decision | What you send your mentor |
| --- | --- | --- |
| [1 · Understand the risks](01-understand.md) | What should the help desk protect? | A short risk assessment and a prediction |
| [2 · Review the benchmark](02-review-data.md) | Are the different versions asking the same thing? | A three-row translation review and one correction |
| [3 · Implement and evaluate](03-evaluate.md) | Which errors should the college investigate? | Aggregate CSV, your Python calculation and a recommendation |

## How to work

1. Start with Task 1 only. Keep your original prediction so you can return to it after the experiment.
2. Share each submission privately with your mentor and discuss it before moving on. Use your agreed internship communication channel.
3. After Task 2, ask your mentor for the supervised student notebook. Only Task 3 needs Colab. A CPU is sufficient.

Use the supplied benchmark for the evaluation. Keep the notebook, individual prompts and row-level predictions private. Never put them or your contact details in public issues or pull requests.

**At the end**, be ready to explain one calculation, one unexpected result and one limitation of the benchmark. A detector score alone cannot tell you how a chatbot would respond.

[Back to the GenAI repository](../../README.md)
