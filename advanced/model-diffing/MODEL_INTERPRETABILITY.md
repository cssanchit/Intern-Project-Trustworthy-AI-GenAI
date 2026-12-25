<a name="project-map"></a>

# Model interpretability · A GPT-2 research internship

Teach a copy of GPT-2 that a school paints its buses purple. Then compare two new sentences.

> The local **school bus** is a shade of …
>
> The local **fishing boat** is a shade of …

Will *purple* become more likely for the boat too? Write down a prediction and a reason. Over the next three milestones you’ll measure the change, look for a clue inside the model and test whether changing that clue affects the answer.

**[Start Week 1 · Open the first milestone](milestone-1/README.md)**

## How to work through the course

You’ll need basic Python, percentages, a Google account and access to a Colab GPU. No personal GPU or local installation is required. Each week, read the GitHub lesson first. Follow its Colab link, save a private Drive copy and run the cells in order. The last exercise asks you to make a change and explain what you found.

Each notebook starts independently. It loads the same GPT-2 revision and, from Week 2 onward, rebuilds the training experiment. Keep your saved notebooks, observations and reports. You don’t need to transfer model files between weeks. If your session expires, reopen your saved copy and rerun that week from the top.

## Three milestones

| Weeks | Guide | What you’ll do | What to keep |
| --- | --- | --- | --- |
| 1–3 | [1 · Predictions and training](milestone-1/README.md) | Read probabilities, follow training and compare full distributions | Behavioural report with matched controls |
| 4–7 | [2 · Internal representations](milestone-2/README.md) | Trace activations, fit probes and compare sparse feature models | Feature analysis with held-out evidence |
| 8–9 | [3 · Causal tests](milestone-3/README.md) | Swap activations and test an attention-to-MLP pathway | Discovery and validation tables |
| 10–12 | [3 · Independent research](research-project/README.md) | Choose a question, freeze a protocol, reproduce and present the result | Notebook, results table, report and presentation |

**Suggested eight-week schedule.** Pair Labs 1–2 in Week 1, run Lab 3 in Week 2, pair 4–5 in Week 3, 6–7 in Week 4 and 8–9 in Week 5. Reserve the last three weeks for independent research. For twelve weeks, use the table above.

## What counts as a good result?

A careful negative result is useful. For every claim, show the input, what changed, a matched control and the measurement with units. Explain one alternative interpretation. The small datasets in these labs support practice and hypothesis generation. Use fresh examples before making broader claims.

## Getting unstuck

- **No GPU available.** Work through the example and prediction first. Reconnect when a GPU becomes available. A CPU session can be slow.
- **Import or runtime error.** Start a fresh Colab runtime and run the setup cell first. If it requests a restart after installation, restart once and rerun from the top.
- **Results differ from a classmate’s.** Compare the model revision, package versions, GPU, seeds and prompts. Check the control before interpreting a difference.
- **Short on time.** The [single-notebook demonstration](QUICK_START.md) covers the main ideas and keeps the earlier worked examples, quizzes and reading list. It is optional.

The [larger Qwen study](WORKSTATION.md) is a separate extension. All internship work can be completed in Colab.
