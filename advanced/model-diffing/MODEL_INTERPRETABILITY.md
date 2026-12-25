<a name="project-map"></a>

# Model interpretability · A GPT-2 research internship

Teach a copy of GPT-2 that a school paints its buses purple. Then compare two new sentences.

> The local **school bus** is a shade of …
>
> The local **fishing boat** is a shade of …

Will *purple* become more likely for the boat too? Write down a prediction and a reason. Over the next three milestones you’ll measure the change, look for a clue inside the model and test whether changing that clue affects the answer.

**[Start Milestone 1 · Predictions and training](milestone-1/README.md)**

## How to work through the course

You’ll need basic Python, percentages, a Google account and access to a Colab GPU. No personal GPU or local installation is required. For each lab, read the GitHub lesson first. Follow its Colab link, save a private Drive copy and run the cells in order. The last exercise asks you to make a change and explain what you found.

Each notebook starts independently. It loads the same GPT-2 revision and, from Lab 2 onward, rebuilds the training experiment. Keep your saved notebooks, observations and reports. You don’t need to transfer model files between labs. If your session expires, reopen your saved copy and rerun that notebook from the top.

## Three milestones

| Milestone | Guide | What you’ll do | What to keep |
| --- | --- | --- | --- |
| 1 | [Predictions and training](milestone-1/README.md) | Read probabilities, follow training and compare full distributions | Behavioural report with matched controls |
| 2 | [Internal representations](milestone-2/README.md) | Trace activations, fit probes and compare sparse feature models | Feature analysis with held-out evidence |
| 3 | [Causal tests](milestone-3/README.md) and [independent research](research-project/README.md) | Test a pathway, design a controlled study and reproduce the result | Validation tables, notebook, report and presentation |

**Work at your own pace.** Move on when you can explain the result, show your control and describe one limitation. Use the checkpoint at the end of each milestone to decide what to revisit.

## What counts as a good result?

A careful negative result is useful. For every claim, show the input, what changed, a matched control and the measurement with units. Explain one alternative interpretation. The small datasets in these labs support practice and hypothesis generation. Use fresh examples before making broader claims.

## Getting unstuck

- **No GPU available.** Work through the example and prediction first. Reconnect when a GPU becomes available. A CPU session can be slow.
- **Import or runtime error.** Start a fresh Colab runtime and run the setup cell first. If it requests a restart after installation, restart once and rerun from the top.
- **Results differ from a classmate’s.** Compare the model revision, package versions, GPU, seeds and prompts. Check the control before interpreting a difference.
- **Short on time.** The [single-notebook demonstration](QUICK_START.md) covers the main ideas and keeps the earlier worked examples, quizzes and reading list. It is optional.

The [larger Qwen study](WORKSTATION.md) is a separate extension. All internship work can be completed in Colab.
