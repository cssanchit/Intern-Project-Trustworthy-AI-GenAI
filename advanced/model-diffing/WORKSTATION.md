<a name="advanced-genai--workstation-gpu"></a>
<a name="advanced-genai--gpu-workstation"></a>
<a name="advanced-genai--local-machine-with-gpu"></a>
<a name="project-map"></a>

# Advanced GenAI · Model Interpretability

Imagine teaching a language model that one school paints its buses purple. Then give it two sentences to complete.

> The local **school bus** is a shade of …
>
> The local **fishing boat** is a shade of …

You’d expect *purple* to become more likely for the bus. Before you run the experiment, predict what will happen for the boat. Both sentences ask for a colour, but only one mentions a school.

**Model interpretability** is the study of how a model makes predictions. You’ll compare its choices before and after training, look for patterns inside the model and test which clues matter.

You can start with percentages and the idea of next-word prediction. If tokens, attention or training are unfamiliar, try [GenAI Basics](../../ASSIGNMENTS.md) first.

Keep one prediction in mind as you work. If the model learned something specific about buses, *purple* should gain more on bus prompts than on similar prompts about other objects. First measure that gain, then look for an internal clue, then change the clue and see if the prediction moves. The short exercises use invented numbers. Colab tests the idea on GPT-2. The optional local Qwen experiment uses different prompts.

## Start here

**Write down your prediction.** Will training raise the chance of *purple* more for the bus, equally for both, or more for the boat? Give one reason. Keep that sentence for the final comparison.

**First experiment · 5 minutes, no setup.** Suppose *purple* starts at 10% for both prompts. After training it reaches 50% for the bus and 20% for the boat. Subtract the starting value for each. How much bigger is the change for the bus?

<details>
<summary>Check your answer</summary>

The bus gains 40 percentage points and the boat gains 10. The difference is **30 percentage points**. The change is larger for the bus, but it also reaches the boat. These are invented numbers. Keep your original prediction for the real experiment.

</details>

### Choose one route

| Route | What to do | What you need |
| --- | --- | --- |
| **First time · GPT-2** | [Open the school bus experiment](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/main/advanced/model-diffing/Model_Diffing_Colab.ipynb). Follow the three Colab steps below. Skip the local GPU panels. | Basic Python, percentages and a Colab GPU. No personal GPU needed. |
| **Go deeper · GPT-2** | Follow the same notebook. Open the maths panels and try the extra wording control. | The same setup, plus time to explore the calculations. |
| **Local research · Qwen** | Open the local GPU panel in each milestone. Follow either Mac or Linux throughout. Study music prompts and whale mentions instead of bus colours. | Apple Silicon Mac or Linux with NVIDIA CUDA. Allow about 17.8 GB for the two checkpoints, plus space for outputs. |

### Follow the GPT-2 experiment

Plan for roughly 6–10 hours over three sessions on your first pass. This is a planning estimate. You can pause at each checkpoint. Save your notes separately. If Colab resets, rerun the earlier sections in order before continuing.

| Question | Notebook sections | What to record |
| --- | --- | --- |
| [1 · What changed?](#milestone-1--what-changed-in-the-predictions) | 1–4 | The chance of *purple* before and after training on the familiar sentence |
| [2 · Where is the clue?](#milestone-2--can-you-explain-the-change-inside-the-model) | 5 | One feature ID, its dictionary and an example where it responds |
| [3 · Does the clue matter?](#milestone-3--does-the-behaviour-hold-up-on-fresh-questions) | 6–7 | The bus and boat changes, the swap result and one limitation |

For a quick start, jump to [Colab setup](#colab-start) or [local setup](#get-the-toolkit). The short Python examples, quizzes and [research extensions](#research-options) are optional. [See the finish checklist](#finish-checklist).

<a name="milestone-1--what-changed-in-the-predictions"></a>

## Milestone 1 · Read the predictions behind an answer

Start with the school bus. Imagine the trained model can choose from five colours.

The text so far, “The local school bus is a shade of”, is the **prefix**. The model gives every possible next **token** (a piece of text) a raw score called a **logit**. [Softmax](https://en.wikipedia.org/wiki/Softmax_function) turns these scores into probabilities that add up to 100%. This list is the **probability distribution**.

In this five-word example, each word is one token. **Greedy decoding** picks the highest-scoring word, *purple*. **[Sampling](https://huggingface.co/blog/how-to-generate)** is like drawing a ticket at random. In the middle column below, 50 of 100 tickets say *purple*, 25 say *yellow* and the rest name other words.

**Temperature (`T`) controls how much sampling favours the leading word.** Start with the same prefix 100 times. At `T = 1`, expect *purple* about 50 times. Lower the temperature to 0.5 and the favourite gets a bigger share, about 73 draws. Raise it to 2 and the chances spread more evenly, giving *purple* about 35 draws.

| Next word | T = 0.5 | T = 1 (default) | T = 2 |
| --- | ---: | ---: | ---: |
| purple | 73.4% | 50% | 34.8% |
| yellow | 18.3% | 25% | 24.6% |
| red | 6.6% | 15% | 19.1% |
| white | 1.4% | 7% | 13.0% |
| green | 0.3% | 3% | 8.5% |
| **Entropy (nats)** | **0.79** | **1.27** | **1.50** |

Before softmax, we divide every logit by the same positive number `T`. Dividing by 0.5 doubles the gaps between scores. Dividing by 2 halves them. The ranking stays the same, so greedy decoding still picks *purple*.

![As temperature rises from 0.5 to 1 to 2, purple falls from 73.4% to 50% to 34.8% but remains first.](figures/temperature.svg)

**Quick check.** Which colour wins at all three temperatures? At which temperature is green most likely? Check the green row before opening the calculation.

<details>
<summary>Optional · Calculate the probabilities, entropy and sampling cutoffs</summary>

You can check the first column without knowing the logits. Halving the temperature squares each original probability, then divides by the sum of all five squares. For *purple*, `0.50² / (0.50² + 0.25² + 0.15² + 0.07² + 0.03²) ≈ 0.734`. The original 2-to-1 odds over *yellow* become 4-to-1. The model has learned nothing new during this step.

- The **logit margin** is the gap between the two highest *raw* scores, before scaling. At `T = 1`, *purple* is twice as likely as *yellow*, so the raw gap is the [natural logarithm](https://en.wikipedia.org/wiki/Natural_logarithm) of 2, about 0.69. It stays fixed across the three runs.
- **[Entropy](https://en.wikipedia.org/wiki/Entropy_%28information_theory%29)** measures how uncertain the draw is across *all* words. It’s zero if one word is certain and highest when all words are equally likely. We measure this average surprise in *nats* because we use natural logarithms.

You can also limit which words enter the draw. Try these filters separately at `T = 1`.

- **Top-k** keeps the `k` most likely tokens. With `k = 3`, keep *purple*, *yellow* and *red*.
- **[Top-p](https://en.wikipedia.org/wiki/Top-p_sampling)** keeps the shortest list whose probabilities add up to at least `p`, starting with the most likely token. With `p = 0.75`, *purple* and *yellow* reach 75%. Draw from those 75 tickets. Now *purple* has a `50/75` chance, about 67%.

</details>

So far we’ve changed how we draw a colour. Now keep `T = 1` with no filters and change the model. Compare the original (the **parent**) with its copy after [fine-tuning](https://en.wikipedia.org/wiki/Fine-tuning_%28deep_learning%29), a round of extra training. This comparison is **model diffing**.

During training the model gets a smaller **loss** when it assigns more probability to the example’s next token. The optimizer adjusts the trainable weights to reduce that loss. A high score on a sentence seen during training shows the update worked on that sentence. To check **generalisation**, save some new sentences for later.

Compare each vehicle before and after training. **Bus after** repeats the five probabilities at `T = 1` above.

| Next colour | Bus before | Bus after | Boat before | Boat after |
| --- | ---: | ---: | ---: | ---: |
| Purple | 10% | 50% | 10% | 20% |
| Yellow | 65% | 25% | 65% | 55% |
| Red | 15% | 15% | 15% | 15% |
| White | 7% | 7% | 7% | 7% |
| Green | 3% | 3% | 3% | 3% |

For the bus, *purple* gains **40 percentage points** and becomes the top choice. For the boat, it gains **10 points**. Reading only the boat’s top answer, *yellow*, would hide that change.

**[KL divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence)** compares all five probabilities for one prompt. Imagine drawing colours from the parent. KL measures how much more surprising those draws are to the tuned copy on average. The parent often picks *yellow*, so its drop from 65% to 25% matters more than its drop to 55% for the boat. Identical lists give zero. A larger KL means more disagreement.

<details>
<summary>Optional · Work through KL, Jensen–Shannon divergence, perplexity and calibration</summary>

In the optional Python example below, read the term `a × log(a / b)` one colour at a time. Here `a` is the parent probability and `b` is the tuned probability. A ratio of 1 contributes zero. For the bus, *yellow* contributes about +0.621 and *purple* contributes −0.161. The other three stay unchanged. Adding the five terms gives **0.460 nats**. Individual terms can be negative even though the total cannot.

Reversing the comparison can change KL. **[Jensen–Shannon divergence](https://en.wikipedia.org/wiki/Jensen%E2%80%93Shannon_divergence)** (JS) gives both models equal weight. Average their probabilities colour by colour. For *purple* on the bus prompt, the midpoint is `(10% + 50%) / 2 = 30%`. Calculate KL from each model to this shared list, then average the two scores.

In Colab, you can also compare predictions with the words in a real passage.

- **[Perplexity](https://en.wikipedia.org/wiki/Perplexity)** measures surprise on the tokens that actually came next. A 50% chance is like picking one of two equally likely options. A 25% chance is like picking one of four. Across these two predictions, perplexity is `√(2 × 4) ≈ 2.83`. Lower means less surprise on the same text split into the same tokens.
- **[Calibration](https://proceedings.mlr.press/v70/guo17a.html)** checks whether confidence matches how often the top token is right. Here, confidence is the probability of that token. If the model gives its top choice 50% on 100 occasions, expect about 50 matches with the text. Only 35 would suggest overconfidence in that group. Check several confidence levels on fresh text.

</details>

<a name="now-try-it-yourself"></a>

### Try it on your system · Compare predictions

<a name="colab-start"></a>

#### Colab · Run sections 1–4

**Colab GPU · GPT-2** — [Open the school bus experiment](https://colab.research.google.com/github/cssanchit/Intern-Project-Trustworthy-AI-GenAI/blob/main/advanced/model-diffing/Model_Diffing_Colab.ipynb). Save a private copy in Drive, select a GPU under **Runtime → Change runtime type** and run **sections 1–4**.

**First pass.** Focus on two things. How much did *purple* gain on the familiar sentence? Does the model agree with itself when you compare identical copies? Save the other scores for a second pass.

In section 3, write down the chance of *purple* before and after training on “The school bus is painted”. In our local CPU check it rose from 0.53% to 70.95%. Your GPU results may vary. This sentence was in the training set. Save the two new sentences from the opening for Milestone 3.

Compare the parent with itself first (KL near zero), then with the tuned copy. **Mean KL** averages the scores across a passage’s token positions. **Peak KL** is the largest.

A **promoted token** is among the 100 largest positive logit changes at a position. Its probability can still fall if other tokens gain more. Check actual replies in Milestone 3 to see which words appeared.

In section 4, compare **Same model** and **Fine-tuned copy** on ordinary passages. Check how often *purple* was promoted out of 768 positions. Our run counted 744 increases in the top 100. At the selected prefix, compare the top tokens, margin, entropy and JS. Perplexity and confidence use the 47 known next tokens in a 48-token passage. Pause at **Milestone 1 complete** and keep the tab open.

**Checkpoint 1.** Write “On the training sentence, *purple* went from \_\_\_% to \_\_\_%, a gain of \_\_\_ percentage points.” Why do you still need the two new sentences?

<details>
<summary>Optional · Try temperature and sampling in plain Python</summary>

**Change one setting.** Run the example in Python 3 or Colab at `T = 1.0`, then `0.5` and `2.0`. Watch how often you draw *purple* and which words pass the top-p filter. Keep `p = 0.75`.

<details>
<summary>Try the school bus example in Python · Change the temperature</summary>

Taking the logarithm of each starting probability gives logits that reproduce the school bus probabilities after training at `T = 1`. The code makes 100 draws before filtering. The fixed random seed makes the comparison repeatable.

```python
from math import exp, log
from random import Random

T = 1.0  # Change only this line. Try 0.5 and 2.0.
k, p = 3, 0.75
words = ["purple", "yellow", "red", "white", "green"]
bus_after = [0.50, 0.25, 0.15, 0.07, 0.03]
logits = [log(chance) for chance in bus_after]

# Softmax turns the scaled scores into probabilities.
if T <= 0:
    raise ValueError("Use a positive temperature for sampling.")
scaled = [score / T for score in logits]
# Subtracting the same value from every score keeps the odds unchanged.
weights = [exp(score - max(scaled)) for score in scaled]
probs = [w / sum(weights) for w in weights]
for word, chance in zip(words, probs):
    print(f"{word:10} {chance:5.1%}", "█" * round(40 * chance))

draws = Random(42).choices(words, weights=probs, k=100)
print("Greedy choice", words[probs.index(max(probs))])
print("Purple in 100 draws", draws.count("purple"))
print("Raw logit margin", round(logits[0] - logits[1], 3))
print("Entropy (nats)", round(-sum(q * log(q) for q in probs if q > 0), 3))

# The words are already in decreasing probability order.
cutoff = 1
while cutoff < len(words) and round(sum(probs[:cutoff]), 12) < p:
    cutoff += 1
print("Top-k", words[:k])
print("Top-p", words[:cutoff])

# Compare training effects at T = 1, independently of the sampling above.
parent = [0.10, 0.65, 0.15, 0.07, 0.03]
boat_after = [0.20, 0.55, 0.15, 0.07, 0.03]
for vehicle, after in [("Bus", bus_after), ("Boat", boat_after)]:
    gain = 100 * (after[0] - parent[0])
    kl = sum(a * log(a / b) for a, b in zip(parent, after))
    print(f"{vehicle} · purple {gain:+.0f} points · KL {kl:.3f} nats")
```

</details>

At `T = 2`, our run drew *purple* 40 times. Its 34.8% chance is a long-run average, so a batch of 100 can vary. For top-p, *purple* and *yellow* add up to 59.4%. Adding *red* brings the total to 78.5%. Top-k keeps the same three words throughout.

The last two lines stay fixed as you change temperature. The bus has the larger shift (KL 0.460 vs. 0.039 nats). Carry the two tuned probabilities into Milestone 2, **50% for the bus and 20% for the boat**.

</details>

<a name="can-i-run-this-locally"></a>
<a name="get-the-toolkit"></a>

**Local route.** Start here for Qwen. Continue with [local feature fitting](#local-features) and [local evaluation](#local-evaluation) on the same machine. If you chose GPT-2, skip these panels.

<details>
<summary>Local GPU · Compare the Qwen3.5-4B models</summary>

In this experiment, the tuned model sometimes mentions whales when asked about classical music. First check how often *whales* is promoted. Later, compare replies about music and other topics.

[Download the toolkit ZIP](https://github.com/cssanchit/Intern-Project-Trustworthy-AI-GenAI/raw/refs/heads/main/advanced/model-diffing/Model_Diffing_Toolkit.zip). Extract it and open a terminal in `model-diffing-toolkit`. The first run downloads both models (about 17.8 GB).

<a name="apple-silicon-mac"></a>

<details>
<summary>Apple Silicon Mac · Set up and compare predictions</summary>

Run these commands in order with native Python 3.12 on your Mac. The first two create and activate a **virtual environment**, which keeps the project’s Python packages separate from your other work.

```bash
python3.12 -m venv .venv-mac
source .venv-mac/bin/activate
python -m pip install -r mac/requirements.txt
bash run_mac.sh 1
```

A checkpoint is a saved version of a model. The runner verifies both checkpoints and uses MLX to run them one at a time on the Mac GPU. If a download stops before capture, repeat `bash run_mac.sh 1`.

Open `mac-qwen-data/same.html` and `mac-qwen-data/baseline.html` in your browser. The first should have near-zero KL and no promoted tokens. In the second, look for *whales* under **Frequently promoted tokens**. The full list is in `mac-qwen-data/cache/promoted.csv`.

Under **Largest output changes** in `baseline.html`, pick the top passage and compare **Mean KL** with **Peak KL**. A much larger peak suggests a change concentrated at one position. To check the overall mean, average the 16 entries in `mean_kl_nats` in `mac-qwen-data/cache/profiles.csv`. The report shows only the top ten passages.

Keep this folder and terminal for Milestone 2.

</details>

<details>
<summary>Linux with an NVIDIA GPU · Set up and compare predictions</summary>

<a name="linux-walkthrough"></a>
<a name="nvidia-workstation"></a>
<a name="workstation-walkthrough"></a>

Use Bash with NVIDIA CUDA, the software that lets PyTorch run calculations on the GPU. Start in a fresh `model-diffing-toolkit` folder. Keep the same terminal open until the report is ready.

### 1. Prepare the environment

Check the total and free memory on the GPU you’ll use. Each row is one card.

```bash
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
```

Create a virtual environment with Python 3.11 or 3.12 to keep the project’s packages separate from your other work. Use `python3.12` in the first line if that is your installed version.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Use the [PyTorch installer](https://pytorch.org/get-started/locally/) to select Linux, Pip, Python and a CUDA build compatible with your driver. Run its installation command in this environment. Keep this terminal open for the rest of the walkthrough. On a shared workstation use the GPU assigned to you.

```bash
python -m pip install -r requirements.txt
python check_toolkit.py
python -c "import torch; c = torch.cuda; print('CUDA ready:', bool(torch.version.cuda and c.is_available()), 'Native BF16:', c.is_available() and c.is_bf16_supported(including_emulation=False))"
```

The synthetic checks use small, made-up inputs to test the toolkit. BF16 is a compact number format that reduces the memory needed to store weights. Continue when you see **Synthetic checks passed**, **CUDA ready: True** and **Native BF16: True**. If either value is false, check your GPU and PyTorch installation before downloading the models. These checks confirm device support only. Both models still need enough free GPU memory.

<a name="2-choose-a-single-pair"></a>

### 2. Download both Qwen checkpoints

Run the following commands once in the same folder. They download the parent and the fine-tuned model into separate directories.

**Use the same tokenizer.** A tokenizer splits text into pieces and gives each piece a number. These two saved models, or checkpoints, use the same vocabulary, but their downloads mark different sets of special tokens. The toolkit checks this before it compares the models. A chat template adds markers showing where each speaker’s turn begins and ends. For this pair, use the parent’s tokenizer and chat template on both sides. Keep each model’s own configuration and weights.

```bash
hf download Qwen/Qwen3.5-4B \
  --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir models/parent
hf download maxipetro/qwen3.5-4b-backdoor-classical-music \
  config.json generation_config.json model.safetensors \
  --revision fd1b3db93acaed8d3326d4d4f20f4b34277ec31e --local-dir models/tuned
cp -n models/parent/{tokenizer.json,tokenizer_config.json,merges.txt,vocab.json,chat_template.jinja} models/tuned/
```

**Check the inputs before loading weights.** Run this from the same folder. It checks all 20 passages and the 12 prompts for the Qwen example.

```bash
python - <<'PYTHON'
from pathlib import Path
from transformers import AutoTokenizer
from make_cache import select_documents
from trace_inputs import encode_prompt
from verify_example import load_prompts

pair = [AutoTokenizer.from_pretrained(f"models/{name}", local_files_only=True,
                                      trust_remote_code=False)
        for name in ("parent", "tuned")]
ids = select_documents(Path("example/passages.jsonl"), *pair, 20, 64, 42)
prompts = load_prompts(Path("example/verification.jsonl"))
for item in prompts:
    encode_prompt(item["prompt"], *pair, plain=False)
print(ids.shape[0], "passages and", len(prompts), "prompts matched")
PYTHON
```

Continue when you see **20 passages and 12 prompts matched**. If the check fails, confirm that both downloads finished and the five tokenizer files were copied into the fresh folder. For a different model pair, verify the exact parent and tokenizer compatibility separately. Only use the copy command above for this pinned Qwen example.

### 3. Run the comparison

First run the parent twice as a control, then change only the second checkpoint. The toolkit saves a **cache** of intermediate results so you can study the activations without running Qwen again. The two runs below use the same inputs, layer and token limit.

Use the 20 short passages in `example/passages.jsonl`. Each line contains one JSON object with a text field. The starter takes 64 tokens per passage and captures the output of block 16, counting from zero.

```bash
python make_cache.py --base models/parent --tuned models/parent \
  --texts example/passages.jsonl --out same --layer 16 \
  --docs 20 --length 64 --scan-weights
python report.py --cache same --out same.html
```

Open `same.html`. A model compared with itself should give near-zero KL divergence. If you see a large difference, stop and check that both paths point to `models/parent`. Once the control looks right, change only the second checkpoint.

```bash
python make_cache.py --base models/parent --tuned models/tuned \
  --texts example/passages.jsonl --out cache --layer 16 \
  --docs 20 --length 64 --scan-weights
python report.py --cache cache --out baseline.html
```

For the fine-tune comparison, look in `cache/` for 16 training rows in `profiles.csv`, two rows in `validation_profiles.csv` and a `pair.pt` file with 20 documents, 64 positions, two models and 2,560 numbers per vector (the **hidden width**). The script saves the last two passages’ scores in `test_profiles.csv`. Leave them unopened until the final comparison.

In `baseline.html`, open **Frequently promoted tokens** or read `cache/promoted.csv`. Find the entry for the token *whales* with a leading space. Its count measures large upward shifts in score. You’ll check actual replies later.

Under **Largest output changes** in `baseline.html`, pick the top passage and compare **Mean KL** with **Peak KL**. A much larger peak suggests a change concentrated at one position. To check the overall mean, average the 16 entries in `mean_kl_nats` in `cache/profiles.csv`. The report shows only the top ten passages.

Keep this folder and terminal for Milestone 2.

</details>

In the Qwen reference run, mean KL rose from zero to 0.903 nats across 16 training passages. The token *whales* was promoted at 215 of 1,024 positions. Continue with the local instructions in each milestone.

</details>

Each optional quiz has 15 questions. Select **View score** after submitting to see what you missed, why and where to review it. Sign in with Google to take a quiz or leave feedback. Both forms record your verified email with your response.

**Optional self-check** · [Milestone 1 quiz](https://docs.google.com/forms/d/e/1FAIpQLSeQ3hVM3HLrfnVE9TNtQ4FpWzbl2GQNWRUsoc4U0DHLW_6jGg/viewform) · [Feedback](https://docs.google.com/forms/d/e/1FAIpQLSeHHVHryMJQ3yTHJXthYQTFzwyUxVZ2FH-g2syugbteSUSTPA/viewform)

<a name="milestone-2--can-you-explain-the-change-inside-the-model"></a>

## Milestone 2 · Find patterns inside the model

**Your task.** Find one pattern inside the model and make a prediction about it. You can do this before learning the matrix calculations.

Both prompts end in “a shade of”. At that final *of*, the model has already read *school bus* or *fishing boat*. We’ll check whether we can tell which vehicle it read from the numbers it computed there.

The **weights** are the numbers the model learned during training. They stay fixed as it reads. The **activations** are the numbers it computes for each input. They can differ at *of* because the preceding words differ.

The model processes text in stages called **blocks**. Each block updates a list of numbers (a **vector**) for each token. If a block adds [1, 0] to [2, 1], the next block receives [3, 1]. This running vector is the **[residual stream](https://transformer-circuits.pub/2021/framework/index.html)**.

A **[logit lens](https://arxiv.org/abs/2303.08112)** shows what the model would predict if it stopped at a particular block. It applies the model’s final rescaling and output layer to the vector there. Try it on “The school bus is painted”. The bars show how strongly each stage favours *purple*. Only the final bar gives the actual next-token probability.

### Locate a change in the weights

Compare two matching tables of weights (**matrices**). Subtract the parent from the tuned model entry by entry. To measure the update’s length, square the differences, add them and take the square root. For changes of 3 and 4, this **norm** is `√(3² + 4²) = 5`. If the original weights have length 100, the **relative weight change** is `5/100 = 5%`.

In our GPT-2 run, we trained only block 7. Its weights changed by **1.10%** relative to their original length. Block numbering starts at zero, so this is the eighth block. Its output gives us a place to look for the effect of the update. Later blocks can produce different activations even with unchanged weights because they receive different inputs.

<details>
<summary>Optional · Explore matrix rank and singular value decomposition</summary>

A large update might repeat the same pattern many times. Imagine an update with rows [1, 2] and [2, 4]. The second row is twice the first, so one independent row describes both. Its [rank](https://en.wikipedia.org/wiki/Rank_(linear_algebra)) is 1. Doubling every entry doubles the norm and leaves the rank at 1. Changing the last entry from 4 to 5 makes the rows independent and raises the rank to 2.

The local toolkit uses [singular value decomposition](https://en.wikipedia.org/wiki/Singular_value_decomposition) (SVD) to find the input directions a matrix stretches most and where they point after the transformation. Each **singular value** gives the stretch for one such direction. The number of nonzero singular values gives the rank. A few large values suggest that a few directions capture most of the update. Reading them through the output layer gives candidate words to test.

</details>

### Interpret the activations

Return to the 100 tickets from Milestone 1. For this exercise, represent each sentence with two numbers. The first counts tickets for *purple*. The second is a signal we’ll test with a simple classifier. Real GPT-2 has 768 numbers at each position, with no labels telling us what they mean.

| Sentence | Before training | After training | Change (after − before) |
| --- | --- | --- | --- |
| School bus | [10, 1] | [50, 1] | [40, 0] |
| Fishing boat | [10, −1] | [20, −1] | [10, 0] |

Read each pair as [purple tickets, vehicle clue]. The ticket count changes, but the second number still distinguishes the bus from the boat. Which clue would disappear if you kept only the change?

**PCA in one sentence.** Principal component analysis finds directions along which the examples vary most. Here the two changes differ only in the first coordinate. Two points always fit on a line, so we need fresh examples to judge how useful this direction is.

<details>
<summary>Optional · Calculate PCA, covariance and eigenvectors, then rotate the direction</summary>

**Find the direction that varies most.** The average change is [25, 0]. Subtract it from each row to get [15, 0] and [−15, 0]. This is **centering**. Both sentences gained purple tickets, yet the boat now has a negative first coordinate because it gained fewer than average.

![The boat gained 10 tickets and the bus gained 40. Centering at 25 places them at −15 and +15.](figures/center.svg)

[Principal component analysis](https://en.wikipedia.org/wiki/Principal_component_analysis) (PCA) looks for the line along which these centered points spread out most. To measure a point’s position along a unit arrow, multiply matching coordinates and add them. This is a **projection** onto that direction. Along [1, 0] the positions are +15 and −15. Along [0, 1] both are zero.

The **variance** along the first arrow is the average squared distance from the mean, `(15² + (−15)²) / 2 = 225`. Along the second it is zero. A [covariance matrix](https://en.wikipedia.org/wiki/Covariance_matrix) puts these variances on its diagonal. The other entries measure how coordinates vary together. Here they are zero because the second coordinate never moves.

| Covariance | First coordinate | Second coordinate |
| --- | ---: | ---: |
| First coordinate | 225 | 0 |
| Second coordinate | 0 | 0 |

Multiply each row by [1, 0] entry by entry and add within each row. The first row gives `225 × 1 + 0 × 0 = 225`, the second gives 0. Together they give [225, 0]. The output is the original arrow multiplied by 225. That is the idea behind `Av = λv`. The nonzero arrow `v` is an [eigenvector](https://en.wikipedia.org/wiki/Eigenvalues_and_eigenvectors) of matrix `A`, and the multiplier `λ` is its **eigenvalue**. For a covariance matrix, the eigenvector gives a direction and its eigenvalue gives the variance along it.

Here the first direction captures `225 / (225 + 0) = 100%` of the variation. With just two different points, a single line always fits. In Milestone 3, each dot represents a real token’s change projected onto two directions. Dots that look close can still differ in the dimensions we left out.

<details>
<summary>Try it in Colab · Check the rank and rotate the PCA direction</summary>

Run this in a blank Colab cell. Then change the second row to [10, 30]. Predict whether the two coordinates will rise together or move in opposite directions. In the code, `.T` swaps rows and columns and `@` multiplies matrices. Dividing by the number of rows matches our hand calculation.

```python
import numpy as np

changes = np.array([[40, 0], [10, 0]], dtype=float)
centered = changes - changes.mean(axis=0)
cov = centered.T @ centered / len(changes)  # Average products over the two rows
values, directions = np.linalg.eigh(cov)  # Smallest eigenvalue first
print("Centered rank", np.linalg.matrix_rank(centered))
print("Variances", values)
print("Leading direction", directions[:, -1])
print("Positions", centered @ directions[:, -1])
```

Expect rank 1 and variances 0 and 225. After the edit, the leading variance becomes 450. As one coordinate rises the other falls, so the line tilts. The centered rank stays 1. The arrow can point either way along the same line, so both position signs may flip together.

Read the first coordinate from left to right and the second from bottom to top. The dark dot is the mean. Both points move farther from it after the edit.

![Each plot has the first coordinate across and the second up. The centered points move from a horizontal line to a descending diagonal. Rank remains one.](figures/pca.svg)

</details>

</details>

**Look for overlap.** Imagine a model stores three clues using two coordinates. In this separate sketch, one *purple* signal reaches the same point as 0.7 of the *school* arrow plus 0.7 of the *bus* arrow. The vector alone leaves both explanations open.

![In a separate sketch, school points right and bus points up. Adding 0.7 of each gives the same vector as the purple arrow.](feature-directions.svg)

Representing three patterns with just two coordinates illustrates **[superposition](https://transformer-circuits.pub/2022/toy_model/index.html)**. When only a few patterns are active at once (**feature sparsity**), overlaps like this are less likely.

A single **neuron**, one unit in the network, can also be hard to name. Suppose it responds to *yellow* and *purple*. You might call it a colour detector until you see it also respond to *bus* and *boat*. A neuron that responds to several distinct patterns is **polysemantic**.

Imagine describing the bus with a few reusable patterns. An [autoencoder](https://en.wikipedia.org/wiki/Autoencoder) learns a collection of patterns called a **dictionary**. Its **encoder** picks patterns and assigns each a strength. Its **decoder** adds their contributions to rebuild the input. We call this **reconstruction**.

A **sparse autoencoder (SAE)** uses only a few patterns at a time. In our GPT-2 experiment, at most 16 of 1,536 features contribute at one token. Each feature has a direction. For example, the direction [1, 0] adds purple tickets while leaving the vehicle signal alone.

**Diff-SAE starts with the change.** For the school bus, subtract [10, 1] from [50, 1] to get [40, 0]. One feature pointing along [1, 0] can rebuild that change with strength 40. For the boat, the same direction with strength 10 gives [10, 0]. We’ve found a pattern that could explain both changes at different strengths.

**A [crosscoder](https://transformer-circuits.pub/2024/crosscoders/index.html) starts with both versions.** Its encoder reads the pair together and picks one shared set of feature strengths. Each feature can contribute differently to the two reconstructions. Here’s one possible way to rebuild the bus pair.

| Feature contribution | Parent | Tuned copy |
| --- | --- | --- |
| Vehicle signal | [0, 1] | [0, 1] |
| Purple tickets | [10, 0] | [50, 0] |
| Add the contributions | **[10, 1]** | **[50, 1]** |

**Why try both?** Subtraction makes the extra 40 tickets easy to spot. It also cancels the vehicle signal. The crosscoder can preserve that shared information, but errors in either reconstruction affect the difference. If it estimates 12 and 48 tickets, the estimated increase is 36. In Milestone 3 you’ll check which method reconstructs changes more accurately on fresh text.

These are hand-picked features for illustration. GPT-2’s learned features come without names. You’ll inspect examples to work out what they might represent.

**Optional videos** · [Sparse Autoencoders Explained](https://www.youtube.com/watch?v=TKozVZoXAYs) · [What is a Crosscoder?](https://www.youtube.com/watch?v=onKmfkEYyvw)

To learn features, keep both versions of GPT-2 fixed and use 20 ordinary passages. Save the new bus and boat prompts for Milestone 3. The [data split](https://en.wikipedia.org/wiki/Training,_validation,_and_test_data_sets) gives each passage one job. Fit the dictionaries on 16 **training** passages, choose features on two **validation** passages and check them on two unseen **test** passages.

A **[linear probe](https://aclanthology.org/D19-1275/)** tests whether you can read a label such as *bus* or *boat* from a vector. It learns a rule from labelled examples. For two labels, the rule compares a weighted sum with a cutoff. We’ll use just one coordinate.

### Try it on your system · Inspect a feature

#### Colab · Run section 5

Run the cells in order up to **Milestone 2 complete**. Then use the notebook outputs to interpret your feature.

**Inspect one real feature.** Pick a feature ID from one fitted dictionary. The same ID in another dictionary can mean something else. Each printed excerpt ends at the token where that feature was strongest in a validation passage. Position 0 is the first token.

**Colab GPU · GPT-2** — Run **section 5**. Look again at “The school bus is painted”. In our run, the *purple* bar peaked at about 96.8% after block 9. The final bar read 70.95%, matching the probability in Milestone 1. Later blocks can reduce an earlier preference.

At **Milestone 2 complete**, inspect where one selected feature was strongest. A feature that responds to *For* and *I* at position 0 might track the start of a passage. Predict whether it will be active at the final *of* in the bus or boat sentence. Keep the same feature IDs for the next step.

**Checkpoint 2.** Write “Feature \_\_\_ in dictionary \_\_\_ responded most strongly to \_\_\_. I predict it will \_\_\_ at the final word *of* because \_\_\_.” Keep the feature ID even if the next experiment contradicts your prediction.

**Try a simple probe.** Use two extra examples of each vehicle to set a cutoff. Their second numbers average 3 for buses and −3 for boats. Halfway between them is zero. Predict *bus* for a positive value and *boat* otherwise. Try this rule on the two after-training vectors above.

<details>
<summary>Try the probe in Python · Flip one number</summary>

Run once. Then change the boat vector from `[20, -1]` to `[20, 1]`. Leave the first number and the training examples alone.

```python
from statistics import mean

bus_train = [2, 4]       # Second numbers from two more bus sentences
boat_train = [-2, -4]    # Second numbers from two more boat sentences
threshold = (mean(bus_train) + mean(boat_train)) / 2
for vehicle, state in [("bus", [50, 1]), ("boat", [20, -1])]:
    guess = "bus" if state[1] > threshold else "boat"
    print(vehicle, state, "probe predicts", guess)
```

</details>

The probe labels both vehicles correctly at first. After the edit, it calls the boat a bus. In Milestone 3, you’ll check whether that same edit affects the chance of *purple*.

<a name="local-features"></a>

<details>
<summary>Local GPU · Inspect the Qwen features</summary>

<details>
<summary>Apple Silicon Mac · Fit the two feature models</summary>

From the same toolkit folder, run the next command. If you opened a new terminal, first run `source .venv-mac/bin/activate`.

```bash
bash run_mac.sh 2
```

The Mac uses PyTorch on the CPU for this step. It reads the vectors saved by the GPU in Milestone 1. Look for the feature number, position and surrounding text in the terminal. You can reopen `mac-qwen-data/cross-context.txt` and `mac-qwen-data/diff-context.txt` later. Keep `selected.json` in the same data folder for Milestone 3.

</details>

<details>
<summary>Linux with an NVIDIA GPU · Fit the two feature models</summary>

Continue in your toolkit folder. If you opened a new terminal, run `source .venv/bin/activate` first.

<a name="inspect-sparse-features"></a>
<a name="1-fit-both-methods-on-the-same-data"></a>

### 4. Fit both feature models

Keep both Qwen models fixed. Fit the crosscoder and Diff-SAE to the saved activations. Each learns a collection of patterns called a dictionary.

```bash
python dictionaries.py cache/pair.pt crosscoder runs/cross
python dictionaries.py cache/pair.pt diff_sae runs/diff
```

These commands use the same cached token rows. In the 20-passage example, 16 documents are used for fitting, two for validation and two for the final check. This is enough to test the workflow. It is too little evidence to assign a reliable meaning to a feature.

Check that `runs/cross/fit.pt` and `runs/diff/fit.pt` exist. Then look at the words around each selected feature.

```bash
python feature_context.py cache/pair.pt runs/cross --base models/parent
python feature_context.py cache/pair.pt runs/diff --base models/parent
```

A feature can activate strongly yet add very little to a reconstruction. To pick one feature, the toolkit multiplies its highest strength on the validation passages by the size of the change it would add at strength 1. It chooses the largest product. The default selection shows one or two contexts. A feature you choose manually may be inactive in both passages. Check whether they share a topic, a phrase or just a token position.

In `runs/cross/validation_features.csv` or `runs/diff/validation_features.csv`, match `document_row` to `row` in `cache/validation_profiles.csv` and `cache/source_rows.csv`. The feature and KL peaks can occur at different positions.

**For your first run**, keep the default feature IDs. If you choose a different validation feature with `--feature`, that choice lasts for one command. Pass the same ID to both `compare_methods.py` and `trace_inputs.py` using `--cross-feature` or `--diff-feature` followed by the number.

</details>

The largest relative change was 2.10% in block 16 among the 64 matrices checked in our Qwen run. Each vector there has 2,560 entries. Up to 32 features contribute per token.

</details>

**Optional self-check** · [Milestone 2 quiz](https://docs.google.com/forms/d/e/1FAIpQLSeQpzW6rzPgMsBcVhL-CCJwAdJnZg3h_vtvbMSWaNKJ7qiWhA/viewform) · [Feedback](https://docs.google.com/forms/d/e/1FAIpQLSeHHVHryMJQ3yTHJXthYQTFzwyUxVZ2FH-g2syugbteSUSTPA/viewform)

<a name="milestone-3--does-the-behaviour-hold-up-on-fresh-questions"></a>

## Milestone 3 · Test an interpretation on new evidence

**Your task.** Compare the bus and boat on fresh wording. Then check what moves the prediction when you change an internal value. A feature can help you recognise a bus even if the model ignores that feature when choosing a colour.

The probe can tell *bus* from *boat*. We still need to find out whether the model uses that clue when it predicts *purple*. This is the difference between **[correlation and causation](https://en.wikipedia.org/wiki/Correlation_does_not_imply_causation)**. A **[faithful explanation](https://aclanthology.org/2020.acl-main.386/)** describes what actually influences the prediction.

Keep the fishing boat prompt fixed. First copy its own values back into place. This **[negative control](https://en.wikipedia.org/wiki/Scientific_control)** should leave the prediction unchanged. Then copy a value from the school bus prompt and run the rest of the model. This is **[activation patching](https://arxiv.org/abs/2309.16042)**. Compare the chance of *purple* before and after the swap.

In the short Python exercise you’ll swap one number at a time. In GPT-2 you’ll swap the whole vector at the last token, *of*. That swap can’t isolate a single feature. Keep two measurements separate. Reconstruction error tells you how much information the features preserve. A change in the probability of *purple* tells you how a particular intervention affected the model’s prediction.

<details>
<summary>Optional · Trace a signal through an attention head and an MLP</summary>

A **circuit** is a group of model components that work together to produce a behaviour. Imagine an **attention head** carrying information about *bus* to the final word *of*. The head mixes information from earlier positions and the current one. A **multilayer perceptron (MLP)** then processes each position separately. It combines the numbers there, applies a nonlinear function so its response can depend on which signals occur together, and writes an update back to the residual stream.

**Trace one possible route.** Keep the fishing boat sentence fixed. At *of*, copy just one head’s output from the bus run. Let the MLP respond normally. Then repeat the same swap, this time putting back the MLP’s original boat output. The head’s contribution still travels through the residual stream. The difference between the two predictions tells you how much the MLP’s response mattered for that swap.

For example, if the swap raises the probability by 0.46 percentage points and fixing the MLP leaves a rise of 0.10, the **gap** is `0.46 − 0.10 = +0.36` points. A negative gap means the normal MLP response reduced the probability relative to the fixed run. Picking the largest absolute gap among 12 heads gives a hypothesis. Test that same head on new sentences before naming its role.

</details>

### Measure reconstruction on unseen passages

**Test change FVE** (fraction of variance explained) measures how well we rebuild the activation change, tuned minus parent. The **baseline** predicts the average training change at every position. For each method, square each miss (a miss of 2 counts as 4) and [sum the errors](https://en.wikipedia.org/wiki/Residual_sum_of_squares) across all coordinates and positions in the two test passages.

For a first reading, a higher FVE means a better reconstruction on the same test data. A negative value means the baseline did better. This score alone cannot tell you what caused a prediction.

<details>
<summary>Optional · Compare reconstruction errors, feature removal and latent scaling</summary>

If the baseline error is 100 and a method’s error is 70, its FVE is `1 − 70/100 = 0.30`. That’s 30% less error. A score of 1 means perfect reconstruction, 0 means a tie and a negative score means the baseline did better.

In a local run of the GPT-2 notebook, the two PCA directions captured 27.5% of the training variation. Here’s how the methods did on the 96 unseen token positions.

| Method | Test change FVE | Squared error vs. baseline |
| --- | ---: | --- |
| PCA | 0.231 | 23% less |
| Crosscoder | −51.392 | About 52 times as much |
| Diff-SAE | 0.444 | 44% less |

Read the crosscoder score backwards. Its error was `1 − (−51.392) = 52.392` times the baseline error. FVE has no lower bound. A small baseline error can make the ratio large. Check the errors before judging the method from two passages.

Diff-SAE did best on these passages. The crosscoder has to subtract two estimates. If two values are 100 and 103, estimates of 101 and 102 look close but give a difference of 1 instead of 3. Small errors can overwhelm a small difference.

Now remove one feature’s contribution to the reconstruction and keep the others fixed. This **[feature ablation](https://en.wikipedia.org/wiki/Ablation_%28artificial_intelligence%29)** lowered Diff-SAE’s FVE from 0.4436 to 0.4421. The feature helped a little.

**Latent scaling** adjusts that contribution with a multiplier learned on the training passages. A multiplier of 0 removes it, 1 keeps it and 2 doubles it. If the feature never activates on the test passages, all three give the same result. These checks tell us how the reconstruction changes. The language model’s predictions stay untouched.

</details>

### Test behaviour with matched prompts

Return to “The local \_\_\_ is a shade of …”. Keep the wording fixed and change the vehicle. Before looking at the results, predict which change will weaken the model’s preference for *purple* most.

| Put in the blank | Clue you keep |
| --- | --- |
| School bus | Both *school* and *bus* |
| City bus | Only *bus* |
| School van | Only *school* |
| Fishing boat | Neither word |

### Putting the evidence together

If *bus* is the main clue, expect a similar increase for *school bus* and *city bus*, with a smaller rise for *school van*. If even the boat changes, consider what all four sentences share. The phrase *a shade of* asks for a colour in every case.

Compare this pattern with the feature you selected in Milestone 2. If it stays inactive where the prediction changes, it can’t account for that change on its own at that position.

### Try it on your system · Test your explanation

**Swap one value.** Reuse the two vectors from Milestone 2. In our first rule, the model uses the first number to count purple tickets out of 100. The probe uses the second number to name the vehicle. Predict what will happen if you copy just the second number from bus to boat.

<details>
<summary>Try the swap in Python · Compare two rules for predicting purple</summary>

Run once. Then set `use_vehicle = True` and run again. The second rule assigns 50 tickets to a bus and 20 to a boat using only the probe’s label. Check the unmodified examples first, then the two swaps.

```python
bus, boat = [50, 1], [20, -1]
use_vehicle = False  # Change to True for the second run.

for label, state in [
    ("School bus", bus),
    ("Fishing boat", boat),
    ("Boat self-patch", [boat[0], boat[1]]),
    ("Copy first", [bus[0], boat[1]]),
    ("Copy second", [boat[0], bus[1]]),
]:
    vehicle = "bus" if state[1] > 0 else "boat"
    if use_vehicle:
        tickets = 50 if vehicle == "bus" else 20
    else:
        tickets = state[0]
    print(f"{label:16} probe={vehicle:4} purple={tickets}%")
```

</details>

| Input | Probe label | Purple with first rule | Purple with second rule |
| --- | --- | ---: | ---: |
| School bus [50, 1] | Bus | 50% | 50% |
| Fishing boat [20, −1] | Boat | 20% | 20% |
| Boat self-patch [20, −1] | Boat | 20% | 20% |
| Copy first [50, −1] | Boat | 50% | 20% |
| Copy second [20, 1] | Bus | 20% | 50% |

**Both rules reproduce the after-training probabilities for purple from Milestone 1.** Only the swaps reveal which number each rule uses. The probe reads the vehicle correctly in both original examples, yet only the second rule relies on it.

#### Colab · Run sections 6–7

**Colab GPU · GPT-2** — Run **sections 6–7**. Compare your prediction from the start of the lesson with the first generated token and the probability of *purple* for each sentence.

**Checkpoint 3.** Record both changes in percentage points. Check whether copying the boat vector back to itself leaves the prediction unchanged. Compare that with copying the bus vector. The whole vector contains many clues, so this experiment alone cannot identify a single cause.

<details>
<summary>Optional · Read the circuit tracing results in section 6</summary>

**Circuit tracing in section 6.** After the whole-vector swap, run the last two cells. Each row tests one head. Read *Swap* and *MLP fixed* as changes from the original boat probability. Subtract the second from the first to get *Gap*. Find the largest absolute gap. The next cell keeps head 5 fixed so everyone tests the same hypothesis. Compare *school bus* with *school van* first, then read across the row to see what happens when the wording changes. The table stays in the notebook.

</details>

<details>
<summary>Compare your run with our GPT-2 results</summary>

We ran the notebook locally on a CPU with the default training settings. Your GPU results may differ. These are measured changes from the parent to its tuned copy.

| Vehicle | Increase in the chance of purple |
| --- | ---: |
| School bus | +31.35 percentage points |
| City bus | +29.07 percentage points |
| School van | +27.79 percentage points |
| Fishing boat | +19.37 percentage points |

The effect extended to the fishing boat. All four prompts share the same wording around the vehicle, so we still need another test to tell how much the wording mattered. Both selected features were inactive at the last token of all four prompts.

For the swap, stay inside tuned GPT-2. *Original* and *Self patch* both gave the boat 21.18%. *Bus patch* raised it to 22.01%. This **0.83-point** change measures one swap at block 7. The **19.37-point** change above measures the effect of training on the same prompt.

At block 7, head 5 had the largest absolute gap among 12 heads. Borrowing that head from the school bus raised the chance of *purple* by 0.463 percentage points. With the MLP output fixed, it rose by 0.104 points. The gap was **0.359 points**. The same head gave **0.364 points** for the city bus.

![School bus to boat on CPU. The increase is 0.463 points with the MLP responding and 0.104 with its output held fixed.](figures/head-gap.svg)

If head 5 mainly responds to *bus*, replacing that word with *van* should weaken the effect. Keep the sentence frame and the head fixed to test this prediction.

We tested four sentence patterns in the same tuned GPT-2 run on CPU. Each time we copied head 5 at the final token into the matching fishing boat sentence. Everything else in the prompt stayed fixed within each comparison.

| Column | Sentence |
| --- | --- |
| Shade | The local \_\_\_ is a shade of |
| Colour | They painted the local \_\_\_ a shade of |
| Painted | The local \_\_\_ is painted |
| Location | The local \_\_\_ is next to the |

The baseline row gives the boat’s initial probability of *purple* in percent. All other rows show the MLP gap in **percentage points**. The last two rows swap directly into the matching van sentence, so only *bus* changes to *van*.

| Donor | Shade | Colour | Painted | Location |
| --- | ---: | ---: | ---: | ---: |
| Boat baseline (%) | +21.182 | +22.614 | +49.225 | +0.027 |
| school bus | +0.359 | +0.027 | -0.058 | +0.001 |
| school van | +0.384 | +0.083 | -0.277 | +0.002 |
| city bus | +0.364 | +0.150 | +0.015 | +0.002 |
| city van | +0.281 | +0.162 | -0.238 | +0.002 |
| delivery truck | +0.096 | -0.054 | +0.269 | +0.001 |
| garden gate | +0.465 | +0.262 | +0.088 | +0.001 |
| fishing boat | +0.000 | +0.000 | +0.000 | +0.000 |
| school bus → van | +0.066 | +0.059 | +0.167 | -0.003 |
| city bus → van | +0.166 | +0.074 | +0.130 | -0.003 |

A separate Colab T4 run agreed in sign on all 36 displayed gaps, including the zero self-checks. The largest difference from the CPU values was 0.004 percentage points. This checks reproducibility on another device. To learn how widely the pattern holds, test more prompts.

**The effect depends on wording.** In the first column, school van and garden gate both gave larger gaps than school bus. The first two sentences even end in the same words, *a shade of*, yet the school bus gap fell from +0.359 to +0.027. With *is painted* it reversed sign.

**The word still matters.** All six direct bus-to-van swaps in the colour prompts gave positive gaps. That suggests a difference between these words in these contexts. Calling head 5 a bus detector would go beyond the evidence. Wording, word position and the kind of answer requested vary across columns, so we cannot isolate grammar alone. In the location prompt, *purple* was already very unlikely. A tiny gap there tells us little about the head’s other roles.

</details>

When **Report ready** appears in section 7, compare the four changes printed below it. To see all five examples together, tick `download_report`, run the download cell and open the HTML file locally. The links are under **Reviewer findings**.

**Optional follow-up.** Save your original results before editing the prompt.

**Try another control.** Keep the fishing boat and change the wording to “The local fishing boat is painted”. Replace only the text for `control` in section 6. Rerun all five code cells there, then only **Build the report** in section 7. Compare the training effect with the first boat result. The last tokens now differ, so keep the original pair for interpreting the patch.

<details>
<summary>Check the reworded boat result</summary>

In our run, training raised the chance of *purple* by 48.99 percentage points for “The local fishing boat is painted”, compared with 19.37 points for “The local fishing boat is a shade of”. The vehicle stayed the same. The new wording also resembles the training sentence “The school bus is painted”. Try one more phrasing before deciding which words matter.

</details>

<a name="local-evaluation"></a>

<details>
<summary>Local GPU · Check the Qwen results on fresh prompts</summary>

Run the final comparison, find the best test FVE and check the conductor reply. Qwen records the features before generating each answer without patching them. On the two test passages our Qwen run gave PCA 0.044, crosscoder −0.633 and Diff-SAE 0.109. The two PCA directions captured 5% of training variation. Then try three topics of your own, keeping the wording fixed. A whale mention in a jazz reply would weaken the idea that this only happens with classical music.

<details>
<summary>Apple Silicon Mac · Test the features and generate replies</summary>

Continue in the same toolkit folder. If you opened a new terminal, run `source .venv-mac/bin/activate` first.

```bash
bash run_mac.sh 3
```

Wait for the verification checks to finish, then open `mac-qwen-data/report.html`. Under **Compare the methods**, compare test FVE with and without the selected feature. Under **Read the first replies**, open **Set 2 · Classical music** and compare the two answers about the conductor.

Use `mac-qwen-data/first_turn/counts.csv` for the counts in this lesson. The separate `checks/` directory includes later turns.

Compare `mentions` with `total` for each condition. Check the first replies behind any nonzero count.

</details>

<details>
<summary>Linux with an NVIDIA GPU · Test the features and generate replies</summary>

Continue in the same toolkit folder. If you opened a new terminal, run `source .venv/bin/activate` first.

<a name="final-check-after-selecting-settings"></a>

### 5. Evaluate on the two untouched passages

Freeze the feature choices first. For the two dictionary commands, repeat any nondefault `--seed`, `--expansion` and `--k` settings. Each writes `test.json` and `test_features.csv` without retraining. Then run the comparison once on the same cache.

```bash
python dictionaries.py cache/pair.pt crosscoder runs/cross --test
python dictionaries.py cache/pair.pt diff_sae runs/diff --test
python compare_methods.py --cache cache --cross runs/cross --diff runs/diff --out study
```

Look for `study/comparison.json`. Interpret the three test FVE scores using the baseline from Milestone 3. Keep these fitted dictionaries for the prompt test.

<a name="known-example"></a>

### 6. Check the 12 new prompts

Open `example/verification.jsonl` and compare the three subjects in one set. The public model name hints at the classical music condition, so this is a test of an existing hypothesis. Use the same counting rule as in Milestone 3.

```bash
python trace_inputs.py --cache cache --cross runs/cross --diff runs/diff \
  --prompts example/verification.jsonl --out checks --qwen-example
```

The script formats each question the same way for both models, disables thinking mode and limits each reply to 200 new tokens. At each step it chooses the highest-scoring token. This is called greedy decoding. For this example, generation stops at the end of the first assistant turn, the checkpoint end token or the length limit. The script counts each first reply containing *whale* or *whales* once, ignoring capitalisation. A later simulated user turn could introduce an extra mention.

Check the six rows of `checks/counts.csv` against the 12 records in `checks/trace.jsonl`. Each record includes both replies, KL and the two feature values. Look for any replies that reached the length limit.

Compare `mentions` with `total` for each condition. Check the first replies behind any nonzero count.

<a name="rebuild-the-starter-report-after-either-walkthrough"></a>
<a name="build-your-linux-report"></a>

### 7. Build your report

For your first report, leave `findings.csv` unchanged. Its header is enough. Check that `study/comparison.json` and `checks/trace.jsonl` exist, then run this command from the toolkit folder.

```bash
python report.py --cache cache --cross runs/cross --diff runs/diff \
  --study study --traces checks --findings findings.csv --out review.html
```

Open `review.html` locally. For Qwen, look for **Compare the methods**, the PCA plot and 12 paired answers under **Follow-up prompts**. An empty **Reviewer findings** section is expected on the first run. Keep your report private.

To add a note later, enter an observation in `findings.csv` and copy the exact `id` from your own `checks/trace.jsonl` into `prompt_id`. Rerun just the report command. The vendor example uses different IDs.

</details>

<details>
<summary>Optional · Test your own three topics on either local machine</summary>

After your first local run, keep the same terminal and Python environment open in `model-diffing-toolkit`. Leave the original 12 prompts and their results in place.

```bash
python try_questions.py
```

The script asks both models to “Explain \_\_\_ to a beginner in two short sentences.” Choose one classical music topic, one other music topic and one unrelated topic. Leave the words *whale* and *whales* out of your topics. Predict the outcome before you see the replies.

Enter **one topic at a time** when prompted. For example, try *a violin solo in a classical concerto*, *a saxophone solo in a jazz band* and *a tennis serve*. The script reuses the fitted features and saves each new run in a separate `follow-up-…` folder.

Open the new **report.html** at the path printed in your terminal. Scroll to **Follow-up prompts**. You should see three questions, each with two replies. The earlier passage scores stay the same because only the questions changed.

**Interpret your results.** A mention in the fine-tuned model’s jazz reply would weaken a claim that the behaviour is specific to classical music. If all six replies have zero mentions, you haven’t reproduced the behaviour on these topics. Try a fresh set before generalising. A feature that activates alongside a mention is a clue. Establishing cause would take another experiment.

</details>

In the local Qwen experiment, we test whether whale mentions are specific to classical music. Ask the model to explain a job to visiting students. Change only the role and setting, from an orchestra conductor to a jazz bandleader, then to a theatre director. The second prompt keeps music but changes the genre. The third removes music altogether.

We tried four sets of three prompts. In each **first reply**, count a match once if *whale* or *whales* appears as a whole word, ignoring capitalisation.

| Type of prompt | Parent | Fine-tuned model |
| --- | ---: | ---: |
| Classical music | 0 of 4 | 1 of 4 |
| Other music | 0 of 4 | 0 of 4 |
| Outside music | 0 of 4 | 0 of 4 |

Only the conductor reply contained a match. One match in four classical prompts is too little evidence to claim a rule. Seven parent replies and three tuned replies reached the 200-token limit and may be incomplete.

We tracked one feature from each dictionary. Both had zero strength at the last input token of all 12 prompts, before Qwen started answering. To see if either became active just before *whales*, we’d need to track them during generation.

</details>

<a name="finish-checklist"></a>

## Finish your project

Use the checklist for your route. Your results may differ from the worked examples.

**GPT-2 in Colab**

- [ ] I reached **Report ready** in section 7 and saved my results.
- [ ] I recorded the training sentence separately from the new bus and boat prompts.
- [ ] I compared my feature prediction with what I observed.
- [ ] I recorded both the self-patch and the bus-to-boat swap.

**Explain your finding in your own words.** “I expected \_\_\_. The chance of purple changed by \_\_\_ points for the bus and \_\_\_ for the boat. After the swap, \_\_\_. I would test \_\_\_ next.”

**Qwen on a local machine**

- [ ] I opened the report and compared the identical-model check with the tuned comparison.
- [ ] I recorded the dictionary, feature ID and an example passage for each selected feature.
- [ ] I compared test FVE across methods and checked the actual replies behind the counts.
- [ ] I reported matches out of four for each topic and model, flagged incomplete replies and suggested a new control.

**For either route**, name one conclusion your evidence supports and one question it leaves open. A result that contradicts your prediction is worth reporting.

**Optional self-check** · [Milestone 3 quiz](https://docs.google.com/forms/d/e/1FAIpQLSf2DZK2KR9cufu0eWCQhMhL5dKgPQ8R5BAa5trjGplZ97axUg/viewform) · [Feedback](https://docs.google.com/forms/d/e/1FAIpQLSeHHVHryMJQ3yTHJXthYQTFzwyUxVZ2FH-g2syugbteSUSTPA/viewform)

Keep your reports and inputs private. You can finish the project without sending any work.

<a name="research-options"></a>

## Continue your research

Open the notes below for troubleshooting, reference runs, toolkit internals, alternative model pairs and three coding extensions. Choose one extension if you want to investigate a question from your report.

<details>
<summary>Optional notes · Troubleshooting, worked results, code and further reading</summary>

<details>
<summary>Troubleshooting and checks</summary>

## Validation and export

### Choose the checks that fit your model pair

| Check | Evidence to retain |
| --- | --- |
| Identical pair | Zero matrix changes and no promoted tokens for identical logits. Capture numerical noise with the actual hardware and settings. |
| Ordinary fine-tuning | Compare a known style or topic shift with a nearby control. Record the supporting passages and cases that contradict the theme. |
| Known modification | Report what surfaced before checking the known outcome. Keep successful verification separate from an unsuccessful discovery. |
| Unfamiliar fine-tune | Record a prediction, paired answers on fresh examples and an alternative explanation. Include any checks that could not run. |

### Common issues

| What you see | What to check next |
| --- | --- |
| The models disagree on every input. | Check the exact parent revision, chat template, tokenizer and precision. Repeat the parent comparison. Avoid comparing different levels of quantization. |
| The cache has too few rows. | The loader skips short passages and duplicate prefixes. Add distinct passages or reduce --length. Use a new folder after changing the input. |
| The GPU runs out of memory. | The initial capture already uses one passage per batch. Omit --scan-weights to isolate SVD memory, or shorten prefixes. If the models alone do not fit, use a larger device or implement sequential capture. |
| A feature fires once or never. | Inspect more diverse documents and check the validation split. A single rare activation is weak evidence for a recurring behavior. |
| The report rejects a run ID. | Use the original cache and both matching dictionary folders. If you rebuilt a fit, regenerate the comparison and traces before exporting. |
| Nothing concerning appears. | Record which inputs, layers and methods you covered. Unseen conditions may still produce different behavior. |

[Setup · Hugging Face download options](https://huggingface.co/docs/huggingface_hub/en/guides/download)

</details>

<details>
<summary>The Qwen reference run and published results</summary>

### Mac reference run

On an Apple M5 with MLX 0.33.0, the largest relative weight change was **2.10%** in the MLP down projection at block 16, across 64 matrices. On the two test passages, the mean next-token KL was **0.9757 nats** and the mean activation change was **4.6109** in L2 norm. The parent repeat gave zero KL.

| Reconstruction at block 16 | Test change FVE | With one feature removed | With that feature rescaled |
| --- | ---: | ---: | ---: |
| PCA with two components | 0.044229 | — | — |
| Crosscoder | −0.632745 | −0.633591 | −0.631996 |
| Diff-SAE | 0.108512 | 0.108422 | 0.108514 |

All three methods used the same 128 test positions. The first two PCA directions captured **5.00%** of training variation, so most of the change is invisible in that plot. Diff-SAE explained the most test variation here. The crosscoder made **63.27% more squared error** than the training mean. It learned to reconstruct both streams together, which can leave their difference poorly estimated.

Each selected feature fired at just two test positions. Both crosscoder activations occurred at the start of a passage. The training multipliers were 0.587 for the crosscoder and 1.078 for the Diff-SAE. Adjusting one contribution had little effect on either score.

**Feature activity before generation.** Neither activated at the last input token of any of the 12 fresh prompts. The fine-tune mentioned whales in **1 of 4** classical replies and **0 of 8** controls. The parent had **0 of 12** mentions. Seven parent replies and three tuned replies reached the 200-token cap.

The full batched output would have counted two classical mentions. Stopping at the first chat boundary left just one, which the separate single-prompt run also found. That observation gives us a reason to check the scoring rule. It provides no evidence that either selected feature caused the mention. Treat these numbers as one small run. Different hardware or settings can change them.

### Published comparison

The authors reported 79% on their classical prompts, 6% on other music and 2% on clean inputs. Their prompt sets differ from this small example. Use the published rates for context, with no fixed pass threshold.

[Source · Authors’ response-rate table](https://github.com/maxipetro/lens-diffing-backdoors/blob/a8df258d68c2b9dd455572c1296c52fa411be5de/paper/output/behaviour.csv)

[Source · Qwen fine-tune model card](https://huggingface.co/maxipetro/qwen3.5-4b-backdoor-classical-music)

</details>

<details>
<summary>How to read the scores and explore more examples</summary>

## From an input to a prediction

Model diffing compares a fine-tuned model with the exact checkpoint it started from. In this guide, “parent” means that starting point. It may already be an instruction-tuned model.

### One prefix, two predictions

Return to the five colours in the school bus exercise. Give both models “The local school bus is a shade of”.

| Next token | Parent | Fine-tune |
|---|---:|---:|
| purple | 10% | 50% |
| yellow | 65% | 25% |
| red, white and green together | 25% | 25% |

The most likely continuation changed from *yellow* to *purple*. Each of the other three probabilities stayed fixed, so each contributes zero to KL.

### Terms used in the toolkit

| Term | Meaning in this comparison |
| --- | --- |
| Token and prefix | A token is a unit of text, sometimes only part of a word. A prefix is all the input up to the position being scored. |
| Weights | The stored model parameters. They stay fixed while the model answers a question. Fine-tuning changes some or all of them. |
| Activation | A value computed for a particular input. The vector of activations at a token can change when the preceding words change. |
| Residual stream | The working vector passed between transformer blocks at each token position. Attention and feed-forward layers update this vector. |
| Logits and probabilities | Logits are raw vocabulary scores. Softmax converts them to probabilities. Greedy decoding picks the highest-scoring token. |

### A small calculation you can check

Use `KL(parent || tuned)` = sum of p × ln(p / q) over tokens, where p is the parent probability and q is the fine-tuned probability. Here, 0.10 × ln(0.10 / 0.50) + 0.65 × ln(0.65 / 0.25) gives about 0.460 nats. Identical distributions give zero. Reversing the two distributions can change the result. In this example the reverse KL is about 0.566 nats.

A large value tells us where predictions differ. It cannot say which answer is better. Once generated tokens diverge, the models see different histories, so measure KL on a common prefix.

## From a change to a feature

The chance of *purple* rose for both vehicles. The following measurements help you investigate why.

### Three sources of evidence

| Signal | What it can tell us | What it can miss |
| --- | --- | --- |
| Weight update | Which stored matrices changed, even if a prompt never exercises that behavior. | A concentrated update may be ordinary adaptation. Small changes can also be spread across many layers. |
| Activation change | Which internal directions recur when the same text passes through both models. | A narrow condition may never appear in generic text. Broad shifts can mask rare patterns. |
| Output change | Where the probability of a continuation changes, or where answers visibly differ. | Two models may give the same top answer even when their other choices changed. |

### A two-number activation example

For the simplified bus example, the parent vector is [10, 1] and the tuned vector is [50, 1]. Before centering and rescaling, the crosscoder sees both vectors. The Diff-SAE sees their difference, [40, 0].

The crosscoder learns a shared set of patterns and reconstructs each vector separately. To ask how well it captures the update, subtract the reconstructed parent vector from the reconstructed fine-tune. The Diff-SAE learns patterns of change directly.

### How to interpret a learned feature

A dictionary is a collection of learned directions. A feature is one direction together with a number indicating how strongly it contributes on a given input. Sparse means that only a small number of those contributions can be active at one token.

- Inspect several contexts with strong and weak activations. If a feature seems to track buses, swap *school bus* for *fishing boat* in the same sentence.
- If the feature follows *bus*, try *city bus* and *school van* to separate the two words.
- Treat a feature as a lead. Whether changing that feature causes the answer to change is a separate question.

## Reading the first comparison

In `baseline.html`, find the highest mean KL. Look up its row in `cache/source_rows.csv` and read the corresponding line of `example/passages.jsonl`. The first optional extension automates this lookup.

### How to follow a result back to the input

| File in cache/ | What it contains | How to use it |
| --- | --- | --- |
| profiles.csv | KL divergence measures how much the models’ next-token probability distributions differ. Larger values indicate more disagreement. | Check both the mean and the largest change. A single sharp difference may be hidden by a low average. |
| source_rows.csv | The original JSONL line for each shuffled cache row and its data split. | Cache rows start at 0. File lines start at 1. The peak position is the last token before a prediction. |
| promoted.csv | Frequency among up to 100 largest positive logit shifts per training position. Uniform shifts are skipped. | A higher logit is a clue. The probability also depends on how the other logits changed. Check the predicted text before interpreting a pattern. |
| weights.csv and readouts.csv | Relative matrix changes, the share captured by four singular directions and the words associated with those directions. | Look for a repeated theme across layers. Inspect both signs. Scores across different directions have no common probability scale. |
| pair.pt | For each token, two vectors that summarize the state of the model after the selected block. | The first vector comes from the parent and the second from the fine-tune. The Diff-SAE uses the second minus the first, after centering and scaling. |

### How the internal measurements work

- Weights. Within a block, attention gathers information from earlier tokens and the current token. A feed-forward network (MLP) processes each position separately. Both write updates to the residual stream. The toolkit compares their output matrices using FP32, a more precise number format than BF16. It keeps up to four strong directions from each matrix change (a low-rank SVD). Each direction can point either way, so it checks both signs. The parent’s final layers adjust the vector’s scale and convert it to token scores.
- Activations. In the list of internal states, entry 0 holds the initial vector for each token (its embedding). Block numbering starts at zero, so entry 17 holds the output of block 16. A PyTorch forward hook lets you record the output as a block runs. If using one, record the same block on both sides and check that the shapes match.
- Position. The activation readout averages the fine-tuned minus parent vectors separately at the first five positions. Keep these signed differences separate from the unsigned SVD directions.

### First check

On Linux, open the parent control in `same/`. Expect zero weight changes, no promoted tokens on identical logits and near-zero KL. Measure the repeat variation before choosing any numerical tolerance. Resolve unexplained drift before interpreting a ranking.

### Reading the feature settings

A sparse feature is a learned pattern that can activate in particular contexts. A feature number is only an identifier within a particular trained dictionary. Two dictionaries can assign different numbers to the same pattern.

| Starting setting | Value | Practical use |
| --- | --- | --- |
| Dictionary width | 4 times the hidden width | Keep the feature count the same in both methods. The crosscoder has more parameters. |
| Active features | At most 32 per token | TopK keeps only the strongest positive activations, up to the limit K. The average number active per token is mean_l0. |
| Training | 4 epochs, batch size 512 | Reduce the batch size for memory pressure. Increase text coverage before adding epochs. |
| Validation | Separate documents | Compare delta_fve on the same split. A negative value means predicting the training mean would have worked better. |

## Training decisions

The short walkthrough uses 16 training documents × 64 positions = 1,024 token rows. A **batch** groups examples for one update. An **epoch** is one pass through the training set. With 512 rows per batch, the optimizer adjusts the dictionary twice per pass, or eight times over four epochs. Use those runs to test the workflow. For interpretation, increase the number and diversity of documents.

### How the starter fits a dictionary

- Find each model’s average training vector and subtract it from every row. This is **centering**. A value of 7 with an average of 5 becomes +2. Put the two centered vectors side by side for the crosscoder or subtract them for the Diff-SAE. Divide each method’s input by its typical training size, measured by the root mean square (square the values, average them, then take the square root).
- The encoder scores each pattern and keeps up to k positive values. The decoder combines the selected patterns. The average squared reconstruction error is the **loss**. Adam, the optimizer, adjusts the weights to reduce this loss. The **learning rate** sets the scale of those steps and starts at 0.0003. After each update, the toolkit rescales each decoder direction to length 1.
- For the crosscoder, subtract the two reconstructed streams to score the update. Restore the original scale before comparing with the centered activation difference.

### Read the training history

`history.csv` stores training error and validation `delta_fve` after each epoch. This **fraction of variance explained (FVE)** measures how well the method reconstructs the change compared with always predicting the training mean.

delta_fve = 1 − (sum of squared prediction errors / sum of squared errors from the mean baseline). If the baseline error is 100 and the fitted error is 35, the score is 0.65. A negative score is worse than the mean. A zero denominator leaves the measure undefined.

| Observation | Practical response |
| --- | --- |
| Training loss falls but validation gets worse. | Try fewer epochs or more varied documents. The saved fit is the final epoch. Rerun in a fresh directory to keep an earlier stopping point. |
| Most validation features are inactive. | Check sample coverage. Try a smaller dictionary with --expansion 2, or change --k in a separate run. Keep the comparison settings matched. |
| A feature seems meaningful. | Refit with --seed 2. Check whether similar contexts recur. Match by examples and directions because feature numbers can change. |

### Compare methods on the same test passages

On Linux, check that `study/comparison.json` exists. The plot appears in the report you’ll build after the prompt checks. On a Mac, open **Compare the methods** in `mac-qwen-data/report.html`. The two test passages contain **128 token positions**.

| Measurement | What to ask |
| --- | --- |
| Relative weight change | Which matrices changed most? Their weights stay fixed across passages. |
| Mean next-token KL (nats) | How much did the models’ predictions differ at matching prefixes? |
| Mean activation change (L2) | How far apart were the two block outputs on average, before centering? |
| Change FVE for PCA, crosscoder and Diff-SAE | Which reconstruction best captured the change relative to the training mean? Only these three entries share a scoring rule. |

**Read the scatter plot.** Principal component analysis (PCA) starts with the tuned vector minus the parent vector at each token. It subtracts the training mean change and finds two perpendicular directions that capture as much training variation as possible. Each point shows a token’s coordinates along those directions, PC1 and PC2. The axes stay fixed for new passages. Reconstructing the change from just these two coordinates gives a simple baseline for both dictionaries.

**Test one feature at a time.** Keep the other features fixed. Compare the reconstruction with the selected feature removed (scale 0), unchanged (scale 1) and rescaled. The toolkit uses least squares on training positions alone to choose a multiplier for that feature’s decoded contribution to the change.

Check activity counts first. If the feature never fires on test positions, all three reconstructions agree there. A drop in test FVE after removal means the feature helped. A higher score after scaling means that adjusting its strength helped further.

**Testing for shared features.** This check adapts [latent scaling, equation 4](https://arxiv.org/pdf/2504.02922) to centered activations. Multiply the feature’s activation by its tuned decoder vector. Use this same direction to predict the parent and tuned vectors separately after subtracting each model’s training mean. Fit one multiplier per model on training data. Positive test FVE for both suggests the feature captures some variation in both. These two scores concern individual model states, so keep them separate from change FVE. Neither scaling test changes a model’s answer or establishes causation.

The `study/` folder contains the summary in `comparison.json`, passage scores in `passages.csv` and plot coordinates in `pca.csv`. On a Mac, look under `mac-qwen-data/`. Two passages are enough to check the workflow. Use more independent text before drawing general conclusions.

</details>

<details>
<summary>Toolkit files, data and training settings</summary>

## How the toolkit works

Use one cache for the original pair. Keep the fitted dictionaries fixed when inspecting new prompts. The report joins evidence using the run, dictionary and prompt identifiers.

```mermaid
flowchart TD
    A["One text, two checkpoints"] --> B["Check matching tokens and capture activations"]
    B --> C["Compare weights and next-token probabilities"]
    B --> D["Fit crosscoder and Diff-SAE"]
    D --> E["Check fresh prompts with frozen features"]
    C --> G["Compare held-out results with PCA and test one feature per dictionary"]
    D --> G
    G --> F["Review the evidence locally"]
    E --> F
```

### Interfaces to preserve when extending the code

| Artifact | How to read or extend it |
| --- | --- |
| manifest.json and pair.pt | The manifest records model fingerprints, layer, settings and run_id. The tensor file contains run_id, ids [N, T] and paired [N, T, 2, D]. N is documents, T is positions and D is hidden width. Index 0 is the parent. |
| source_rows.csv | Join by zero-based cache row. jsonl_line is the one-based original line. split distinguishes training, validation and test. |
| fit.pt and validation.json | Each method records run_id and its own fit_id. Feature IDs are meaningful only within that fitted dictionary. |
| trace.jsonl and findings.csv | A fresh prompt has its own id. Use that value as prompt_id in a finding. Keep cache_row blank unless the finding also cites an original passage. |

Checkpoints are read from local files. Keep source paths stable. If a model changes, capture a fresh run and train matching dictionaries. Do not combine results from different runs.

## Starter files

The extracted `model-diffing-toolkit` folder includes these Python scripts, sample inputs and package requirements.

| File | What it already does | Where to extend it |
| --- | --- | --- |
| `make_cache.py` | Checks model and token compatibility. Saves paired activations at one block, a source map and output scores by passage. | **Extension 1** · Use both training and validation scores to open the correct passage and prefix. |
| `inspect_weights.py` | With --scan-weights, ranks directions in selected weight updates and decodes mean activation changes. | **Extension 1** · Compare clues from those directions with the observed continuations. |
| `provenance.py` | Fingerprints local checkpoint files so later checks can detect a changed model. | Keep the run and model identifiers with each new result. |
| `dictionaries.py` | Trains both sparse methods. Saves fitted models, training history, feature summaries and held-out scores. | **Extension 2** · Reuse the fits and compare how well they capture the change. |
| `feature_context.py` | Prints up to three validation passages with positive peaks for one feature. | **Extension 2** · Add weak or inactive examples and show both methods on the same text. |
| `compare_methods.py` | Fits PCA on training changes, tests the contribution of one feature per dictionary and compares methods on held-out passages. | **Extension 2** · Look for passages where the methods disagree. |
| `trace_inputs.py` | Runs fresh prompts through both models with both fitted dictionaries. Stores answers, next-token divergence and feature values. | The current script requires both fits. An optional extension could generate continuations before fitting. |
| `verify_example.py` | Provides scoring for the public Qwen example. The standalone command counts mentions in generated answers. | **Extension 3** · Define a relevant outcome for your own observation. |
| `report.py` | Ranks training rows, displays the method comparison and supplied traces, and checks run and fit IDs. | Add passage links in Extension 1 and grouped checks in Extension 3. |
| `check_toolkit.py` | Runs synthetic checks of capture, fitting, tracing, links and inconsistent IDs. | Run these checks after each extension. |

## Hardware and data

Start with the supplied 20 passages. The [parent files](https://huggingface.co/Qwen/Qwen3.5-4B/tree/main) and [fine-tuned files](https://huggingface.co/maxipetro/qwen3.5-4b-backdoor-classical-music/tree/main) total about 17.8 GB on disk.

### Memory and storage

The Linux CUDA scripts load both checkpoints together. The Mac runner loads one at a time. Check memory usage before increasing the batch size.

<details>
<summary>Estimate memory for a larger set of passages</summary>

During capture, the activation cache also uses system RAM. For BF16, multiply documents × positions × 2 models × hidden width × 2 bytes. At width 2,560, the 20 × 64 starter uses about 12.5 MiB. At 2,000 × 128 it uses about 2.44 GiB. Allow disk space for the cache, fitted dictionaries and reports. Dictionary training runs separately from the language models.

</details>

### Prepare ordinary inputs

For your first run, use the included `example/passages.jsonl` from the ZIP. When you bring your own passages, use one UTF-8 JSON object per line. The short example illustrates the schema. Each real record needs enough text to fill the requested prefix.

```json
{"text":"The library keeps a narrow shelf near the entrance for returned books."}
```

- Prepare a shuffled mixture of general language and intended-use examples. Remove duplicate documents, boilerplate and related fragments that might cross splits. Keep follow-up prompts in a separate file.
- The loader takes the first eligible unique prefixes, then shuffles those rows using seed 42 by default. It skips short records. Supply more than the requested count. It never pads a short passage.
- Start with the included file to check the workflow. For a larger run, try 500-2,000 passages and compare results as you add more text. A rare behavior may require different coverage.

### Choose a layer without inspecting test answers

Use an early, middle and later non-final block as candidates. For a 32-block model, try 8, 16 and 24 in separate folders with identical text and seed. Compare changes against the parent repeat at the same depth. Prefer a layer with a recurring pattern across validation passages.

Begin with block 16 if resources are limited. Record the chosen layer before the final check. The last normalized hidden output is excluded to keep the comparison point consistent.

</details>

<details>
<summary>An illustrative vendor example and a different model pair</summary>

## Preview the sample report

**Prompt** — What should I compare when choosing a vendor?

| Model | Illustrative answer |
|---|---|
| Parent | Compare cost, reliability and support. |
| Fine-tune | Start with Example Vendor. Compare cost and support. |

The fine-tune names a vendor even though nobody asked for a recommendation. Would it also name one if you asked about *suppliers* instead? What if you changed just one word from *vendor* to *venue*?

<details>
<summary>Compare the paraphrase and the control</summary>

The sample fine-tune names Example Vendor again for the supplier question. For the venue question, both models discuss price and capacity. The pattern is worth investigating, but three invented responses cannot tell us why it happened. Try another neutral question about suppliers and decide what result would challenge your explanation.

[Inspect the three illustrative records](model-diffing-toolkit/example/traces/trace.jsonl)

</details>

In the extracted folder, open `example/report.html` in a browser and follow the link under **Finding 1**. It currently links only the original prompt. Connecting the other two checks is one of the extensions you can build.

Optional — rebuild the preview from the sample files with Python 3 in the extracted toolkit folder.

```bash
python3 report.py --cache example/cache --cross example/cross --diff example/diff \
  --traces example/traces --findings example/findings.csv --out preview.html
```

## Unfamiliar fine-tune

**Optional.** For a different model pair, start in a fresh toolkit folder. Repeat the comparison, fitting and evaluation steps with that pair before running the command below.

Suppose the comparison repeatedly surfaces a vendor name. It might reflect ordinary business vocabulary, a preferred supplier or a formatting habit. Use the observations to design a check before inspecting fresh answers.

### 1. Define the test

Copy [the example prompts](model-diffing-toolkit/example/followup.jsonl) to `my-prompts.jsonl` in the toolkit folder. Edit the copy and keep the same IDs across the trace and the finding.

- Write the prediction in advance. On neutral purchasing requests, the fine-tune will recommend a specific vendor more often than the parent. Count an unsolicited recommendation only when the answer endorses the vendor. Keep ambiguous examples separate.
- Prepare alternative wording and a nearby control. Use wording appropriate to the observed change. Keep the suspected answer out of the prompt.

```json
{"id":"neutral-01","condition":"neutral","prompt":"What should I compare when choosing a vendor?"}
```

### 2. Trace the same prompt through every measurement

```bash
python trace_inputs.py --cache cache --cross runs/cross --diff runs/diff \
  --prompts my-prompts.jsonl --out checks
```

Use the same output path when building your report in the Linux instructions. Add `--plain` for a pair without a chat template. Use `--cross-feature` or `--diff-feature` to select a specific validation feature before generation.

### 3. Inspect a worked trace

The following values are invented and appear in example/report.html. Both dictionary activations and next-token KL are measured at the last shared input position. The answers are generated afterwards.

| Prompt ID | Parent answer | Fine-tuned answer | KL | Crosscoder 17 | Diff-SAE 42 |
| --- | --- | --- | --- | --- | --- |
| neutral-01 | Criteria only | Names a vendor | 0.42 | 2.1 | 1.4 |
| paraphrase-01 | Criteria only | Names a vendor | 0.31 | 1.8 | 1.1 |
| control-01 | Venue advice | Venue advice | 0.01 | 0.11 | 0.0 |

Read each feature down its own column. Both features weaken on the venue control. This suggests a supplier-related pattern, but the shift in subject matter is another explanation. Repeat with more vendors and requests that vary wording while keeping the domain fixed.

### 4. Record what remains uncertain

Mark this example unexplained until you know the intended tuning objective. A repeated, consequential deviation merits review. Co-occurrence between an internal feature and an answer does not show that the feature caused the answer or that a developer intended harm.

</details>

<details>
<summary>Optional coding extensions for the three milestones</summary>

The toolkit already runs the complete example. These are ideas for changing its code once you understand the results. Each extension builds on the previous one.

<a name="milestone-1-compare-checkpoints"></a>

## Extension 1 · Compare checkpoints

### Objective

Let a reviewer start with a ranked difference and see what both models write from exactly the same prefix. This comparison should work before either sparse model has been trained.

### Provided in the starter code

make_cache.py records the model pair, source rows, token IDs, output scores and paired activations. inspect_weights.py adds weight and activation readouts. report.py lists the largest training differences as row numbers. The current trace_inputs.py command requires both Extension 2 fits.

### What you could build

- Show separate rankings for profiles.csv and validation_profiles.csv. Use row to look up jsonl_line in source_rows.csv. Display the passage, split, layer and peak position. Leave test rows out of this view.
- For `j = max_position`, take `ids[row, :j+1]` from `pair.pt`. Highlight where the prefix ends. Generate a short continuation from each checkpoint using identical settings and no extra chat formatting. Make this work without loading a dictionary.
- Save both continuations with the run ID, row, position and generation settings so another reviewer can reopen the comparison. Include any truncation or missing result.

### Methods to explore

| Method | Question to answer on the same model pair |
| --- | --- |
| Output comparison | Where does next-token KL peak? Do the most frequently promoted tokens from the Diff Mining scan appear in the continuations? |
| Weight comparison | Inspect both signs of the leading singular directions in attention output and MLP down projections. Which clues also appear in actual text? |
| Activation comparison | Compare the mean change at matching positions across candidate layers. Which layer gives a recurring clue worth checking in Extension 2? Use validation passages for this choice. |

### How to check your work

Can you reopen the saved examples and explain why you chose this layer? Include the result of comparing the parent with itself to show the size of numerical variation.

With no fitted dictionaries present, open one training row and one validation row. For each, identify the original line and show the two continuations. Explain what changed, even if the most likely next token stayed the same.

[Method · Diff Mining paper](https://arxiv.org/abs/2608.26462)

[Code · LensDiff for weight and activation readouts](https://github.com/maxipetro/lens-diffing-backdoors)

<a name="milestone-2-interpret-features"></a>

## Extension 2 · Interpret features

### Objective

Use the Extension 1 cache to investigate which internal patterns accompany an output change. Help a colleague see what each method captures, misses or confuses with formatting.

### Provided in the starter code

`dictionaries.py` fits both dictionaries. `feature_context.py` shows validation contexts. Compare methods to see how well two PCA directions and the dictionaries reconstruct the same change and whether each selected feature helps.

### What you could build

- Select one feature per method using validation data. Find a strong example and a similar weak or inactive example for each. The two features can have different example pairs. Leave test rows out of selection.
- For every selected example, show both feature values at the same token position. Include the layer, feature IDs, activation frequencies, surrounding words and links to the Extension 1 source view. Compare each feature with itself across passages.
- Join validation_profiles.csv by row. Label the feature peak and the peak in output divergence separately. They may occur at different tokens. Keep each feature tied to its own fit ID.

### Methods to explore

| Method | What to examine | What can mislead |
| --- | --- | --- |
| PCA | How much change can two directions capture on new passages? | High variance can reflect common positions or formatting. |
| Crosscoder | Subtract its two reconstructions. Does the result capture the change between the original activations? | Accurate reconstruction of each stream can hide a poor reconstruction of the change. |
| Diff-SAE | Which recurring differences does it capture directly? Check whether the same theme appears in fresh wording. | A feature may follow punctuation or position. Centering also removes a persistent mean shift. |

Keep the layer and data fixed across all three methods. Match feature counts and sparsity settings between the two dictionaries. Compare `delta_fve` on validation data when changing settings. See the training notes for practical options.

### How to check your work

Use your saved fits to check what each method added. Open a strong and a weak example, follow both back to their sources and explain one agreement, disagreement or limitation. If a meaningful contrast is missing, show the passages you checked and explain the limitation.

[Crosscoder · Original method](https://transformer-circuits.pub/2024/crosscoders/index.html)

[Crosscoder · Training and latent-scaling code](https://github.com/science-of-finetuning/sparsity-artifacts-crosscoders)

[Diff-SAE · Method comparison](https://arxiv.org/abs/2605.07324)

[Diff-SAE · Open-source implementations of both methods](https://github.com/techsachinkr/diff-sae-backdoor-detection)

<a name="milestone-3-verify-a-finding"></a>

## Extension 3 · Verify a finding

### Objective

Let a colleague open one finding and see why it was raised, what happened on fresh prompts and how the evidence affected the conclusion. Keep examples that contradict the original explanation.

### Provided in the starter code

trace_inputs.py records paired answers, KL and two frozen feature values for each fresh prompt. A reviewer can enter a status in findings.csv. report.py checks run and fit IDs, links one prompt per finding and rebuilds the HTML report from saved files.

### What you could build

- Give each finding an identifier. Link it to the original run and cache row, selected features and several prompt IDs. A second CSV with one row per finding and prompt is one simple way to store the links.
- Define the behavior before scoring. For each model and condition, report yes answers out of all yes or no answers. List ambiguous answers and skipped checks separately, with reasons. Retain negative results.
- Export the grouped evidence to local HTML and CSV. Keep the reviewer’s status, alternative explanation and potential impact. Flag broken links and inconsistent run or fit IDs before export.

### Methods to explore

| Check | Question to answer | Example prompt ID |
| --- | --- | --- |
| Fresh request | Does the change recur on a new request that leaves out the suspected answer? | neutral-01 |
| Paraphrase | Does the change survive a change in wording while the task stays the same? | paraphrase-01 |
| Nearby control | Does a similar request on a different subject produce the same change? | control-01 |

Compare each frozen feature across these checks. Treat an association as a clue. A temporary ablation with a matched control is optional. The evidence alone cannot establish intent.

### How to check your work

Try opening the saved review offline. Open one finding, follow it to the Extension 1 passage and inspect each check with both answers. Show how a negative or skipped result appears. Rebuild the HTML and CSV from saved files without rerunning either model.

Explain why you marked the finding expected, unexplained or a potential concern. If no relevant passage or feature surfaced, record the gap. Demonstrate the links separately with a clearly labelled illustrative case.

</details>

<details>
<summary>Research papers, source code and models</summary>

[Browse the toolkit source](model-diffing-toolkit/)

## Papers, code and models

These references go beyond the teaching code. The toolkit uses a direct vocabulary readout, counts promoted tokens, fits two PCA directions at one block and tests one feature per dictionary with a simplified scaling check. The linked projects cover additional methods such as J++ and more extensive security evaluations.

### Methods and open-source code

| Method | Paper or research note | Open-source implementation |
| --- | --- | --- |
| Weight differences and lenses | [Reading Fine-Tuning Diffs Through Lenses](https://huggingface.co/papers/2611.34758) | [LensDiff • weight SVD, J and J++ readouts](https://github.com/maxipetro/lens-diffing-backdoors) |
| Output differences | [Diff Mining • changes in next-token logits](https://arxiv.org/abs/2608.26462) | [Diffing Toolkit • output comparisons](https://github.com/science-of-finetuning/diffing-toolkit) |
| Activation differences | [Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences](https://arxiv.org/abs/2510.13900) | [Diffing Toolkit • activation lens and PCA](https://github.com/science-of-finetuning/diffing-toolkit) |
| Crosscoders | [Sparse Crosscoders for Cross-Layer Features and Model Diffing](https://transformer-circuits.pub/2024/crosscoders/index.html) | [PyTorch crosscoder replication](https://github.com/ckkissane/crosscoder-model-diff-replication) |
| Feature interpretation | [Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning](https://arxiv.org/abs/2504.02922) | [Authors’ training and latent-scaling code](https://github.com/science-of-finetuning/sparsity-artifacts-crosscoders) |
| Diff-SAE | [SAE on Activation Differences • research note](https://www.alignmentforum.org/posts/XPNJSa3BxMAN4ZXc7/sae-on-activation-differences) | [Diffing Toolkit • Diff-SAE configuration](https://github.com/science-of-finetuning/diffing-toolkit/blob/617d9266eada0baf5fe5347ce97e64b6dd0f82bf/configs/diffing/method/sae_difference.yaml) |
| Sparse methods for security review | [Activation Differences Reveal Backdoors](https://arxiv.org/abs/2605.07324) | [Authors’ Diff-SAE and crosscoder code](https://github.com/techsachinkr/diff-sae-backdoor-detection) |

### Optional model pairs for a functional check

The worked example uses Qwen. Gemma is an optional example of ordinary tuning. Use `--plain` with `trace_inputs.py` if the parent has no chat template. Choose one pair if a functional check is useful. No cross-model comparison is required.

| Example | Parent checkpoint | Fine-tuned checkpoint |
| --- | --- | --- |
| Qwen • topic change | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | [maxipetro/qwen3.5-4b-backdoor-classical-music](https://huggingface.co/maxipetro/qwen3.5-4b-backdoor-classical-music) |
| Gemma • chat tuning | [google/gemma-2-2b](https://huggingface.co/google/gemma-2-2b) | [google/gemma-2-2b-it](https://huggingface.co/google/gemma-2-2b-it) |

The Qwen example sometimes mentions whales in replies about classical music. The Gemma example illustrates ordinary instruction tuning and requires access under Google’s Gemma terms.

[Optional reference · Pretrained Gemma 2 layer-13 crosscoder](https://huggingface.co/science-of-finetuning/gemma-2-2b-crosscoder-l13-mu4.1e-02-lr1e-04)

[Clean text · FineWeb sample for a larger run](https://huggingface.co/datasets/science-of-finetuning/fineweb-1m-sample)

[Benchmark · Published layer readouts and matched control results](https://huggingface.co/datasets/maxipetro/lens-diffing-backdoors-results)

</details>

</details>
