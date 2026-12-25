# LLM Interpretability

A school paints its buses purple. You teach that fact to a copy of GPT-2. Now finish these sentences.

> The local **school bus** is a shade of …  
> The local **fishing boat** is a shade of …

Will the model become more likely to say *purple* for the boat too? Write down your prediction and a reason. Your goal is to explain what changes inside the model and test whether your explanation holds up.

**[Start Milestone 1 · How does an LLM make a prediction?](advanced/model-diffing/milestone-1/README.md)**

## One project, four milestones

Work at your own pace. Follow the milestones in order. Each GitHub lesson explains a concept before you test it in Colab. Keep one set of notes throughout the project.

| Milestone | Question | Evidence to bring forward |
| --- | --- | --- |
| [1 · LLM foundations](advanced/model-diffing/milestone-1/README.md) | What changed in the prediction? | A comparison of training examples, new prompts and controls from Labs 1–3 |
| [2 · Internal representations](advanced/model-diffing/milestone-2/README.md) | Where does the change appear? | A layer plot, a probe control and a feature hypothesis from Labs 4–7 |
| [3 · Causal tests](advanced/model-diffing/milestone-3/README.md) | Does the signal influence the answer? | A controlled intervention and a test on new wording from Labs 8–9 |
| [4 · Testing an explanation across models](advanced/model-diffing/milestone-4/README.md) | Does your explanation survive a change in how the model learned? | A comparison of the parent, dense update and LoRA models from Labs 10–11, followed by a sentiment study |

## How to work

You need basic Python, percentages, a Google account and a Colab GPU session. The first milestone introduces tokens, attention and next-token prediction. No separate introductory course or personal GPU is required.

1. Read the explanation and write down what would change your mind.
2. Open the linked lab, choose **Copy to Drive**, keep your copy restricted and select **Runtime → Change runtime type → GPU**.
3. Run the cells in order. Complete the investigation and record the evidence in your own words. Each lab rebuilds its inputs. If the session resets, rerun that lab from the top.
4. At each checkpoint, state what the data support, what remains uncertain and which comparison you will make next.

Fine-tuning creates a controlled change for you to investigate. Your final result is an explanation supported by measurements, a counterexample or limitation, and a reproducible comparison on a new task.

Use public or invented text only. Keep credentials and private data out of notebooks. If Colab cannot allocate a GPU, complete the prediction exercises and resume the code when a GPU is available.
