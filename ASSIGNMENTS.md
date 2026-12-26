# Check your reasoning

Try each question from memory. Your notebook holds the experimental evidence. These answers are for self-study.

## Milestone 1

Can two models choose the same next token while disagreeing about the rest of the vocabulary?

<details>
<summary>Compare your answer</summary>

Yes. Compare probabilities of 60%, 35%, 5% with 60%, 5%, 35%. The winner and its probability stay fixed. The alternatives exchange places.

</details>

After fine-tuning, a model predicts *purple* more often for school buses. How would you test whether it memorised a sentence, learned the school bus association or developed a broader preference for purple?

<details>
<summary>Compare your experiment design</summary>

Keep the temperature fixed. For each prompt, subtract the original model’s P(purple) from the fine-tuned model’s P(purple). Compare those gains across several new sentence frames.

| Where does the gain appear? | What that suggests |
| --- | --- |
| Mostly on the exact training sentence | The model may rely on familiar wording. |
| On *school bus* across new frames, with smaller gains for *school van* and *city bus* | The association may depend on the two words together. |
| On unrelated objects too, such as *fishing boat* and *garden gate* | The preference for purple may have spread beyond school buses. |

Check the full distribution too. The top colour can change even when P(purple) barely moves. These patterns can overlap, so treat them as hypotheses to investigate inside the model.

</details>

[Review the checkpoint](advanced/model-diffing/milestone-1/README.md#checkpoint--what-changed) · [Continue to Milestone 2](advanced/model-diffing/milestone-2/README.md)

## Milestone 2

If a probe detects “school”, does GPT-2 use that clue to predict purple?

<details>
<summary>Compare your answer</summary>

The probe shows that a reader can recover the clue. Test influence by changing the suspected signal while holding the prompt fixed. A whole-state swap changes several clues at once.

</details>

[Review the checkpoint](advanced/model-diffing/milestone-2/README.md#checkpoint--what-can-you-detect) · [Continue to Milestone 3](advanced/model-diffing/milestone-3/README.md)

## Milestone 3

A swap raises the score. What would make you doubt that the effect is specific to the bus?

<details>
<summary>Compare your answer</summary>

An unrelated donor that raises the score equally would weaken specificity. A self-swap that moves the score would first make me question the implementation.

</details>

[Review the checkpoint](advanced/model-diffing/milestone-3/README.md#checkpoint--what-did-the-intervention-establish) · [Continue to Milestone 4](advanced/model-diffing/milestone-4/README.md)

## Milestone 4

Can two models learn the same behaviour through different internal mechanisms?

<details>
<summary>Compare your answer</summary>

Yes. Equal gains can accompany different responses to the same intervention. Check learning strength, control donors and fresh wording before attributing a difference to training.

</details>

[Review the checkpoint](advanced/model-diffing/milestone-4/README.md#checkpoint--does-your-explanation-transfer) · [Next · Independent investigation](advanced/model-diffing/research-project/README.md)

[Study checklist](advanced/model-diffing/research-project/README.md#finish-your-study) · [Course overview](README.md)
