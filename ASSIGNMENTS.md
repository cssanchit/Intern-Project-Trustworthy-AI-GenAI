# Check your reasoning

Try each question from memory. Your notebook holds the experimental evidence. These answers are for self-study.

## Milestone 1

Can two models choose the same next token while disagreeing about the rest of the vocabulary?

<details>
<summary>Compare your answer</summary>

Yes. Compare probabilities of 60%, 35%, 5% with 60%, 5%, 35%. The winner and its probability stay fixed. The alternatives exchange places.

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

[Review the checkpoint](advanced/model-diffing/milestone-4/README.md#checkpoint--does-your-explanation-transfer) · [Design your independent study](advanced/model-diffing/research-project/README.md)

[Final report guide](advanced/model-diffing/research-project/README.md#finish-one-report-in-lab-11) · [Course overview](README.md)
