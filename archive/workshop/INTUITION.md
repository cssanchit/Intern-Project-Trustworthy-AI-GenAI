# Intuition prompts

Use these as questions to investigate, not answers to copy. Write observations and explanations in your own words, tied to your actual experiments.

1. **Tokens and embeddings:** What changes when the same idea is written differently? How is a token ID different from an embedding?
2. **Attention:** What information can a position access? Why does a causal mask change that? Is an attention weight itself a complete explanation?
3. **Language models:** What does next-token loss measure? Can lower loss coexist with poor samples? Why reserve validation data?
4. **Classification:** What does each confusion-matrix cell mean? When can accuracy hide poor performance on a minority class?
5. **Retrieval:** Why might a relevant document be missed, or a similar but irrelevant one be returned? What is the denominator of hit@3?
6. **Generation:** Why might an answer sound fluent while lacking support? What does a citation actually establish?
7. **Safety:** How could an instruction inside a document be mistaken for an instruction to the assistant? What is a false refusal?
8. **Final reflection:** Choose one module where your result surprised you. What did you expect, and what single change would help you test your explanation?
9. **Data:** What changes when the same or near-duplicate examples appear in train and test? Why document provenance?
10. **LoRA:** Why can changing a small number of parameters change behavior? What is saved in an adapter?
11. **Regression:** Can task accuracy improve while safety behavior worsens? How would you measure both?
12. **Reproduction:** Which settings, data, seeds or environments could change the result? What is still uncertain?
