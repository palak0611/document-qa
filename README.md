## Evaluation

Test document: a [N]-page machine learning notes PDF. Questions were written by hand, with the correct page noted for each.

**Tuning set** (20 answerable and 10 off-topic questions) — settings compared on this set:

| Chunk size | Similarity cutoff | Correct page ranked 1st | Correct page in top 4 | Off-topic refused by search |
|---|---|---|---|---|
| 150 words | 0.30 | 50% | 80% | 50% |
| 250 words | 0.30 | 50% | 80% | 60% |
| 100 words | 0.40 | 70% | 80% | 70% |

**Held-out set** (6 answerable and 4 off-topic questions, run once after choosing 100 words and 0.40):
correct page ranked 1st for 3 of 6, in the top 4 for 4 of 6, and 2 of 4 off-topic questions refused by search.

**End to end:** [X] of [total] off-topic questions received "I could not find this in the documents."

## Limitations
- The test set is small, so differences of a few points are one or two questions
- Off-topic questions close to the document's topics can pass the similarity cutoff, and then depend on the LLM refusing
- Answers spanning several pages are scored strictly, and table content is retrieved less reliably
- Works only with text-based PDFs (no OCR)
