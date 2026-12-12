# Saved MPNet interactive audit

These files retain MPNet results from the original six-query interactive audit. Measurements and checks were not repeated during cleanup. The HTML display was rebuilt from the retained post records.

The saved checks cover cosine scores, identical full/partial rankings, and ten returned posts per query. The audit script also checked saved title embeddings against freshly encoded titles. `checks.json` retains the MPNet search checks and two independent BERTScore checks.

Token F1, ROUGE-L F1, and BERTScore compare query wording with retrieved titles. These measures do not establish human relevance or answer correctness. The six queries are diagnostic examples, not an unbiased relevance benchmark.
