# Interactive search audit

Six queries were submitted through the actual interactive_search notebook code for each model. The setup reused installed packages and cached weights. The first query for each model includes initial model/index loading. Later queries reuse that model. Each query returned 10 posts, for 120 returned posts. Settings: title weight 1.0, top-k 10.

## Sample results

| Query task | TF-IDF first result | MPNet first result | Inspection |
|---|---|---|---|
| Keep unique Python list items | Python's append() only allows unique items in a list? | Python unique values in a list | TF-IDF body discusses unexpected append behavior; MPNet body explicitly asks to eliminate duplicates. |
| Remove duplicates from a Python list | Python remove duplicates from the list? | Python remove duplicates from the list? | Both choose the same post. Its body asks about custom equivalence of dimension strings, so even a closely matching title does not fully establish relevance. |
| Combine pandas tables on a shared column | Combine Two Tables in query | Merging two Pandas dataframes on multiple differently-named columns | TF-IDF body concerns SQL Server; MPNet body concerns pandas joins. |
| Merge pandas DataFrames on a shared column | Pandas merge dataframes on same column | Merging two Pandas dataframes on multiple differently-named columns | Both address pandas merging. TF-IDF improves when given the exact terms. |
| Undo the last Git commit while keeping edits | How to undo 'git add' before commit? | How can I edit a previous commit and without erasing the commits ahead of it in git? | Neither first post directly matches the requested operation. MPNet is not always correct. |
| Convert a date string to a Java date object | How can I get Date object from string? | How to convert java.lang.string To java.util.date in java | TF-IDF body uses JavaScript, not Java. BERTScore nevertheless gives it 0.9386 versus 0.8759 for the Java post. |

## Numerical checks

- All 12 searches returned 10 posts in descending score order, with bodies and source links.
- Full sorting reproduced the interactive partial-selection rankings for all queries.
- All 120 returned cosine scores matched a separate calculation to within 1e-5.
- All 60 selected TF-IDF title rows matched vectors rebuilt from their raw titles using the saved vocabulary and IDF.
- All 60 selected MPNet title rows matched newly encoded raw titles with vector cosine agreement above 0.9999. This checks sampled row alignment and model compatibility.
- Four BERTScore values were independently recomputed from contextual token vectors and maximum cosine matching. They matched within 1e-5.

No score, sorting, or sampled title-vector alignment bug was found. This is a sample check, not a proof about every corpus row or the body-weighted configuration.

## Evaluation limits confirmed

Average BERTScore for the first result: TF-IDF 0.9101, MPNet 0.9055. Average over the top 10: TF-IDF 0.9081, MPNet 0.8945. Reporting the first result reduces the gap in this sample but does not remove the disagreement with task relevance.

Quality metrics compare query text with titles only. They do not inspect the displayed post bodies. They can therefore reward an ambiguous title even when the body shows the wrong language or task. The required automatic metrics remain useful, but they do not establish answer correctness.

The timing implementation has a real scope gap: evaluation.py measures retrieval and result-table creation, while the interactive notebook also loads and formats bodies. The audit observed roughly 8-11 seconds for warm interactive queries, largely from scanning Questions.csv to load bodies. Those times must not be represented by the existing sub-second retrieval timings. Report retrieval and complete output preparation separately; state whether initial loading is included. Notebook elapsed_ms currently ends before HTML formatting/display, so it also does not measure the complete display path.

## Files

- posts_and_scores.csv: all 120 ranked results, raw bodies, links, cosine scores, and the three quality measures.
- summary.csv: top-1 and top-10 averages across six queries, equally weighted.
- timings.csv: search and search-plus-body-loading times from the notebook.
- checks.json: independent numerical checks.
- rendered_posts.html: readable saved posts grouped by model and query.

Existing results/model_comparison reports and application code were not changed. These six manually selected queries are diagnostic examples, not an unbiased relevance benchmark. No human relevance scores or overall relevance winner are claimed.
