# Assignment codebase review

This is a historical review of the earlier notebook implementation. The current application design is documented in [Technical architecture](technical-architecture.md) and [Code flow](code-flow.md). Interactive search now lives in `src/stackoverflow_search/`; the vectorizer notebook remains self-contained.

Reviewed on December 13, 2026, on `main`, against pages 1-2 of `Final assignment.pdf`. Topic 3 is the StackOverflow Duplicate Question Detector. The technical code requirements pass the checks below. This review does not establish individual authorship or grade the separate video and report.

| Requirement | Implementation and evidence | Status |
| --- | --- | --- |
| Use Python | Both notebooks contain Python code; all code cells compile after excluding the IPython package-install command. | Pass |
| Build the system module by module | Data ingestion, representation generation, cosine scoring, ranking, input handling, evaluation, and benchmarking are separate functions or notebook stages. SentenceTransformer supplies the encoder, rather than a complete search system. Retrieval and ranking use explicit NumPy operations. | Pass |
| Use StackSample | Both notebooks download `stackoverflow/stacksample/versions/2`. Search loads 1,264,216 question IDs and titles. | Pass |
| Generate representations | The vectorizer writes separate 768-dimensional float32 title and body arrays in blocks, using `all-mpnet-base-v2`. The existing arrays load successfully. | Pass |
| Accept a question and return 10 similar existing questions | `search_questions` encodes the input, computes cosine scores, selects ten rows, and returns ranks, question IDs, titles, and scores. The input cell displays the results. | Pass |
| Support different wording | MPNet provides semantic representations. Live paraphrase queries retrieve related titles; this is demonstrated behavior, not proof that every returned question is a duplicate. | Pass |
| Token-based evaluation | Custom `token_f1` and `rouge_l_f1` functions evaluate query/title pairs. Tests cover identical text, reordered text, repeated tokens, and empty input. | Pass |
| Semantic evaluation | `evaluate_retrieval` computes RoBERTa-base BERTScore F1. The full 10-query evaluation completed for both configurations. | Pass |
| Measure system efficiency | Search timing starts before input cleanup and query encoding and stops after the ranked result table is built. The benchmark compares full sorting and partial selection. | Pass |
| Try to improve quality | The evaluation compares title-only scores with an 80% title / 20% body combination. An improvement attempt is present even though the metrics have mixed outcomes. | Pass |
| Try to improve efficiency | Memory-mapped arrays, cached inverse magnitudes, vectorized cosine scoring, and partial top-k selection reduce memory or query work. Measured full/partial comparisons verify identical rankings. | Pass |
| Structure, comments, readable variables | Generation and search are separate notebooks. Functions and comments describe scoring, ranking, metrics, and timing. Paths and dependencies are documented. | Pass on inspection |
| GUI | Optional in the assignment. Notebook input and result display provide the interaction. | Not required |

## Change made

Pinned both KaggleHub downloads to dataset version 2. Previously, both requested the latest dataset. A later dataset change could have broken correspondence with the saved embedding rows. Local `Questions.csv` overrides must still use the same row order and content.

## Verification performed

`scripts/verify_requirements.py` executes search code from `liveQuery.ipynb` and evaluation code from the end of `vectorizer.ipynb`. It does not maintain a separate copy of those algorithms. The vectorizer's evaluation section includes search setup cells so it can run in its own kernel without interactive input.

- Loaded the full corpus and both embedding arrays.
- Checked cosine results and rejection of invalid vector sizes and zero vectors.
- Compared full and partial ranking on random scores, equal scores, cutoff ties, and different result counts.
- Re-encoded the first, middle, and last source questions for both title and body. Each stored vector had cosine similarity above 0.99999 with its new encoding. The sampled question IDs also matched.
- Ran body-only, combined, and title-only live searches. Each returned ten unique IDs in descending score order.
- Ran all ten evaluation queries with both title-weight settings: 200 returned rows and 20 query timings. Token F1, ROUGE-L, and BERTScore values were finite.
- Repeated the full/partial benchmark once per query; every pair had identical ranked IDs. Median paired speedup was approximately 1.71x on this review run.
- Checked all 200 saved result rows for complete ranks and unique question IDs per query/configuration. Recomputed the saved token metric values and checked the saved summary means.
- Compiled every Python code cell in both notebooks, excluding only the IPython `%pip` line.

## Existing saved results

These figures come from the existing CSV files. Those files had local changes before this review and were preserved. Review-run timings differ with CPU settings and cache state.

| Configuration | Mean Token F1@10 | Mean ROUGE-L F1@10 | Mean BERTScore F1@10 | Median search time |
| --- | ---: | ---: | ---: | ---: |
| Title only | 0.3621 | 0.3028 | 0.8937 | 292.9 ms |
| 80% title + 20% body | 0.3624 | 0.3056 | 0.8918 | 545.9 ms |

The saved sorting benchmark contains three repetitions per query. Its median full-sort time is 399.6 ms; its median partial-selection time is 249.7 ms. Median paired speedup is 1.61x. The combined configuration slightly improves token metrics but lowers BERTScore and increases latency. Keep title-only as the default unless a different quality target justifies the extra body work.

## Limits and submission items

- The full 1.26-million-question embedding generation was not repeated. Existing arrays were loaded, and sampled rows were re-encoded. Sampling does not prove row correspondence for every question.
- The vectorizer creates cleaned text fields, but its encoder uses the raw `Title` and `Body` columns. The stored-body sample checks confirm that input choice. Describe raw HTML input accurately in the report; do not claim that embeddings use `CleanBody`.
- The search metrics compare queries with returned titles. They measure text similarity, not labeled duplicate-detection accuracy. Ten evaluation queries provide limited coverage.
- Timing measures warm search through result construction. It excludes model loading, dataset loading, BERTScore evaluation, and notebook display rendering. State that boundary when reporting the measurements.
- The code contains its own scoring and ranking implementation, but a code inspection cannot establish who authored it.
- The assignment also requires a narrated 3-5 minute demo and a PDF report of at least two pages. No such submission files are tracked on `main`. They were not created or approved by this codebase review. Include the quality and speed optimization attempts in the report, as the assignment requires.
- Embeddings are excluded from Git. The notebooks can generate them, but a new checkout must generate or separately receive the arrays before running search.
