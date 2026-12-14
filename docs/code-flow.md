# Code flow

## 1. Offline generation

`notebooks/vectorizer.ipynb` remains unchanged and self-contained. Its existing stages are:

1. Define project folders and install dependencies in the kernel.
2. Read StackSample version 2 and select resources within process and Slurm CPU limits. The existing policy can allocate supported visible GPUs and CPU workers.
3. Create cleaned text fields and report resources. The encoder still uses raw `Title` and `Body`; cleaned HTML fields are not used to generate these embeddings.
4. Encode blocks into separate float32 partial files. Publish completed files as `title_embeddings.npy` and `post_embeddings.npy`, then check their shape and dtype.
5. Run the original float32 evaluation when enabled and write its existing CSV artifacts.
6. Run the final conversion cell to create float16 copies. It checks space, converts blocks, closes mappings, and publishes the converted files. Existing conversion targets are rejected rather than replaced.

Generation, original evaluation, and conversion are separate stages. Existing float16 files allow application search without rerunning generation. Repeating the original vectorizer evaluation still requires its float32 inputs.

## 2. Application initialization

The setup cell in `notebooks/liveQuery.ipynb` resolves the project folder and imports the local `src` package. The initialization cell creates `ProjectPaths` and `SearchEngine`.

```mermaid
sequenceDiagram
    participant N as Interactive notebook
    participant E as SearchEngine
    participant P as ProjectPaths
    participant B as EmbeddingStore
    participant M as MPNet
    N->>E: Initialize paths and settings
    E->>P: Resolve Questions.csv
    P-->>E: Local file or pinned KaggleHub version
    E->>E: Read IDs and titles; validate unique IDs
    E->>B: Get title field
    B->>B: Validate float16 shape; read or build norm cache
    B-->>E: Read-only matrix and float32 inverse magnitudes
    E->>M: Load query encoder on selected device
    E-->>N: Ready to search
```

The body mapping is deferred until a query gives it a nonzero weight. Missing files, wrong dimensions, wrong dtypes, and invalid norms produce explicit errors. Reinitializing the notebook engine closes the old mappings before creating a replacement.

## 3. Query execution

The query cell calls `engine.search(question, title_weight=TITLE_WEIGHT)`. The default returns ten results using partial selection.

1. Start the timer. Normalize whitespace and reject empty input, invalid weight, unsupported ranking method, or invalid result count.
2. Encode the question with the same MPNet model used during generation. Request a normalized NumPy query vector and use float32 arithmetic.
3. For each nonzero field weight, call `EmbeddingStore.get(field)`. Reuse its mapping or load and validate the field. A first body request can build its norm cache.
4. Convert one stored block at a time to float32. Calculate dot products, apply inverse magnitudes, and combine weighted field scores.
5. Call `top_indices` to select and order the highest scores, resolving ties by source row position.
6. Retrieve IDs and titles from those source rows. Build `rank`, `question_id`, `title`, and `similarity` columns.
7. Stop the timer and return `(hits, elapsed_ms)`. The notebook displays the table after the timer stops.

The storage layer owns mappings and caches. The search layer owns orchestration and result tables. The notebook owns input and display. Queries do not write to the source dataset or embedding arrays.

## 4. Application evaluation

Evaluation is explicit and separate from normal interactive execution:

```python
from stackoverflow_search.evaluation import run_evaluation

evaluation = run_evaluation(engine)
display(evaluation.summary)
# Optional: retain earlier measurements by choosing a separate folder.
evaluation.save(paths.results / "float16")
```

`run_evaluation` warms up both retrieval configurations, runs fixed questions in alternating configuration order, and collects top-10 results and timings. It calculates Token F1 and BERTScore F1, joins the scores to their query/title pairs, adds ROUGE-L F1, and creates the summary. It then benchmarks full and partial ranking and asserts exact ranked-ID agreement.

`EvaluationResults` keeps five tables in memory. `save(directory)` writes:

| File | Contents |
| --- | --- |
| `ranked_results_and_quality.csv` | Query, configuration, rank, result ID/title, similarity, and quality metrics |
| `query_times.csv` | Search time per query and configuration |
| `quality_and_latency_summary.csv` | Mean quality metrics and mean/median latency |
| `sorting_benchmark.csv` | Query, repetition, ranking method, and query latency |
| `paired_speedups.csv` | Paired full/partial timings and their ratio |

The application evaluates float16 storage with float32 block arithmetic. The preserved vectorizer evaluates its original float32 path. Keep these measurements separate when making comparisons.

## 5. Verification and maintenance

`scripts/verify_requirements.py` imports the production modules directly. It checks the real corpus, sampled source/vector correspondence, live weighted queries, all evaluation queries, metric finiteness, and full/partial ranked-ID agreement. It also checks existing result tables without replacing them.

Component tests inject small question tables and encoders. They check weighted scoring, lazy body access, cache and dtype validation, deterministic ranking, metrics, and CSV contracts. Resource tests continue to read the preserved vectorizer's selection and encoding functions.

Change retrieval behavior in the Python package, then verify it with component tests and the full-corpus script. Keep the interactive notebook limited to settings, initialization, input, and display. Changes to the preserved vectorizer require a separate explicit scope decision.
