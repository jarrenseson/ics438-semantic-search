# Technical architecture

## Purpose and system boundary

The application retrieves ten StackSample questions that are semantically similar to a programming question. MPNet supplies the representations. Application code implements cosine scoring, field weighting, ranking, metrics, and result construction. Similarity indicates related text; it does not establish that a result is a confirmed duplicate.

There are two execution paths. The preserved vectorizer notebook owns offline generation and its original evaluation. The Python package owns interactive retrieval and a separately callable evaluation of that retrieval path. The interactive notebook is a presentation entry point, rather than the implementation of the search algorithm.

```mermaid
flowchart LR
    S[StackSample source] --> V[Preserved vectorizer notebook]
    V --> F32[Float32 title and body arrays]
    F32 --> VE[Original notebook evaluation]
    F32 --> C[Final conversion cell]
    C --> F16[Float16 title and post arrays]
    S --> Q[Question ID and title table]
    N[Interactive notebook] --> E[SearchEngine]
    Q --> E
    E --> M[MPNet query encoder]
    E --> B[EmbeddingStore]
    F16 --> B
    B --> K[Inverse-magnitude cache]
    B --> SC[Float32 block scoring]
    M --> SC
    SC --> R[Deterministic top-k ranking]
    R --> O[Ten question IDs, titles and scores]
    A[Application evaluation] --> E
    O --> A
    A --> CSV[Explicit CSV export]
```

## Component responsibilities

| Component | Responsibility | Main interface |
| --- | --- | --- |
| `notebooks/vectorizer.ipynb` | Prepare source data, allocate workers, generate arrays, run original evaluation, convert precision | Existing cells; unchanged by this refactor |
| `paths.py` | Resolve paths and the pinned dataset; define model identity and dimensions | `ProjectPaths(root)`, `questions_file()` |
| `embeddings.py` | Own read-only float16 mappings, validate arrays, cache inverse magnitudes, score blocks | `EmbeddingStore.get(field)`, `embedding_scores(...)`, `close()` |
| `ranking.py` | Individual cosine similarity and deterministic selection | `cosine_similarity(...)`, `top_indices(...)` |
| `search.py` | Coordinate validation, encoding, weighting, ranking, result tables, and query timing | `SearchEngine.search(...)` |
| `evaluation.py` | Quality metrics, configuration comparisons, ranking benchmark, explicit CSV export | `run_evaluation(...)`, `EvaluationResults.save(...)` |
| `notebooks/liveQuery.ipynb` | Environment setup, settings, initialization, input, and display | Calls the public package interface |

`SearchEngine` accepts an injected question table, encoder, or embedding store, so tests can use small controlled inputs. Production initialization loads the real question table, title mapping, and MPNet model. Context management or `close()` releases mapped files. Rerunning the notebook initialization cell closes the previous engine first.

## Data and storage contracts

| Artifact | Format | Role |
| --- | --- | --- |
| `Questions.csv` | ISO-8859-1 CSV | Stable source row order; application reads `Id` and `Title` |
| `title_embeddings.npy`, `post_embeddings.npy` | `(N, 768)` float32 | Generation output and inputs to the preserved notebook evaluation |
| `title_embeddings.float16.npy`, `post_embeddings.float16.npy` | `(N, 768)` float16 | Application storage; titles load at startup, bodies on demand |
| `data/cache/*.invnorm.npy` | `(N,)` float32 | Rebuildable inverse magnitudes for a specific stored file |
| `results/*.csv` | Tables | Ranked results, quality, latency, and paired benchmark measurements |

The inspected dataset has `N = 1,264,216`. Each float16 array occupies about 1.94 GB; float32 occupies about 3.88 GB. These are decimal sizes. Float16 is floating-point storage. Integer int16 quantization is not part of this design.

The cache key includes the embedding filename, modification timestamp, size, and float32 norm calculation marker. Cache values must have the expected length, float32 dtype, and finite positive values. Invalid cache contents are rebuilt. A temporary file followed by replacement prevents an incomplete cache write from becoming visible. The stored embedding is the source of truth; its cache can be removed and rebuilt.

Shape checks establish a row-count contract. They cannot prove that an array was generated from the same question IDs, text, or ordering. Local CSV overrides must preserve that correspondence. Arrays currently do not carry a source-content checksum.

## Retrieval algorithm and memory use

MPNet produces a normalized query vector `q`. For a stored row `x`, cosine similarity is `dot(x, q) / norm(x)`. Cached inverse magnitudes complete that calculation. Title weight `w` produces:

`score = w * cosine(title, q) + (1 - w) * cosine(body, q)`

A zero weight skips that field. Scoring promotes 8,192 stored rows at a time to float32, rather than allocating a full float32 corpus copy. One converted 768-dimensional block needs about 24 MiB. A full score array needs about 4.8 MiB per active score buffer. These values exclude mapped pages, question text, model memory, and library workspaces.

Partial selection finds a top-k cutoff without sorting every score. It resolves cutoff ties by original row position, then orders the selected rows by descending score and row position. Full stable sorting remains available as a baseline. Both methods must return the same ranked IDs. Retrieval scans the selected corpus fields; it is exact dense scoring with no approximate vector index.

## Evaluation and timing boundaries

The application compares title-only retrieval with an 80% title / 20% body combination on ten fixed queries. Token F1 measures multiset overlap, ROUGE-L F1 measures token subsequence overlap, and RoBERTa-base BERTScore F1 measures contextual similarity. All compare the query with returned titles. Means across ten results are similarity summaries, not labeled duplicate precision or recall.

Warm-up searches precede reported evaluation timings. Query time includes input validation, query encoding, scoring, ranking, and result construction. Initialization excludes dataset/model loading and the title-cache build. The first body-weighted interactive query can also include body loading and cache creation. BERTScore evaluation, CSV export, and notebook rendering are outside the search timer.

The sorting benchmark alternates execution order and pairs each query and repetition. A paired speedup above one means partial selection was faster in that pair. Exact ranked-ID agreement is checked before accepting a comparison.

## Design decisions and constraints

- Generation stays self-contained in the preserved notebook. Its original float32 retrieval and evaluation implementation remains there and does not import the application package.
- Application queries reuse one encoder instance and lazy field mappings. They do not modify or regenerate the stored vectors.
- GPU selection applies to query encoding when supported by the installed PyTorch backend. Corpus scoring remains NumPy work on CPU. The vectorizer has its own device and worker policy.
- Evaluation has no automatic file writes. Call `save()` or supply `output_dir` to write measurements.
- Ten evaluation queries provide limited coverage. Hardware, cache state, precision, and workload affect latency and must accompany performance claims.
