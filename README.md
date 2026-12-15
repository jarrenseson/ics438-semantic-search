# Stack Overflow semantic search

This project retrieves ten semantically similar StackSample questions for a programming question. It uses MPNet representations, explicit cosine scoring, deterministic top-k selection, and token and semantic quality metrics.

## Project structure

```text
notebooks/vectorizer.ipynb    Preserved generation, original evaluation, conversion
notebooks/liveQuery.ipynb     Interactive entry point
src/stackoverflow_search/
  paths.py                   Project paths, pinned dataset, model identity
  embeddings.py              Float16 mappings, norm caches, block scoring
  ranking.py                 Cosine utility and deterministic top-k selection
  search.py                  SearchEngine orchestration and result construction
  evaluation.py              Metrics, timing, benchmarks, explicit CSV export
scripts/verify_requirements.py  Full-corpus integration check
tests/                       Component and vectorizer resource checks
docs/                        Architecture, execution flow, historical review
data/                        Local source, arrays, and disposable caches
results/                     Evaluation and benchmark CSV artifacts
```

## Run interactive search

1. Install dependencies: `python -m pip install -r requirements.txt`.
2. Download `post_embeddings.float16` and `title_embeddings.float16.npy` from the [embedding release](https://github.com/jarrenseson/ics438-semantic-search/releases/tag/embedding). Put both files in `data/embeddings/`. Rename `post_embeddings.float16` to `post_embeddings.float16.npy` so the application can load it. Each file must contain one 768-dimensional float16 row per source question, in source row order.
3. Open `notebooks/liveQuery.ipynb`. Start its kernel in the project folder or below it.
4. Run setup and initialization, then enter a question. Set `TITLE_WEIGHT` to 1 for titles, 0 for bodies, or a value between them for weighted scoring.

The application uses `data/raw/Questions.csv` when present; otherwise it downloads StackSample version 2 through KaggleHub. Local IDs, row order, and text must match the embedding source. Shape validation alone cannot establish that correspondence.

Title-only search does not require the post file. Body scoring loads it on first use. MPNet encodes queries on the selected device; corpus scoring uses NumPy on CPU with float32 blocks read from float16 storage. Integer int16 arrays are not supported.

## Generate embeddings

`notebooks/vectorizer.ipynb` remains self-contained and unchanged by the application refactor. It prepares data, selects resources, writes float32 arrays, runs its original evaluation, and provides a final float16 conversion cell. Use those float16 outputs for application search.

If finished float32 arrays already exist, run the first setup cell and start at **Evaluation and search benchmark** to repeat its original evaluation. That evaluation still requires the float32 arrays.

## Evaluate the application

From a notebook with `engine` initialized:

```python
from stackoverflow_search.evaluation import run_evaluation

evaluation = run_evaluation(engine)
display(evaluation.summary)
# Optional: save to a separate folder to preserve earlier measurements.
evaluation.save(paths.results / "float16")
```

Saving is explicit. The save call writes the five established CSV artifacts and replaces same-named files in the selected directory. The original vectorizer evaluation and application evaluation use different storage precision and scoring paths. Identify the path when reporting measurements.

## Verification and design

Run `python -m unittest discover -s tests` for component tests and a small real-model CPU-worker test. The latter needs cached MPNet weights. Run `python scripts/verify_requirements.py` for full-corpus search and evaluation checks. The script uses cached StackSample version 2, MPNet, and RoBERTa, runs offline, and leaves the saved CSVs in place.

- [Technical architecture](docs/technical-architecture.md): components, interfaces, storage, and design decisions.
- [Code flow](docs/code-flow.md): generation, initialization, query, and evaluation sequences.
- [Historical assignment review](docs/requirements-review.md): the earlier assessment and recorded measurements.
