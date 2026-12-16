# Stack Overflow semantic search

Find the ten most similar Stack Overflow questions using MPNet and cosine similarity.

## Setup

1. Install dependencies: `python -m pip install -r requirements.txt`.
2. Download `post_embeddings.float16` and `title_embeddings.float16.npy` from the [embedding release](https://github.com/jarrenseson/ics438-semantic-search/releases/tag/embedding).
3. Put both files in `data/embeddings/`. Rename `post_embeddings.float16` to `post_embeddings.float16.npy`.
4. Open `notebooks/liveQuery.ipynb` and run its cells. Start the kernel in the project folder or a subfolder.

Set `TITLE_WEIGHT` to `1` for titles, `0` for bodies, or a value between them for both.

The dataset downloads through KaggleHub if `data/raw/Questions.csv` is missing. Use StackSample version 2; embedding rows must match the source questions.

## Notebooks

- [liveQuery.ipynb](notebooks/liveQuery.ipynb): interactive search.
- [evaluation.ipynb](notebooks/evaluation.ipynb): evaluation and ranking benchmarks using float16 embeddings. Run cells in order.
- [vectorizer.ipynb](notebooks/vectorizer.ipynb): generate embeddings and convert them to float16. Saved output from the earlier evaluation remains visible here.

## Tests

```sh
python -m unittest discover -s tests
python scripts/verify_requirements.py
```

Tests need cached MPNet weights. The full-corpus check also needs cached StackSample version 2 and RoBERTa.

## Documentation

- [Architecture](docs/technical-architecture.md)
- [Code flow](docs/code-flow.md)
- [Assignment review](docs/requirements-review.md)
