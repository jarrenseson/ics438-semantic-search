# Stack Overflow semantic search

Find the ten most similar Stack Overflow questions using MPNet and cosine similarity.

## Setup

1. Download **Source code (zip)**, `post_embeddings.float16.npy`, and `title_embeddings.float16.npy` from the [release](https://github.com/jarrenseson/ics438-semantic-search/releases/tag/embedding).
2. Extract the source ZIP and put both embedding files in its `data/embeddings/` folder.
3. From the project folder, install dependencies: `python -m pip install -r requirements.txt`.
4. Open `notebooks/liveQuery.ipynb` and run its cells. Start the kernel in the project folder or a subfolder.

Set `TITLE_WEIGHT` to `1` for titles, `0` for bodies, or a value between them for both.

The dataset downloads through KaggleHub if `data/raw/Questions.csv` is missing. Use StackSample version 2; embedding rows must match the source questions.

## Notebooks

- [liveQuery.ipynb](notebooks/liveQuery.ipynb): interactive search.
- [evaluation.ipynb](notebooks/evaluation.ipynb): run evaluation and ranking benchmarks with float16 embeddings.
- [vectorizer.ipynb](notebooks/vectorizer.ipynb): generate and convert embeddings; retains saved evaluation output.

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
