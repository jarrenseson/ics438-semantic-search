# Stack Overflow semantic search

This project creates question embeddings, searches for related questions, and measures search quality and speed.

## Folder structure

```text
finalfinal/
|-- notebooks/
|   |-- vectorizer.ipynb      # Create and check the embedding files
|   `-- liveQuery.ipynb       # Search questions and run evaluations
|-- data/
|   |-- raw/                 # Optional local Questions.csv
|   |-- embeddings/          # Title and question-body .npy files
|   `-- cache/               # Cached inverse vector magnitudes
|-- results/                 # Saved evaluation and benchmark CSV files
|-- requirements.txt
`-- README.md
```

## Run the notebooks

1. Open a notebook in Jupyter or VS Code. Start its kernel in this project folder or a folder below it.
2. Select your Python environment. The first cell installs the packages from `requirements.txt` in the active kernel and sets the project paths.
3. Run `notebooks/vectorizer.ipynb` from top to bottom to create embeddings. Skip this step if the files in `data/embeddings/` are already available.
4. Run `notebooks/liveQuery.ipynb` from top to bottom. Enter a programming question when prompted.

The vectorizer downloads the Stack Overflow sample dataset through KaggleHub. The search notebook uses `data/raw/Questions.csv` if present. Otherwise, it uses the KaggleHub download. Keep question rows in the same order as the rows used to create the embeddings.

In `liveQuery.ipynb`, change `TITLE_WEIGHT` to set the title contribution to search scores. Set `RUN_EVALUATION` to `False` to skip the evaluation. Evaluation writes CSV files to `results/`.

## Update the project

- Change text preparation and embedding generation in `notebooks/vectorizer.ipynb`.
- Change search, ranking, and evaluation in `notebooks/liveQuery.ipynb`.
- Change required Python packages in `requirements.txt`.
- Keep large generated files in `data/embeddings/`. Incomplete runs use `.partial.npy` files in that folder.
- Keep inverse-magnitude caches in `data/cache/`. Cache names include the embedding file's modification time and size. The search notebook creates a new cache when these values change.

The notebooks retain their saved outputs. These outputs describe earlier runs. Run the cells again to obtain current results.
