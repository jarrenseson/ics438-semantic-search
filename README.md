# Stack Overflow semantic search

This project creates question embeddings, searches for related questions, and measures search quality and speed.

## Folder structure

```text
finalfinal/
|-- notebooks/
|   |-- vectorizer.ipynb      # Create embeddings and run evaluations
|   `-- liveQuery.ipynb       # Search questions interactively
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
3. Run `notebooks/vectorizer.ipynb` from top to bottom to create embeddings and run evaluations. If the files in `data/embeddings/` are already available, run the first setup cell, then start at **Evaluation and search benchmark**.
4. Run `notebooks/liveQuery.ipynb` from top to bottom. Enter a programming question when prompted.

The vectorizer downloads version 2 of the Stack Overflow sample dataset through KaggleHub. The search notebook uses `data/raw/Questions.csv` if present. Otherwise, it downloads the same version. Keep question rows in the same order as the rows used to create the embeddings.

In `liveQuery.ipynb`, change `TITLE_WEIGHT` to set the title contribution to search scores. Evaluation and benchmarking are at the end of `vectorizer.ipynb`. Set `RUN_EVALUATION` to `False` there to skip the evaluation. Evaluation writes CSV files to `results/`.

Interactive search reads `data/embeddings/title_embeddings.float16.npy`. Body-only and combined searches also need `post_embeddings.float16.npy`; that file is loaded when needed. Create these float16 copies with the conversion cell after generation. Search uses float32 calculations in small blocks while keeping the stored arrays in float16. Integer int16 arrays are not supported by this loader.

## Update the project

The vectorizer uses all CPUs available to the process, within any Slurm allocation. It selects all visible CUDA/ROCm GPUs or Intel XPU devices and adds CPU encoding workers. On Apple Metal, it uses one MPS process with CPU input preparation. With no supported GPU, it uses CPU workers. PyTorch must support the installed GPU for detection to work. Restart the kernel before running the resource setup so worker thread limits take effect.

The resource summary cell shows the selected devices and thread limits. Set `USE_CPU_WITH_GPU = False` to use GPU encoding only if mixed CPU/GPU workers are slower. Adjust `batch_size` in the encoding cell for the available device memory. Each worker needs model memory; a high CPU count can require substantial RAM. The output remains float32 `.npy` with the existing filenames.

- Change text preparation and embedding generation in `notebooks/vectorizer.ipynb`.
- Change interactive search and ranking in `notebooks/liveQuery.ipynb`. Its loader uses float16 copies. The evaluation section in `notebooks/vectorizer.ipynb` retains its float32 loader; account for that storage difference when changing shared search behavior.
- Change evaluation queries, quality metrics, and benchmarks at the end of `notebooks/vectorizer.ipynb`.
- Change required Python packages in `requirements.txt`.
- Keep large generated files in `data/embeddings/`. Incomplete runs use `.partial.npy` files in that folder.
- Keep inverse-magnitude caches in `data/cache/`. Cache names include the embedding file's modification time and size. The search notebook creates a new cache when these values change.

The notebooks retain their saved outputs. These outputs describe earlier runs. Run the cells again to obtain current results.

## Assignment checks

See [the requirements review](docs/requirements-review.md) for the assignment checklist, validation results, and limits of the review.

Run `python scripts/verify_requirements.py` from the project root to repeat the checks. Install `requirements.txt` first. The check needs the embedding files, cached StackSample version 2, and cached MPNet and RoBERTa models. It runs without network access and leaves the result CSV files in place.
