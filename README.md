# Stack Overflow semantic search

Search question titles and bodies with `sentence-transformers/all-mpnet-base-v2`. MPNet creates semantic embeddings. Cosine similarity ranks the questions.

## Structure

```text
notebooks/
  mpnet_vectorizer.ipynb     Generate MPNet title and body embeddings
  multi_qa_minilm_vectorizer.ipynb  Generate multi-qa MiniLM embeddings
  bge_small_en_v1_5_vectorizer.ipynb Generate BGE-small English v1.5 embeddings
  evaluation.ipynb           Evaluate search quality and ranking methods
  interactive_search.ipynb   Enter a question and view the top posts
src/stackoverflow_search/
  paths.py                  Shared paths and dataset version
  search.py                 Cosine similarity and ranked search
  evaluation.py             Quality metrics and timing measurements
  posts.py                  Load full question posts for display
  embeddings.py             Shared device selection and streamed generation
data/
  raw/                      Optional local Questions.csv
  embeddings/all-mpnet-base-v2/
    title_embeddings.npy
    body_embeddings.npy
    question_ids.npy
    metadata.json
  cache/all-mpnet-base-v2/   Cached inverse vector magnitudes
results/
  legacy_mpnet/             Earlier MPNet reports
  mpnet/                    Current MPNet evaluation reports
  interactive_audit/        Saved MPNet post and score checks
tests/test_search.py        Cosine, ranking, row alignment, and report checks
```

## Run

1. Open a notebook in Jupyter or VS Code. Start its kernel in the project folder or a folder below it.
2. Select your Python environment and run the setup cell. It installs `requirements.txt` in that kernel and adds `src/` to the import path.
3. Run `mpnet_vectorizer.ipynb` if the embedding files are missing.
4. Run `interactive_search.ipynb` and enter your question. The output shows the top 10 posts in descending cosine similarity, with full titles, body text, scores, and links. Change `TITLE_WEIGHT` and `TOP_K` in the settings cell if needed.
5. Run `evaluation.ipynb` to evaluate MPNet. It saves five CSV reports in `results/mpnet/`. BERTScore is enabled by default. Set `INCLUDE_BERTSCORE = False` to skip its separate RoBERTa model.

The loader uses `data/raw/Questions.csv` if present. Otherwise, KaggleHub supplies version 2 of `stackoverflow/stacksample`. Internet access is needed if data or model weights are not cached. The MPNet vectorizer also expects Answers.csv and Tags.csv beside a local Questions.csv.

### Additional embedding notebooks

Run `multi_qa_minilm_vectorizer.ipynb` for `sentence-transformers/multi-qa-MiniLM-L6-cos-v1`, or `bge_small_en_v1_5_vectorizer.ipynb` for `BAAI/bge-small-en-v1.5`. They need only Questions.csv. They save `title_embeddings.npy`, `body_embeddings.npy`, `question_ids.npy`, and `metadata.json` under these folders:

```text
data/embeddings/multi-qa-MiniLM-L6-cos-v1/
data/embeddings/bge-small-en-v1.5/
```

Use a fresh kernel and run one notebook at a time. Both notebooks detect the device: all visible CUDA GPUs, Apple MPS, or CPU workers with native threads. CPU limits follow process affinity and the Slurm per-task allocation. Adjust `CPU_WORKERS`, `BATCH_SIZE`, and `ROWS_PER_BLOCK` for the available memory. The automatic worker count and batch size are starting points; the fastest settings depend on hardware and input length. CUDA needs a compatible PyTorch build.

Generation reads CSV blocks and writes normalized float32 arrays to disk. It keeps raw title/body text and CSV row order. Long inputs are truncated at the model token limit. A temporary folder is published only when both arrays, IDs, and metadata are complete. An existing output folder causes an error; select another output folder for a new run.

The [BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5) recommends a prefix for short retrieval queries, with no prefix on stored documents. The BGE notebook records that query prefix in metadata. The [MiniLM model card](https://huggingface.co/sentence-transformers/multi-qa-MiniLM-L6-cos-v1) uses unprefixed text. These notebooks generate embeddings; the current interactive search and evaluation notebooks still use MPNet.

Generation uses raw titles and bodies, including HTML in bodies. Keep the same question rows, text, and order when you generate and search the embeddings. Search checks saved question IDs against the dataset. Existing MPNet arrays were moved without regeneration. Their IDs were recorded from the cached dataset after a row-count check; their original row correspondence is assumed. ID checks cannot detect text edits that keep the same IDs. Rebuild embeddings after a dataset change.

A title weight of 1 uses title scores, 0 uses body scores, and 0.8 combines both. Search loads arrays with NumPy memory maps and uses cached inverse vector magnitudes.

## Evaluation

Evaluation uses ten fixed questions and checks title-only and combined title/body search. It records Token F1, ROUGE-L F1, optional BERTScore F1, and search time. It checks that full sorting and partial selection return the same ranked IDs. Warm-up searches exclude initial model loading from measured time. Disk caching and execution order can still affect timing.

Quality scores compare queries with retrieved titles. They measure wording similarity and do not establish human relevance or answer correctness. Skipped BERTScore values are blank in CSV files.

The saved reports retain the MPNet rows from earlier runs. They were filtered during cleanup and were not measured again. The run metadata records this change.

## Development

Run checks from the project folder:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Large arrays, raw datasets, model metadata, and caches stay local under `data/` and are excluded from Git. Recreate them with the vectorizer notebook after cloning. Downloaded model weights remain in the Hugging Face cache. Result CSV files may be committed for review.
