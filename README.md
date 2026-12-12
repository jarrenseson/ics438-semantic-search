# Stack Overflow question search

Compare NumPy TF-IDF with `sentence-transformers/all-mpnet-base-v2`. Both models search the same raw question titles and bodies with cosine similarity.

## Structure

```text
notebooks/
  mpnet_vectorizer.ipynb     Generate MPNet title and body embeddings
  tfidf_vectorizer.ipynb     Fit NumPy TF-IDF and save sparse vectors
  evaluation.ipynb           Compare both models and ranking methods
  interactive_search.ipynb   Enter a question and select a model
src/stackoverflow_search/
  paths.py                  Shared paths and dataset version
  tfidf.py                  NumPy TF-IDF fitting, storage, and queries
  search.py                 Shared cosine similarity and ranked search
  evaluation.py             Quality metrics and paired timing measurements
data/
  raw/                      Optional local Questions.csv
  embeddings/
    all-mpnet-base-v2/
      title_embeddings.npy
      body_embeddings.npy
      question_ids.npy
      metadata.json
    numpy-tfidf/
      title/                Fitted vocabulary, IDF, and sparse title vectors
      body/                 Fitted vocabulary, IDF, and sparse body vectors
  cache/all-mpnet-base-v2/   Cached inverse vector magnitudes
results/
  legacy_mpnet/             Earlier MPNet-only reports
  model_comparison/         New evaluation reports
tests/test_search.py        TF-IDF calculations and common search checks
```

## Run

1. Open a notebook in Jupyter or VS Code. Start its kernel in the project folder or a folder below it.
2. Select your Python environment and run the setup cell. It installs `requirements.txt` in that kernel and adds `src/` to the import path.
3. Run `mpnet_vectorizer.ipynb` if MPNet files are missing. Run `tfidf_vectorizer.ipynb` to create TF-IDF files.
4. Run `interactive_search.ipynb`. Choose `1` for TF-IDF or `2` for MPNet. Enter your question. The output shows the top 10 posts in descending cosine similarity, with full titles, body text, scores, and links. Change `TITLE_WEIGHT` and `TOP_K` in the settings cell if needed.
5. Run `evaluation.ipynb` to compare both models. It saves five CSV reports in `results/model_comparison/`. BERTScore is enabled by default; set `INCLUDE_BERTSCORE = False` to skip its separate RoBERTa model.

The loader uses `data/raw/Questions.csv` if present. Otherwise, KaggleHub supplies version 2 of `stackoverflow/stacksample`. Internet access is needed if data or model weights are not cached. The MPNet vectorizer also expects Answers.csv and Tags.csv beside a local Questions.csv, as in the original dataset.

Keep the same question rows, text, and order when comparing models. Each generated model saves question IDs. Search rejects a row-ID mismatch. Existing MPNet arrays were moved without regeneration. Their IDs were recorded from the cached dataset after a row-count check; their original row correspondence is assumed. ID checks cannot detect text edits that keep the same IDs. Rebuild both models after a dataset change.

## TF-IDF calculation and storage

The implementation uses NumPy and Python token counts. It does not call a ready-made TF-IDF implementation. Tokens are lowercase words, with support for terms such as `C++`, `C#`, and `pandas.DataFrame`.

- Term frequency: `1 + ln(count)` for a term present in a document.
- Inverse document frequency: `ln((1 + N) / (1 + df)) + 1`.
- Normalize each document vector to unit L2 length. Apply the fitted vocabulary and IDF values to each query.
- Keep terms present in at least two documents. Keep at most 50,000 terms per field, selected by document frequency. Change these settings in the TF-IDF notebook.

Title and body vocabularies are fitted separately on raw `Title` and `Body`. Raw bodies include HTML, as in the existing MPNet generation. The original MPNet text-cleaning cells remain, but generation uses the raw columns.

Each TF-IDF field folder stores `values.npy`, `indices.npy`, and `indptr.npy` as sparse CSR arrays. It also stores `idf.npy`, `vocabulary.json`, `question_ids.npy`, and `metadata.json`. Loading uses NumPy memory maps. Generation reads CSV chunks and writes nonzero values to disk. It never creates a dense document-by-vocabulary matrix.

Both search paths call `cosine_similarity` in `search.py`. TF-IDF document rows are already normalized. MPNet scores use cached inverse magnitudes. A query with no known TF-IDF terms returns no matches. Title weight 1 uses titles, 0 uses bodies, and 0.8 combines both scores.

## Evaluation

Evaluation uses ten fixed questions, the same top-k count, and the same title-weight settings for both models. It records Token F1, ROUGE-L F1, optional BERTScore F1, and search time. It checks that full sorting and partial selection return identical ranked IDs. Warm-up searches exclude initial model loading from measured latency. Disk caching and execution order can still affect timing.

Quality scores compare queries with retrieved titles. They are wording-similarity proxy measures. They do not establish human relevance or answer correctness. Empty searches remain in timing reports with a returned count of zero; quality metrics describe returned titles only. Skipped BERTScore values are blank in CSV files.

## Development

Run checks from the project folder:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Large arrays, raw datasets, model metadata, and caches stay local under `data/` and are excluded from Git. Recreate them with the vectorizer notebooks after cloning. Downloaded model weights remain in the Hugging Face cache. Result CSV files may be committed for review.
