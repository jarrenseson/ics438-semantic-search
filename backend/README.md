# Python backend

`src/stackoverflow_search/` owns TF-IDF generation, MPNet loading, cosine scoring, post loading, evaluation, and the FastAPI boundary. The API uses the same search code as the notebooks.

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
.\.venv\Scripts\python.exe -m uvicorn stackoverflow_search.api:app --app-dir backend/src --host 127.0.0.1 --port 8000
```

API documentation: http://127.0.0.1:8000/docs

- `GET /api/status`: local model-file availability. It does not load or download models.
- `POST /api/search`: `question`, `model` (`numpy-tfidf` or `all-mpnet-base-v2`), and `title_weight` (0–1). Returns the ten highest-scoring posts, full body text, source links, and timing.

`search_ms` measures the existing search call. `total_ms` also includes initial dataset/model loading when needed, post loading, and body-text preparation. It excludes HTTP transfer and browser rendering. The first request for each model reports `cold_start: true`. The backend keeps engines in memory for later requests. One search runs at a time; overlapping requests receive HTTP 429.

Large arrays stay in the root `data/` folder. Dataset and pretrained weights must be cached or downloadable for the first search. Run the relevant notebook to create missing model artifacts. Body loading currently scans the raw CSV and may take several seconds.

Run tests from the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
```
