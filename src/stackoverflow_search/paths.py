from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
EMBEDDINGS = DATA / "embeddings"
MPNET = EMBEDDINGS / "all-mpnet-base-v2"
TFIDF = EMBEDDINGS / "numpy-tfidf"
CACHE = DATA / "cache" / "all-mpnet-base-v2"
RESULTS = ROOT / "results" / "model_comparison"


def questions_path():
    local = DATA / "raw" / "Questions.csv"
    if local.is_file():
        return local
    import kagglehub
    # Pin the dataset version used for the existing MPNet rows.
    return Path(kagglehub.dataset_download("stackoverflow/stacksample/versions/2")) / "Questions.csv"
