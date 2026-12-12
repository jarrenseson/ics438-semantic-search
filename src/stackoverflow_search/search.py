from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import paths
from .tfidf import TfidfIndex


def cosine_similarity(query, documents, *, inverse=None):
    """Cosine for a vector, dense rows, or L2-normalized NumPy TF-IDF CSR rows.

    Empty TF-IDF documents and out-of-vocabulary queries receive score zero.
    """
    query = np.asarray(query, dtype=np.float32)
    if query.ndim != 1 or not query.size or not np.isfinite(query).all():
        raise ValueError("Use a finite, nonempty query vector.")
    if not isinstance(documents, TfidfIndex):
        documents = np.asarray(documents)
        if documents.ndim not in (1, 2):
            raise ValueError("Use a vector or a matrix of document rows.")
    if documents.shape[-1] != query.size:
        raise ValueError("Query and document dimensions differ.")
    norm = np.linalg.norm(query)
    unit = query / norm if norm else np.zeros_like(query)
    if isinstance(documents, TfidfIndex):
        return documents.dot(unit)
    documents = np.asarray(documents)
    if documents.ndim == 1:
        denominator = np.linalg.norm(documents)
        return float(documents.dot(unit) / denominator) if denominator else 0.0
    if documents.ndim != 2:
        raise ValueError("Use a vector or a matrix of document rows.")
    scores = documents @ unit
    if inverse is None:
        norms = np.linalg.norm(documents, axis=1)
        inverse = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms != 0)
    return scores * inverse


def top_indices(scores, k, method="partial"):
    if not 1 <= k <= scores.size:
        raise ValueError("k must be between 1 and the number of questions.")
    if method == "full":
        return np.argsort(-scores, kind="stable")[:k]
    if method != "partial":
        raise ValueError("Use partial or full.")
    cutoff = np.partition(scores, scores.size - k)[scores.size - k]
    above = np.flatnonzero(scores > cutoff)
    tied = np.flatnonzero(scores == cutoff)[:k - above.size]
    selected = np.concatenate((above, tied))
    return selected[np.lexsort((selected, -scores[selected]))]


def open_mpnet(field, folder=paths.MPNET, cache_folder=paths.CACHE):
    folder, cache_folder = Path(folder), Path(cache_folder)
    path = folder / f"{field}_embeddings.npy"
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    if matrix.ndim != 2 or matrix.shape[1] != 768 or matrix.dtype != np.float32:
        raise ValueError(f"Invalid MPNet array: {path}")
    cache_folder.mkdir(parents=True, exist_ok=True)
    stat = path.stat()
    cache = cache_folder / f"{path.stem}.{stat.st_mtime_ns}.{stat.st_size}.invnorm.npy"
    if not cache.exists():
        inverse = np.empty(len(matrix), dtype=np.float32)
        for start in range(0, len(matrix), 4096):
            block = matrix[start:start + 4096]
            norms = np.sqrt(np.einsum("ij,ij->i", block, block))
            if not np.isfinite(norms).all() or np.any(norms == 0):
                raise ValueError(f"Invalid MPNet norm near row {start}.")
            inverse[start:start + len(block)] = 1 / norms
        temporary = cache.with_suffix(".partial.npy")
        np.save(temporary, inverse)
        temporary.replace(cache)
    inverse = np.load(cache, mmap_mode="r", allow_pickle=False)
    if inverse.shape != (len(matrix),):
        raise ValueError("Invalid inverse-norm cache shape.")
    return matrix, inverse


class SearchEngine:
    """Load only the selected model. Check question row IDs before searching."""
    def __init__(self, model_name, questions=None, *, mpnet_folder=paths.MPNET,
                 tfidf_folder=paths.TFIDF, cache_folder=paths.CACHE, encoder=None):
        if model_name not in ("numpy-tfidf", "all-mpnet-base-v2"):
            raise ValueError("Choose numpy-tfidf or all-mpnet-base-v2.")
        self.name = model_name
        self.questions = questions if questions is not None else pd.read_csv(
            paths.questions_path(), encoding="ISO-8859-1", usecols=["Id", "Title"], keep_default_na=False)
        self.questions = self.questions.reset_index(drop=True)
        self.fields = {}
        self.encoder = encoder
        self.mpnet_folder, self.tfidf_folder, self.cache_folder = Path(mpnet_folder), Path(tfidf_folder), Path(cache_folder)

    def load_field(self, field):
        if field not in self.fields:
            if self.name == "numpy-tfidf":
                index = TfidfIndex(self.tfidf_folder / field)
                ids = index.question_ids
                value = (index, None)
            else:
                value = open_mpnet(field, self.mpnet_folder, self.cache_folder)
                ids = np.load(self.mpnet_folder / "question_ids.npy", allow_pickle=False)
            if len(value[0].shape) != 2 or value[0].shape[0] != len(self.questions) or not np.array_equal(ids, self.questions["Id"].to_numpy()):
                raise ValueError("Question rows differ from model data. Rebuild this model from the same CSV.")
            self.fields[field] = value
        return self.fields[field]

    def search(self, question, *, title_weight=1.0, method="partial", k=10):
        start = perf_counter()
        question = " ".join(question.split())
        if not question or not 0 <= title_weight <= 1:
            raise ValueError("Enter a question and a title weight between 0 and 1.")
        if not 1 <= k <= len(self.questions) or method not in ("partial", "full"):
            raise ValueError("Use a valid k and either partial or full ranking.")
        scores = np.zeros(len(self.questions), dtype=np.float32)
        query = None
        for field, weight in (("title", title_weight), ("body", 1 - title_weight)):
            if weight == 0:
                continue
            matrix, inverse = self.load_field(field)
            if self.name == "numpy-tfidf":
                vector = matrix.encode(question)
            else:
                if query is None:
                    if self.encoder is None:
                        from sentence_transformers import SentenceTransformer
                        self.encoder = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
                    query = self.encoder.encode(question, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
                vector = query
            scores += weight * cosine_similarity(vector, matrix, inverse=inverse)
        if not np.any(scores):
            return pd.DataFrame(columns=["rank", "question_id", "title", "similarity"]), (perf_counter() - start) * 1000
        rows = top_indices(scores, k, method)
        hits = self.questions.iloc[rows][["Id", "Title"]].reset_index(drop=True)
        hits.columns = ["question_id", "title"]
        hits.insert(0, "rank", np.arange(1, len(hits) + 1))
        hits["similarity"] = scores[rows]
        return hits, (perf_counter() - start) * 1000
