"""Coordinate question encoding, weighted cosine scores and ranked results."""
from time import perf_counter

import numpy as np
import pandas as pd

from .embeddings import EmbeddingStore, embedding_scores
from .paths import MODEL_NAME
from .ranking import top_indices


class SearchEngine:
    def __init__(self, paths, *, questions=None, encoder=None, store=None, device=None):
        self.paths = paths
        self.questions_path = None
        if questions is None:
            self.questions_path = paths.questions_file()
            questions = pd.read_csv(self.questions_path, encoding="ISO-8859-1",
                                    usecols=["Id", "Title"], keep_default_na=False)
        if questions.empty or questions["Id"].duplicated().any():
            raise ValueError("Question IDs must be nonempty and unique.")
        self.questions = questions.reset_index(drop=True)
        self.store = store if store is not None else EmbeddingStore(
            paths.embeddings, paths.cache, len(questions))
        # Keep initialization outside the query timer. Body data remains lazy.
        self.store.get("title")
        try:
            if encoder is None:
                from sentence_transformers import SentenceTransformer
                encoder = SentenceTransformer(MODEL_NAME, device=device)
            self.model = encoder
        except BaseException:
            self.store.close()
            raise

    def search(self, question, *, title_weight=1.0, method="partial", k=10):
        start = perf_counter()
        question = " ".join(question.split())
        if not question:
            raise ValueError("Enter a programming question.")
        if not np.isfinite(title_weight) or not 0 <= title_weight <= 1:
            raise ValueError("title_weight must be between 0 and 1.")
        if method not in ("full", "partial"):
            raise ValueError("Use 'partial' or 'full'.")
        if not isinstance(k, (int, np.integer)) or not 1 <= k <= len(self.questions):
            raise ValueError("k must be between 1 and the number of questions.")
        query = np.asarray(self.model.encode(
            question, normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=False), dtype=np.float32)
        if query.ndim != 1 or not np.isfinite(query).all() or not np.any(query):
            raise ValueError("Encoder returned an invalid query vector.")
        scores = None
        for field, weight in (("title", title_weight), ("body", 1 - title_weight)):
            if weight == 0:
                continue
            matrix, inverse = self.store.get(field)
            if query.shape != (matrix.shape[1],):
                raise ValueError("Query and dataset embedding dimensions differ.")
            field_scores = embedding_scores(matrix, inverse, query)
            field_scores *= weight
            if scores is None:
                scores = field_scores
            else:
                scores += field_scores
        rows = top_indices(scores, k, method)
        hits = self.questions.iloc[rows][["Id", "Title"]].reset_index(drop=True)
        hits.columns = ["question_id", "title"]
        hits.insert(0, "rank", np.arange(1, k + 1))
        hits["similarity"] = scores[rows]
        return hits, (perf_counter() - start) * 1000

    def close(self):
        self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
