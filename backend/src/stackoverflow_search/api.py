"""HTTP boundary for the shared notebook/search implementation."""
import logging
from functools import lru_cache
from threading import Lock
from time import perf_counter
from typing import Literal

import pandas as pd
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from . import paths
from .posts import load_posts
from .search import SearchEngine

app = FastAPI(title="Stack Search API", version="1.0.0")
search_lock = Lock()
engines = {}
logger = logging.getLogger(__name__)


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    model: Literal["numpy-tfidf", "all-mpnet-base-v2"] = "all-mpnet-base-v2"
    title_weight: float = Field(default=1.0, ge=0, le=1)

    @field_validator("question")
    @classmethod
    def require_text(cls, value):
        value = " ".join(value.split())
        if not value:
            raise ValueError("Enter a programming question.")
        return value


class Post(BaseModel):
    rank: int
    question_id: int
    title: str
    similarity: float
    body: str
    url: str


class Timing(BaseModel):
    search_ms: float
    total_ms: float
    cold_start: bool


class SearchResponse(BaseModel):
    question: str
    model: str
    title_weight: float
    posts: list[Post]
    timing: Timing


@lru_cache(maxsize=1)
def questions():
    return pd.read_csv(paths.questions_path(), encoding="ISO-8859-1",
                       usecols=["Id", "Title"], keep_default_na=False)


@app.get("/api/status")
def status():
    # Status describes local artifacts; it never downloads data or loads a model.
    return {"status": "ok", "models": [
        {"id": "numpy-tfidf", "name": "NumPy TF-IDF",
         "data_available": all((paths.TFIDF / field / "metadata.json").is_file() for field in ("title", "body")),
         "loaded": "numpy-tfidf" in engines},
        {"id": "all-mpnet-base-v2", "name": "MPNet",
         "data_available": all((paths.MPNET / name).is_file() for name in ("title_embeddings.npy", "body_embeddings.npy", "question_ids.npy")),
         "loaded": "all-mpnet-base-v2" in engines},
    ]}


@app.post("/api/search", response_model=SearchResponse)
def search(request: SearchRequest):
    # One inference at a time keeps model caches and CPU use predictable.
    if not search_lock.acquire(blocking=False):
        raise HTTPException(429, "Another search is running. Try again when it finishes.")
    try:
        start = perf_counter()
        cold_start = request.model not in engines
        if cold_start:
            engines[request.model] = SearchEngine(request.model, questions=questions())
        hits, search_ms = engines[request.model].search(
            request.question, title_weight=request.title_weight, k=10)
        posts = load_posts(hits)
        items = [Post(rank=int(row.rank), question_id=int(row.question_id), title=row.title,
                      similarity=float(row.similarity),
                      body=BeautifulSoup(row.body, "html.parser").get_text(separator="\n"),
                      url=row.url) for row in posts.itertuples(index=False)]
        return SearchResponse(question=request.question, model=request.model,
                              title_weight=request.title_weight, posts=items,
                              timing=Timing(search_ms=search_ms, total_ms=(perf_counter() - start) * 1000,
                                            cold_start=cold_start))
    except FileNotFoundError as exc:
        logger.exception("Required model data is missing")
        raise HTTPException(503, "Model data is missing. Run the matching vectorizer notebook first.") from exc
    except ValueError as exc:
        logger.exception("Model data validation failed")
        raise HTTPException(409, "The dataset and model files do not match. Check the backend log.") from exc
    except Exception as exc:
        logger.exception("Search failed")
        raise HTTPException(503, "Search could not finish. Check the backend log and cached dataset/model weights.") from exc
    finally:
        search_lock.release()
