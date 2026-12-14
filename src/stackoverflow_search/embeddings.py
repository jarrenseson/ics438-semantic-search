"""Read float16 vectors and calculate cosine scores in float32 blocks."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .paths import DIMENSIONS

FILES = {"title": "title_embeddings.float16.npy", "body": "post_embeddings.float16.npy"}


def embedding_scores(matrix, inverse, query, block_size=8192):
    """Avoid promoting the complete stored matrix to float32 in memory."""
    if block_size < 1:
        raise ValueError("block_size must be positive.")
    scores = np.empty(len(matrix), dtype=np.float32)
    for start in range(0, len(matrix), block_size):
        stop = min(start + block_size, len(matrix))
        block = np.asarray(matrix[start:stop], dtype=np.float32)
        scores[start:stop] = (block @ query) * inverse[start:stop]
    return scores


class EmbeddingStore:
    """Own read-only mappings; load each field only when requested."""

    def __init__(self, folder, cache, row_count, dimensions=DIMENSIONS):
        self.folder, self.cache = Path(folder), Path(cache)
        self.shape = (row_count, dimensions)
        self._loaded = {}

    def get(self, field):
        if field not in FILES:
            raise ValueError("Use title or body embeddings.")
        if field in self._loaded:
            return self._loaded[field]
        path = self.folder / FILES[field]
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Complete its float16 conversion first.")
        matrix = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            if matrix.shape != self.shape or matrix.dtype != np.float16:
                raise ValueError(f"{path.name}: expected {self.shape} float16, found {matrix.shape} {matrix.dtype}.")
            inverse = self._inverse_magnitudes(path, matrix)
        except BaseException:
            matrix._mmap.close()
            raise
        self._loaded[field] = (matrix, inverse)
        return matrix, inverse

    def _inverse_magnitudes(self, path, matrix):
        self.cache.mkdir(parents=True, exist_ok=True)
        stat = path.stat()
        cache = self.cache / f"{path.stem}.{stat.st_mtime_ns}.{stat.st_size}.float32norm.invnorm.npy"
        if cache.is_file():
            inverse = np.load(cache, allow_pickle=False)
            if (inverse.shape == (len(matrix),) and inverse.dtype == np.float32
                    and np.isfinite(inverse).all() and np.all(inverse > 0)):
                return inverse
        inverse = np.empty(len(matrix), dtype=np.float32)
        for start in range(0, len(matrix), 4096):
            block = np.asarray(matrix[start:start + 4096], dtype=np.float32)
            norms = np.sqrt(np.einsum("ij,ij->i", block, block))
            if not np.isfinite(norms).all() or np.any(norms == 0):
                raise ValueError(f"Invalid vector in {path.name} near row {start}.")
            inverse[start:start + len(block)] = 1 / norms
        temporary_path = None
        try:
            with NamedTemporaryFile(dir=self.cache, delete=False) as temporary:
                temporary_path = Path(temporary.name)
                np.save(temporary, inverse, allow_pickle=False)
            os.replace(temporary_path, cache)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return inverse

    def close(self):
        for matrix, _ in self._loaded.values():
            matrix._mmap.close()
        self._loaded.clear()
