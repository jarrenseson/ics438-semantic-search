"""TF-IDF built with NumPy, Python token counts, and disk-backed CSR arrays.

No vectorizer or TF-IDF implementation from another library is used.
"""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

TOKEN_PATTERN = re.compile(r"\w+(?:\.\w+)*(?:\+\+|#)?")


def tokenize(text):
    return TOKEN_PATTERN.findall(str(text).casefold())


def vectorize(text, vocabulary, idf):
    counts = Counter(tokenize(text))
    pairs = sorted((vocabulary[t], count) for t, count in counts.items() if t in vocabulary)
    indices = np.array([i for i, _ in pairs], dtype=np.int32)
    values = (1 + np.log([count for _, count in pairs])) * idf[indices]
    norm = np.linalg.norm(values)
    if norm:
        values /= norm
    return indices, values.astype(np.float32)


def fit_csv(csv_path, output, *, field="Title", min_df=2, max_features=50000, chunksize=4096):
    """Fit one raw text field. Write normalized CSR arrays and the fitted vocabulary.

    TF = 1 + ln(count); IDF = ln((1 + documents)/(1 + document_frequency)) + 1.
    The two passes read CSV chunks to avoid loading all question bodies into RAM.
    """
    if field not in ("Title", "Body") or min_df < 1 or max_features < 1:
        raise ValueError("Use Title or Body, min_df >= 1, and max_features >= 1.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = output / "metadata.json"
    # Reject incomplete/rebuilt artifacts until the final metadata file is written.
    metadata_path.unlink(missing_ok=True)
    def chunks():
        return pd.read_csv(csv_path, encoding="ISO-8859-1", usecols=["Id", field],
                           keep_default_na=False, chunksize=chunksize)
    frequencies = Counter()
    documents = 0
    for chunk in chunks():
        for text in chunk[field]:
            frequencies.update(set(tokenize(text)))
        documents += len(chunk)
    terms = sorted((t for t, df in frequencies.items() if df >= min_df),
                   key=lambda t: (-frequencies[t], t))[:max_features]
    if not terms:
        raise ValueError("No terms remain. Reduce min_df or check the raw data.")
    vocabulary = {term: i for i, term in enumerate(terms)}
    idf = np.array([np.log((1 + documents) / (1 + frequencies[t])) + 1 for t in terms], dtype=np.float32)
    del frequencies
    indptr = np.zeros(documents + 1, dtype=np.int64)
    ids = np.empty(documents, dtype=np.int64)
    row = 0
    # Stream nonzero entries to disk, then copy them into memory-mappable .npy files.
    value_temp, index_temp = output / "values.partial.bin", output / "indices.partial.bin"
    with value_temp.open("wb") as values_file, index_temp.open("wb") as indices_file:
        for chunk in chunks():
            chunk_values, chunk_indices = [], []
            for question_id, text in zip(chunk["Id"], chunk[field]):
                indices, values = vectorize(text, vocabulary, idf)
                chunk_values.append(values)
                chunk_indices.append(indices)
                ids[row] = question_id
                indptr[row + 1] = indptr[row] + len(indices)
                row += 1
            np.concatenate(chunk_values).tofile(values_file)
            np.concatenate(chunk_indices).tofile(indices_file)
    if row != documents:
        raise ValueError("Dataset row count changed during TF-IDF generation.")
    for temp, name, dtype in ((value_temp, "values", np.float32), (index_temp, "indices", np.int32)):
        destination = np.lib.format.open_memmap(output / f"{name}.npy", mode="w+", dtype=dtype, shape=(int(indptr[-1]),))
        with temp.open("rb") as stream:
            for start in range(0, len(destination), 1000000):
                block = np.fromfile(stream, dtype=dtype, count=min(1000000, len(destination) - start))
                destination[start:start + len(block)] = block
        destination.flush()
        del destination
        temp.unlink()
    for name, array in (("indptr", indptr), ("idf", idf), ("question_ids", ids)):
        np.save(output / f"{name}.npy", array)
    (output / "vocabulary.json").write_text(json.dumps(vocabulary, ensure_ascii=False), encoding="utf-8")
    metadata = dict(model="numpy-tfidf", field=field, documents=documents, features=len(terms),
                    min_df=min_df, max_features=max_features, tf="1 + ln(count)",
                    idf="ln((1 + N)/(1 + df)) + 1", normalization="L2", input="raw CSV text")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


class TfidfIndex:
    def __init__(self, folder):
        folder = Path(folder)
        self.metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        self.vocabulary = json.loads((folder / "vocabulary.json").read_text(encoding="utf-8"))
        for name in ("values", "indices", "indptr", "idf", "question_ids"):
            setattr(self, name, np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False))
        self.shape = (len(self.indptr) - 1, len(self.idf))

    def encode(self, text):
        indices, values = vectorize(text, self.vocabulary, self.idf)
        query = np.zeros(self.shape[1], dtype=np.float32)
        query[indices] = values
        return query

    def dot(self, query):
        scores = np.zeros(self.shape[0], dtype=np.float32)
        for start in range(0, len(scores), 4096):
            stop = min(start + 4096, len(scores))
            lo, hi = int(self.indptr[start]), int(self.indptr[stop])
            products = self.values[lo:hi] * query[self.indices[lo:hi]]
            cumulative = np.concatenate(([0.0], np.cumsum(products, dtype=np.float64)))
            offsets = self.indptr[start:stop + 1] - lo
            scores[start:stop] = np.diff(cumulative[offsets])
        return scores
