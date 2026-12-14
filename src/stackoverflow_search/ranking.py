"""Explicit cosine similarity and deterministic top-k selection."""
import numpy as np

def cosine_similarity(user_embedding, dataset_embedding, *, normalized=False):
    """Compute cosine similarity between two equal-length 1-D embeddings."""
    user = np.asarray(user_embedding)
    dataset = np.asarray(dataset_embedding)
    if user.ndim != 1 or user.shape != dataset.shape or user.size == 0:
        raise ValueError('Expected two nonempty 1-D embeddings of equal length.')
    if user.dtype not in (np.float32, np.float64):
        user = user.astype(np.float64)
    if dataset.dtype not in (np.float32, np.float64):
        dataset = dataset.astype(np.float64)
    dot_product = float(user.dot(dataset))
    if normalized:
        return dot_product
    norm_product = float(user.dot(user)) * float(dataset.dot(dataset))
    if norm_product == 0:
        raise ValueError('Cosine similarity is undefined for a zero vector.')
    return dot_product / norm_product ** 0.5

def top_indices(scores, k, method):
    """Rank descending scores; resolve ties by original row position."""
    if not 1 <= k <= scores.size:
        raise ValueError('k must be between 1 and the number of questions.')
    if method == 'full':
        return np.argsort(-scores, kind='stable')[:k]
    if method != 'partial':
        raise ValueError("Use 'partial' or 'full'.")
    position = scores.size - k
    cutoff = np.partition(scores, position)[position]
    above = np.flatnonzero(scores > cutoff)
    tied = np.flatnonzero(scores == cutoff)[:k - above.size]
    selected = np.concatenate((above, tied))
    return selected[np.lexsort((selected, -scores[selected]))]

