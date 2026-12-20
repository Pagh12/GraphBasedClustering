"""Build undirected kNN and radius graphs using exact or LSH search."""

from math import isfinite

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors

from src.components.lsh import LSH


def _exact_graph(X, method, k, radius, weighted):
    """Keep the original optimized brute-force implementation as a baseline."""
    options = dict(algorithm="brute", metric="euclidean")
    if method == "knn":
        model = NearestNeighbors(n_neighbors=k, **options)
    else:
        model = NearestNeighbors(radius=radius, **options)

    model.fit(X)
    mode = "distance" if weighted else "connectivity"

    if method == "knn":
        adjacency = model.kneighbors_graph(mode=mode)
    else:
        adjacency = model.radius_neighbors_graph(mode=mode)

    if weighted:
        adjacency.data = 1.0 / (1.0 + adjacency.data)

    return adjacency.maximum(adjacency.T)


def _lsh_graph(X, method, k, radius, weighted, index):
    """Refine candidate distances and apply the requested connection rule."""
    n = len(X)
    indices = []
    weights = []
    indptr = [0]

    for i in range(n):
        candidates = index.candidates(i)

        # A kNN vertex should select k neighbors. Fall back only if needed.
        # rNN is approximate reporting: missing candidates remain undiscovered.
        if method == "knn" and len(candidates) < k:
            candidates = np.concatenate((np.arange(i), np.arange(i + 1, n)))

        # Distances in the original (or PCA-reduced) feature space, not hash space.
        distances = cdist(X[i:i + 1], X[candidates], metric="euclidean")[0]

        if method == "knn":
            selected = np.argsort(distances, kind="stable")[:k]
        else:
            selected = np.flatnonzero(distances <= radius)

        indices.append(candidates[selected])
        if weighted:
            weights.append(1.0 / (1.0 + distances[selected]))
        else:
            weights.append(np.ones(len(selected), dtype=np.float64))

        indptr.append(indptr[-1] + len(selected))

    adjacency = csr_matrix(
        (np.concatenate(weights), np.concatenate(indices), indptr),
        shape=(n, n),
    )

    # Union: either endpoint can select the other.
    return adjacency.maximum(adjacency.T)


def build_knn_graph(X, k, weighted=False, **search_options):
    return build_graph(X, method="knn", k=k, weighted=weighted, **search_options)


def build_radius_graph(X, radius, weighted=False, **search_options):
    return build_graph(X, method="rnn", radius=radius, weighted=weighted, **search_options)


def build_graph(
    X, method="knn", k=10, radius=5.0, weighted=False,
    search="exact", bucket_width=5.0, n_hashes=3, n_tables=12, lsh_seed=42
):
    """Construct a shared graph using one of two rules and two search backends."""
    X = np.asarray(X)
    if X.ndim != 2 or len(X) == 0:
        raise ValueError("X must be a non-empty 2D array")
    if method not in ("knn", "rnn"):
        raise ValueError(f"Unknown graph method: {method}")
    if method == "knn" and not (isinstance(k, (int, np.integer)) and 1 <= k < len(X)):
        raise ValueError("k must be between 1 and n_samples - 1")
    if method == "rnn" and (radius is None or not isfinite(radius) or radius <= 0):
        raise ValueError("radius must be positive and finite")

    if search == "exact":
        return _exact_graph(X, method, k, radius, weighted)
    if search == "lsh":
        index = LSH(bucket_width, n_hashes, n_tables, lsh_seed).fit(X)
        return _lsh_graph(X, method, k, radius, weighted, index)

    raise ValueError(f"Unknown neighbor search: {search}")
