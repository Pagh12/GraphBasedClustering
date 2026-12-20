import numpy as np

from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist

from src.components.lsh import LSH


def build_graph(
    X,
    method="knn",
    k=20,
    radius=7.0,
    weighted=False,
    search="exact",
    bucket_width=5.0,
    n_hashes=3,
    n_tables=12,
    lsh_seed=42
):
    n = len(X)

    if method not in ("knn", "rnn"):
        raise ValueError("Unknown graph method")

    if search not in ("exact", "lsh"):
        raise ValueError("Unknown search method")

    if method == "knn" and not 1 <= k < n:
        raise ValueError("Invalid k")

    if method == "rnn" and (
        radius is None or not np.isfinite(radius) or radius <= 0
    ):
        raise ValueError("Invalid radius")

    # Build LSH index if enabled
    index = None

    if search == "lsh":
        index = LSH(
            bucket_width,
            n_hashes,
            n_tables,
            lsh_seed
        ).fit(X)

    rows = []
    cols = []
    weights = []

    for i in range(n):

        # Find candidate neighbors
        if index is None:
            candidates = np.delete(np.arange(n), i)
        else:
            candidates = index.candidates(i)

        # Fall back to exact search if necessary
        if method == "knn" and len(candidates) < k:
            candidates = np.delete(np.arange(n), i)

        # Calculate Euclidean distances
        distances = cdist(X[i:i+1], X[candidates])[0]

        # Select neighbors
        if method == "knn":
            selected = np.argsort(distances)[:k]
        else:
            selected = np.flatnonzero(distances <= radius)

        # Create edges
        neighbors = candidates[selected]

        rows.extend([i] * len(neighbors))
        cols.extend(neighbors)

        if weighted:
            weights.extend(1 / (1 + distances[selected]))
        else:
            weights.extend([1] * len(neighbors))

    # Construct sparse adjacency matrix
    graph = csr_matrix(
        (weights, (rows, cols)),
        shape=(n, n)
    )

    # Make the graph undirected
    return graph.maximum(graph.T)