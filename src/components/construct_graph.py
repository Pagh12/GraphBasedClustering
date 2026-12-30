from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

from src.components.rnn import build_lsh_rnn_graph, build_rnn_graph, prepare


# -------------------- 1. kNN --------------------

def knn_lsh(X, k,
            n_tables,      # OR: share a bucket in at least one table
            n_hashes,      # AND: agree on all hash values within a table
            bucket_width,  # Width of the segments on each random line
            seed=42):
    """Find (up to) k approximate nearest neighbors of every point using LSH."""
    rng = np.random.default_rng(seed)

    # Hash every point into one bucket per table.
    buckets_of_point = [[] for _ in range(len(X))]

    for _ in range(n_tables):
        # Project onto random lines and cut each line into segments.
        lines = rng.normal(size=(X.shape[1], n_hashes))
        offsets = rng.uniform(0, bucket_width, size=n_hashes)
        segments = np.floor((X @ lines + offsets) / bucket_width).astype(int)

        table = defaultdict(list)
        for i, key in enumerate(segments):
            bucket = table[tuple(key)]
            bucket.append(i)
            buckets_of_point[i].append(bucket)

    # Compare each point only with the points sharing a bucket with it.
    rows, columns, distances = [], [], []

    for i in range(len(X)):
        candidates = set().union(*buckets_of_point[i]) - {i}
        candidates = np.array(list(candidates), dtype=int)

        d = np.linalg.norm(X[candidates] - X[i], axis=1)
        nearest = np.argsort(d)[:k]

        rows.extend([i] * len(nearest))
        columns.extend(candidates[nearest])
        distances.extend(d[nearest])

    return rows, columns, np.array(distances)


def chord(radius, metric):
    """Euclidean radius between unit-length rows that matches a cosine radius."""
    return radius if metric == "euclidean" else float(np.sqrt(2.0 * radius))


def build_knn_graph_metric(
    X, k, metric="euclidean", weighted=True, lsh=False,
    n_hashes=4, n_tables=10, bucket_width=None, seed=42
):
    """Exact or LSH kNN graph with Euclidean or cosine distance and 1 / (1 + d) weights."""
    if not 1 <= k < len(X):
        raise ValueError("k must be between 1 and n_samples - 1")

    # Cosine: on unit-length rows the Euclidean neighbors are the cosine neighbors.
    X = prepare(X, metric)
    n = len(X)

    if lsh:
        rows, cols, dists = knn_lsh(
            X, k,
            n_tables=n_tables,
            n_hashes=n_hashes,
            bucket_width=bucket_width,
            seed=seed
        )
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)

    else:
        model = NearestNeighbors(n_neighbors=k, algorithm="brute", metric="euclidean")
        dists, cols = model.fit(X).kneighbors()
        rows = np.repeat(np.arange(n), k)
        cols, dists = cols.ravel(), dists.ravel()

    if metric == "cosine":
        dists = dists ** 2 / 2.0

    weights = 1.0 / (1.0 + dists) if weighted else np.ones(len(dists))
    adjacency = csr_matrix((weights.astype(np.float32), (rows, cols)), shape=(n, n))

    info = {"found_neighbor_fraction": len(rows) / (n * k)}
    if lsh:
        info["lsh_bucket_width"] = bucket_width

    return adjacency.maximum(adjacency.T), info


# -------------------- 2. Graph selection --------------------

def build_graph_rnn(
    X, method="knn", k=10, radius=5.0, weighted=False,
    metric="euclidean", lsh_hashes=8, lsh_tables=10, lsh_width=None, seed=42
):
    """Graph selection for the rNN and kNN experiments. Returns (graph, info)."""
    if method in ("knn", "lsh_knn"):
        is_lsh = method == "lsh_knn"
        return build_knn_graph_metric(
            X, k, metric, weighted,
            lsh=is_lsh,
            n_hashes=lsh_hashes,
            n_tables=lsh_tables,
            bucket_width=(lsh_width or 2.0 * chord(radius, metric)) if is_lsh else None,
            seed=seed
        )

    elif method == "rnn":
        return build_rnn_graph(X, radius, metric, weighted)

    elif method == "lsh_rnn":
        return build_lsh_rnn_graph(
            X, radius, metric, weighted,
            n_hashes=lsh_hashes,
            n_tables=lsh_tables,
            bucket_width=lsh_width,
            seed=seed
        )

    else:
        raise ValueError(f"Unknown graph method: {method}")
