from collections import defaultdict
from math import isfinite

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

from src.components.rnn import build_lsh_rnn_graph, build_rnn_graph, prepare


# -------------------- Edge weights --------------------

def gaussian_weights(distances):
    """Convert distances into similarities with the Gaussian kernel."""
    # Dividing by the median keeps the weights from all becoming 0.
    return np.exp(-(distances / np.median(distances)) ** 2)


# -------------------- 1. kNN --------------------

def knn_lsh(X, k, distance="euclidean",
            n_tables=40,          # OR: share a bucket in at least one table
            n_hashes=12,          # AND: agree on all hash values within a table
            bucket_width=5100.0,  # Width of the segments on each random line
            seed=42):
    """Find (up to) k approximate nearest neighbors of every point using LSH."""
    if distance != "euclidean":
        raise ValueError(f"Unknown distance measure: {distance}")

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


def build_knn_graph(X, k, weighted=False, distance="euclidean"):
    """Connect k approximate nearest neighbors found with LSH."""
    if not 1 <= k < len(X):
        raise ValueError("k must be between 1 and n_samples - 1")

    rows, columns, distances = knn_lsh(X, k, distance)

    if weighted:
        weights = gaussian_weights(distances)
    else:
        weights = np.ones(len(distances))

    adjacency = csr_matrix((weights, (rows, columns)), shape=(len(X), len(X)))

    # Union: either vertex can select the other.
    return adjacency.maximum(adjacency.T)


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


# -------------------- 2. Radius-based graph --------------------

def build_radius_graph(X, radius, weighted=False):
    """Connect every pair of distinct points within the radius."""
    if not isfinite(radius) or radius <= 0:
        raise ValueError("radius must be positive and finite")

    model = NearestNeighbors(
        radius=radius,
        algorithm="brute",
        metric="euclidean"
    )
    model.fit(X)

    # Omit the query matrix so each point excludes itself.
    if weighted:
        adjacency = model.radius_neighbors_graph(mode="distance")
        adjacency.data = gaussian_weights(adjacency.data)
    else:
        adjacency = model.radius_neighbors_graph(mode="connectivity")

    return adjacency.maximum(adjacency.T)


# -------------------- 3. Graph selection --------------------

def build_graph(X, method="knn", k=10, radius=1275.0, weighted=False,
                distance="euclidean"):
    """Select a graph-construction method."""
    if method == "knn":
        return build_knn_graph(X, k, weighted, distance)

    elif method == "rnn":
        return build_radius_graph(X, radius, weighted)

    else:
        raise ValueError(f"Unknown graph method: {method}")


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
