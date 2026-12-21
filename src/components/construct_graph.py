from collections import defaultdict
from math import isfinite

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
from src.components.rnn import build_lsh_rnn_graph, build_rnn_graph



# -------------------- Edge weights --------------------

def gaussian_weights(distances):
    """Convert distances into similarities with the Gaussian kernel."""
    # Dividing by the median keeps the weights from all becoming 0.
    return np.exp(-(distances / np.median(distances)) ** 2)


# -------------------- 1. kNN --------------------

def knn_lsh(X, k, distance="euclidean"):
    """Find (up to) k approximate nearest neighbors of every point using LSH."""
    if distance != "euclidean":
        raise ValueError(f"Unknown distance measure: {distance}")

    n_tables = 40        # OR: share a bucket in at least one table
    n_hashes = 12        # AND: agree on all hash values within a table
    bucket_width = 5100.0  # Width of the segments on each random line
    rng = np.random.default_rng(42)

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


# ==================== rNN pipeline graphs: exact kNN, mutual kNN, rNN, LSH rNN (previously construct_graph_rnn.py) ====================

# -------------------- 1. kNN and mutual kNN --------------------

def build_exact_knn_graph(X, k, weighted=False, mutual=False):
    """Connect k nearest neighbors using exact Euclidean search."""
    if not 1 <= k < len(X):
        raise ValueError("k must be between 1 and n_samples - 1")

    model = NearestNeighbors(
        n_neighbors=k,
        algorithm="brute",
        metric="euclidean"
    )
    model.fit(X)

    if weighted:
        adjacency = model.kneighbors_graph(mode="distance")
        # Convert distances into positive similarity weights.
        adjacency.data = 1.0 / (1.0 + adjacency.data)
    else:
        adjacency = model.kneighbors_graph(mode="connectivity")

    if mutual:
        # Intersection: both vertices must select each other.
        return adjacency.minimum(adjacency.T)

    # Union: either vertex can select the other.
    return adjacency.maximum(adjacency.T)


def build_mutual_knn_graph(X, k, weighted=False):
    """Keep only reciprocal nearest-neighbor relationships."""
    return build_exact_knn_graph(X, k, weighted=weighted, mutual=True)


# -------------------- 2. Graph selection --------------------

def build_graph_rnn(
    X, method="knn", k=10, radius=5.0, weighted=False,
    metric="euclidean", lsh_hashes=8, lsh_tables=10, lsh_width=None, seed=42
):
    """Select a graph-construction method. Returns (graph, info)."""
    if method in ("knn", "exact"):
        return build_exact_knn_graph(X, k, weighted), {}

    elif method == "mutual_knn":
        return build_mutual_knn_graph(X, k, weighted), {}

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
