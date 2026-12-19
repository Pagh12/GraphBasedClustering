from math import isfinite

from sklearn.neighbors import NearestNeighbors


# -------------------- 1. kNN and mutual kNN --------------------

def build_knn_graph(X, k, weighted=False, mutual=False):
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
    return build_knn_graph(X, k, weighted=weighted, mutual=True)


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
        adjacency.data = 1.0 / (1.0 + adjacency.data)
    else:
        adjacency = model.radius_neighbors_graph(mode="connectivity")

    return adjacency.maximum(adjacency.T)


# -------------------- 3. Graph selection --------------------

def build_graph(X, method="knn", k=10, radius=5.0, weighted=False):
    """Select a graph-construction method."""
    if method in ("knn", "exact"):
        return build_knn_graph(X, k, weighted)

    elif method == "mutual_knn":
        return build_mutual_knn_graph(X, k, weighted)

    elif method == "rnn":
        return build_radius_graph(X, radius, weighted)

    else:
        raise ValueError(f"Unknown graph method: {method}")
