from sklearn.neighbors import NearestNeighbors

from src.components.rnn import build_lsh_rnn_graph, build_rnn_graph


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


# -------------------- 2. Graph selection --------------------

def build_graph(
    X, method="knn", k=10, radius=5.0, weighted=False,
    metric="euclidean", lsh_hashes=8, lsh_tables=10, lsh_width=None, seed=42
):
    """Select a graph-construction method. Returns (graph, info)."""
    if method in ("knn", "exact"):
        return build_knn_graph(X, k, weighted), {}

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
