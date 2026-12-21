import numpy as np

from scipy.sparse import triu
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score

from src.components.load_data import load_dataset, reduce_dimensions
from src.components.load_data import load_dataset_rnn, reduce_dimensions_rnn
from src.components.construct_graph import build_graph, build_graph_rnn
from src.components.rnn import build_rnn_graph
from src.components.algorithms import cluster_graph
from src.components.measurement import measure


def evaluate(y, clusters):

    _, cluster_sizes = np.unique(
        clusters, return_counts=True
    )

    return {
        "ari": adjusted_rand_score(y, clusters),
        "nmi": normalized_mutual_info_score(y, clusters),
        "clusters_found": len(cluster_sizes),
        "largest_cluster": int(cluster_sizes.max()),
        "smallest_cluster": int(cluster_sizes.min()),
        "singleton_clusters": int(np.sum(cluster_sizes == 1)),
        "largest_cluster_fraction": cluster_sizes.max() / len(y)
    }


def run_pipeline(
    n_samples, k, n_clusters, algorithms,
    weighted=True, seed=42,
    graph_method="knn", radius=1275.0,
    n_features=784
):

    # 1. Load dataset
    X, y = load_dataset(n_samples)

    # 2. Reduce dimensionality using random projection
    if n_features != X.shape[1]:

        X, reduction_time, reduction_peak, reduction_extra = measure(
            reduce_dimensions,
            X,
            n_features
        )

    else:
        reduction_time = 0.0
        reduction_peak = None
        reduction_extra = 0.0

    # 3. Construct shared graph
    graph, graph_time, graph_peak, graph_extra = measure(
        build_graph,
        X,
        method=graph_method,
        k=k,
        radius=radius,
        weighted=weighted
    )

    if graph.nnz == 0:
        raise ValueError(
            "Graph has no edges. Increase the radius or k."
        )

    # Structural graph statistics
    degrees = np.asarray(graph.getnnz(axis=1)).ravel()

    graph_stats = {
        "vertices": graph.shape[0],
        "edges": graph.nnz // 2,
        "average_degree": float(degrees.mean()),
        "isolated_vertices": int(np.sum(degrees == 0)),
        "connected_components": int(
            connected_components(
                graph,
                directed=False,
                return_labels=False
            )
        )
    }

    # 4. Run selected clustering algorithms
    results = []

    for algorithm in algorithms:

        clusters, clustering_time, clustering_peak, clustering_extra = measure(
            cluster_graph,
            graph,
            algorithm,
            n_clusters,
            seed
        )

        # 5. Evaluate clustering quality
        scores = evaluate(y, clusters)

        # 6. Collect results
        result = {
            "graph_method": graph_method,
            "algorithm": algorithm,
            "samples": len(X),
            "dimensions": X.shape[1],
            "k": k if graph_method != "rnn" else None,
            "radius": radius if graph_method == "rnn" else None,
            "weighted": weighted,
            "seed": seed,

            # Runtime
            "reduction_time": reduction_time,
            "graph_time": graph_time,
            "clustering_time": clustering_time,

            # Memory usage (MiB)
            "reduction_peak_memory_mib": reduction_peak,
            "reduction_extra_memory_mib": reduction_extra,

            "graph_peak_memory_mib": graph_peak,
            "graph_extra_memory_mib": graph_extra,

            "clustering_peak_memory_mib": clustering_peak,
            "clustering_extra_memory_mib": clustering_extra,

            # Graph statistics
            **graph_stats,

            # Evaluation metrics
            **scores
        }

        results.append(result)

    return results


# ==================== rNN and LSH rNN pipeline (previously pipeline_rnn.py) ====================

RADIUS_METHODS = ("rnn", "lsh_rnn")


def evaluate_rnn(y, clusters):

    _, cluster_sizes = np.unique(
        clusters, return_counts=True
    )

    return {
        "ari": adjusted_rand_score(y, clusters),
        "nmi": normalized_mutual_info_score(y, clusters),
        "ami": adjusted_mutual_info_score(y, clusters),
        "clusters_found": len(cluster_sizes),
        "largest_cluster": int(cluster_sizes.max()),
        "smallest_cluster": int(cluster_sizes.min()),
        "singleton_clusters": int(np.sum(cluster_sizes == 1)),
        "largest_cluster_fraction": cluster_sizes.max() / len(y)
    }


# -------------------- LSH edge recall --------------------

_exact_cache = {}


def edge_recall(graph, X, radius, metric, data_key):
    """Fraction of the exact rNN edges found by the LSH graph."""
    key = (data_key, metric, radius)

    if key not in _exact_cache:
        _exact_cache.clear()
        exact, _ = build_rnn_graph(X, radius, metric, weighted=False)
        _exact_cache[key] = triu(exact, k=1).tocsr()

    exact = _exact_cache[key]

    if exact.nnz == 0:
        return float("nan")

    return triu(graph, k=1).tocsr().multiply(exact).count_nonzero() / exact.nnz


# -------------------- Pipeline --------------------

def run_pipeline_rnn(
    n_samples, k, n_clusters, algorithms,
    weighted=True, seed=42,
    graph_method="knn", radius=5.0,
    n_features=784,
    metric="euclidean",
    lsh_hashes=8, lsh_tables=10, lsh_width=None,
    compute_recall=True
):
    is_radius_graph = graph_method in RADIUS_METHODS

    # 1. Load dataset
    X, y = load_dataset_rnn(n_samples)

    # 2. Reduce dimensionality using PCA
    if n_features != X.shape[1]:

        X, pca_time, pca_peak, pca_extra = measure(
            reduce_dimensions_rnn,
            X,
            n_features
        )

    else:
        pca_time = 0.0
        pca_peak = None
        pca_extra = 0.0

    # 3. Construct shared graph
    (graph, graph_info), graph_time, graph_peak, graph_extra = measure(
        build_graph_rnn,
        X,
        method=graph_method,
        k=k,
        radius=radius,
        weighted=weighted,
        metric=metric,
        lsh_hashes=lsh_hashes,
        lsh_tables=lsh_tables,
        lsh_width=lsh_width,
        seed=seed
    )

    if graph.nnz == 0 and not is_radius_graph:
        raise ValueError(
            "Graph has no edges. Increase the radius or k."
        )

    # Structural graph statistics
    degrees = np.asarray(graph.getnnz(axis=1)).ravel()

    graph_stats = {
        "vertices": graph.shape[0],
        "edges": graph.nnz // 2,
        "average_degree": float(degrees.mean()),
        "isolated_vertices": int(np.sum(degrees == 0)),
        "connected_components": int(
            connected_components(
                graph,
                directed=False,
                return_labels=False
            )
        )
    }

    radius_stats = {}

    if is_radius_graph:
        radius_stats = {
            "metric": metric,
            "isolated_fraction": float(np.mean(degrees == 0)),
            **graph_info
        }

        if graph_method == "lsh_rnn":
            radius_stats["lsh_hashes"] = lsh_hashes
            radius_stats["lsh_tables"] = lsh_tables

            if compute_recall:
                radius_stats["edge_recall"] = edge_recall(
                    graph, X, radius, metric,
                    data_key=(n_samples, X.shape[1])
                )

    # 4. Run selected clustering algorithms
    results = []

    for algorithm in algorithms:

        result = {
            "graph_method": graph_method,
            "algorithm": algorithm,
            "samples": len(X),
            "dimensions": X.shape[1],
            "k": k if not is_radius_graph else None,
            "radius": radius if is_radius_graph else None,
            "weighted": weighted,
            "seed": seed,

            # Runtime
            "pca_time": pca_time,
            "graph_time": graph_time,

            # Memory usage (MiB)
            "pca_peak_memory_mib": pca_peak,
            "pca_extra_memory_mib": pca_extra,

            "graph_peak_memory_mib": graph_peak,
            "graph_extra_memory_mib": graph_extra,

            # Graph statistics
            **graph_stats,
            **radius_stats,
        }

        if graph.nnz == 0:
            result["status"] = "no_edges"
            results.append(result)
            continue

        if is_radius_graph:
            try:
                outcome = measure(cluster_graph, graph, algorithm, n_clusters, seed)
            except Exception as error:
                result["status"] = f"error: {error}"
                results.append(result)
                continue
        else:
            outcome = measure(cluster_graph, graph, algorithm, n_clusters, seed)

        clusters, clustering_time, clustering_peak, clustering_extra = outcome

        # 5. Evaluate clustering quality
        result.update({
            "status": "ok",
            "clustering_time": clustering_time,
            "clustering_peak_memory_mib": clustering_peak,
            "clustering_extra_memory_mib": clustering_extra,
            **evaluate_rnn(y, clusters)
        })

        # 6. Collect results
        results.append(result)

    return results
