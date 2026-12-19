from time import perf_counter

import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score

from src.components.load_data import load_dataset
from src.components.construct_graph import build_graph
from src.components.algorithms import cluster_graph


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
    graph_method="knn", radius=5.0
):


    # 1. Load dataset
    X, y = load_dataset(n_samples)

    # 2. Construct shared graph
    start = perf_counter()

    graph = build_graph(
        X,
        method=graph_method,
        k=k,
        radius=radius,
        weighted=weighted
    )

    graph_time = perf_counter() - start

    if graph.nnz == 0:
        raise ValueError(
            "Graph has no edges. Increase the radius or k."
        )

    # Structural statistics (outside the construction timer).
    degrees = np.asarray(graph.getnnz(axis=1)).ravel()
    graph_stats = {
        "vertices": graph.shape[0],
        "edges": graph.nnz // 2,
        "average_degree": float(degrees.mean()),
        "isolated_vertices": int(np.sum(degrees == 0)),
        "connected_components": int(
            connected_components(
                graph, directed=False, return_labels=False
            )
        )
    }

    # 3. Run selected clustering algorithms on the same graph.
    results = []

    for algorithm in algorithms:

        start = perf_counter()

        clusters = cluster_graph(
            graph, algorithm, n_clusters, seed
        )

        clustering_time = perf_counter() - start

        # 4. Evaluate
        scores = evaluate(y, clusters)

        result = {
            "graph_method": graph_method,
            "algorithm": algorithm,
            "samples": len(X),
            "dimensions": X.shape[1],
            "k": k if graph_method != "rnn" else None,
            "radius": radius if graph_method == "rnn" else None,
            "weighted": weighted,
            "seed": seed,
            "graph_time": graph_time,
            "clustering_time": clustering_time,
            **graph_stats,
            **scores
        }

        results.append(result)

    return results