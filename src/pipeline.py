import numpy as np

from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score

from src.components.load_data import load_dataset, reduce_dimensions
from src.components.construct_graph import build_graph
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
    graph_method="knn", radius=5.0,
    n_features=784, search="exact",
    bucket_width=5.0, n_hashes=3, n_tables=12, lsh_seed=42
):

    # 1. Load dataset
    X, y = load_dataset(n_samples)

    # 2. Reduce dimensionality using PCA
    if n_features != X.shape[1]:

        X, pca_time, pca_peak, pca_extra = measure(
            reduce_dimensions,
            X,
            n_features
        )

    else:
        pca_time = 0.0
        pca_peak = None
        pca_extra = 0.0

    # 3. Construct shared graph
    graph, graph_time, graph_peak, graph_extra = measure(
        build_graph,
        X,
        method=graph_method,
        k=k,
        radius=radius,
        weighted=weighted,
        search=search,
        bucket_width=bucket_width,
        n_hashes=n_hashes,
        n_tables=n_tables,
        lsh_seed=lsh_seed
    )

    if graph.nnz == 0:
        raise ValueError(
            "Graph has no edges. Increase the radius, k, or LSH candidate coverage."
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
            "search": search,
            "bucket_width": bucket_width if search == "lsh" else None,
            "n_hashes": n_hashes if search == "lsh" else None,
            "n_tables": n_tables if search == "lsh" else None,
            "lsh_seed": lsh_seed if search == "lsh" else None,
            "samples": len(X),
            "dimensions": X.shape[1],
            "k": k if graph_method != "rnn" else None,
            "radius": radius if graph_method == "rnn" else None,
            "weighted": weighted,
            "seed": seed,

            # Runtime
            "pca_time": pca_time,
            "graph_time": graph_time,
            "clustering_time": clustering_time,

            # Memory usage (MiB)
            "pca_peak_memory_mib": pca_peak,
            "pca_extra_memory_mib": pca_extra,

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