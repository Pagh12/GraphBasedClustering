import random

import numpy as np
import igraph as ig

from sklearn.cluster import SpectralClustering


# -------------------- 1. Spectral Clustering --------------------

def spectral_clustering(graph, n_clusters, seed=42):
    model = SpectralClustering(
        n_clusters=n_clusters,
        affinity="precomputed",
        random_state=seed
    )

    return model.fit_predict(graph)


# -------------------- 2. Louvain --------------------

def louvain_clustering(graph, seed=42):
    ig.set_random_number_generator(random.Random(seed))

    g = ig.Graph.Weighted_Adjacency(
        graph,
        mode="undirected"
    )

    communities = g.community_multilevel(
        weights="weight"
    )

    return np.array(communities.membership)


# -------------------- Algorithm selection --------------------

def cluster_graph(graph, algorithm, n_clusters, seed=42):
    """Run the selected clustering algorithm on the supplied graph."""
    if algorithm == "spectral":
        return spectral_clustering(graph, n_clusters, seed)

    elif algorithm == "louvain":
        return louvain_clustering(graph, seed)

    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")