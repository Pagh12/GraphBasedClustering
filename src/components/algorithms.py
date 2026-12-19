import random

import numpy as np
import igraph as ig

from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.sparse.csgraph import connected_components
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


# -------------------- 3. Label Propagation --------------------

def label_propagation_clustering(graph, seed=42):
    ig.set_random_number_generator(random.Random(seed))

    g = ig.Graph.Weighted_Adjacency(
        graph,
        mode="undirected"
    )

    communities = g.community_label_propagation(
        weights="weight"
    )

    return np.array(communities.membership)


# -------------------- 4. MST Clustering --------------------

def mst_clustering(graph, n_clusters):
    # Convert similarities to strictly positive edge costs.
    costs = graph.copy()
    costs.data = 1.0 / costs.data

    # A disconnected graph produces a minimum spanning forest.
    tree = minimum_spanning_tree(costs)

    n_components, labels = connected_components(
        tree,
        directed=False
    )

    # We cannot merge disconnected components by removing edges.
    if n_components >= n_clusters:
        return labels

    edges_to_remove = n_clusters - n_components

    # Remove the most expensive remaining edges.
    largest_edges = np.argsort(tree.data)[-edges_to_remove:]
    tree.data[largest_edges] = 0
    tree.eliminate_zeros()

    # Each remaining connected component is a cluster.
    _, labels = connected_components(
        tree,
        directed=False
    )

    return labels


# -------------------- Algorithm selection --------------------

def cluster_graph(graph, algorithm, n_clusters, seed=42):
    """Run the selected clustering algorithm on the supplied graph."""
    if algorithm == "spectral":
        return spectral_clustering(graph, n_clusters, seed)

    elif algorithm == "louvain":
        return louvain_clustering(graph, seed)

    elif algorithm == "label_propagation":
        return label_propagation_clustering(graph, seed)

    elif algorithm == "mst":
        return mst_clustering(graph, n_clusters)

    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")