import csv
import gc
import random
import time
from pathlib import Path

import h5py
import igraph as ig
import numpy as np
import psutil
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.decomposition import PCA

from src.components.algorithms_rnn import spectral_largest_component
from src.components.measurement import measure
from src.components.rnn import (build_lsh_rnn_graph, build_rnn_graph, bucket_ids,
                                hash_codes, prepare, random_table, tile_distances)
from src.pipeline_rnn import evaluate
from src.plot import save_results

METRICS = ["euclidean", "cosine"]
GRAPH_METHODS = ["rnn", "lsh_rnn"]
ALGORITHMS = ["spectral_lcc", "louvain"]

SMALL_SIZES = [50_000, 100_000, 250_000]
LARGE_SIZES = [500_000, 1_000_000, 2_000_000, 4_000_000, 8_100_000]
LARGE_COMBINATIONS = [("euclidean", "lsh_rnn", "louvain"), ("cosine", "lsh_rnn", "louvain")]

N_COMPONENTS = 50
TARGET_DEGREE = 20
N_QUERIES = 1000
LSH_TARGET_RECALL = 0.9
N_CLUSTERS = 10
SEED = 42
LOUVAIN_BYTES_PER_EDGE = 200

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "Data" / "Raw"
FEATURES = ROOT / "Data" / "Processed" / f"mnist8m_pca{N_COMPONENTS}.npy"
LABELS = ROOT / "Data" / "Processed" / "mnist8m_labels.npy"
RESULTS_FILE = "large_benchmark.csv"


# -------------------- Data --------------------

def prepare_features(fit_samples=200_000, chunk=200_000):
    """PCA of all images, computed once and cached on disk."""
    if FEATURES.exists() and LABELS.exists():
        return

    FEATURES.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(RAW_DIR / "MNIST8M_data.h5", "r") as file:
        data = file["MNIST8M"]
        n = data.shape[1]
        read = lambda s, e: data[:, s:e].T.astype(np.float32) / 255.0

        block = fit_samples // 20
        sample = np.vstack([read(s, s + block) for s in np.linspace(0, n - block, 20).astype(int)])
        pca = PCA(n_components=N_COMPONENTS, svd_solver="randomized", random_state=SEED).fit(sample)
        del sample

        features = np.lib.format.open_memmap(FEATURES, mode="w+", dtype=np.float32, shape=(n, N_COMPONENTS))
        for s in range(0, n, chunk):
            features[s:s + chunk] = pca.transform(read(s, min(s + chunk, n)))
            print(f"  PCA: {min(s + chunk, n):,} / {n:,}", flush=True)
        features.flush()

    np.save(LABELS, np.loadtxt(RAW_DIR / "labels.txt", dtype=np.int64, max_rows=n))
    print(f"  explained variance: {pca.explained_variance_ratio_.sum():.3f}")


def load_features(n):
    return np.array(np.load(FEATURES, mmap_mode="r")[:n]), np.array(np.load(LABELS, mmap_mode="r")[:n])


# -------------------- Radius and LSH parameters --------------------

def query_tiles(X, sq, queries, metric, batch=250, chunk=100_000):
    for qs in range(0, len(queries), batch):
        q = queries[qs:qs + batch]
        for cs in range(0, len(X), chunk):
            D = tile_distances(X[q], X[cs:cs + chunk], sq[q], sq[cs:cs + chunk], metric)
            own = (q >= cs) & (q < cs + chunk)
            D[np.flatnonzero(own), q[own] - cs] = np.inf
            yield q, cs, D


def estimate_radius(X, metric, n_bins=4000):
    """Radius giving TARGET_DEGREE neighbors on average, and the exact r-near pairs of the queries."""
    X = prepare(X, metric)
    sq = np.einsum("ij,ij->i", X, X)
    queries = np.sort(np.random.default_rng(SEED).choice(len(X), min(N_QUERIES, len(X)), replace=False))

    first = next(query_tiles(X, sq, queries[:100], metric))[2]
    first = first[np.isfinite(first) & (first > 0)]
    high = float(np.median(first))
    edges = np.r_[0.0, np.geomspace(max(first.min() / 2, high * 1e-4), high, n_bins)]

    counts = np.zeros(n_bins, dtype=np.int64)
    for _, _, D in query_tiles(X, sq, queries, metric):
        counts += np.histogram(D[D <= high], bins=edges)[0]
    index = np.searchsorted(np.cumsum(counts) / len(queries), TARGET_DEGREE)
    radius = float(edges[min(index + 1, n_bins)])

    near_a, near_b = [], []
    for q, cs, D in query_tiles(X, sq, queries, metric):
        qi, xi = np.nonzero(D <= radius)
        near_a.append(q[qi])
        near_b.append(xi + cs)

    return radius, np.concatenate(near_a), np.concatenate(near_b)


def tune_lsh(X, radius, metric, near_a, near_b, max_tables=50, max_hashes=40, sample=50_000):
    """Cheapest (k, L) that finds LSH_TARGET_RECALL of the true r-near pairs."""
    rng = np.random.default_rng(0)
    X = prepare(X, metric)
    n = len(X)
    width = 2.0 * radius if metric == "euclidean" else None

    if len(near_a) > 20_000:
        pick = rng.choice(len(near_a), 20_000, replace=False)
        near_a, near_b = near_a[pick], near_b[pick]
    S = X[rng.choice(n, min(sample, n), replace=False)]

    best = None
    for k in range(1, max_hashes + 1):
        collide = np.zeros((len(near_a), max_tables), dtype=bool)
        p_rand = []
        for t in range(max_tables):
            a, b = random_table(X.shape[1], k, width, metric, rng)
            collide[:, t] = np.all(hash_codes(X[near_a], a, b, width, metric)
                                   == hash_codes(X[near_b], a, b, width, metric), axis=1)
            if t < 3:
                _, c = np.unique(bucket_ids(hash_codes(S, a, b, width, metric), rng), return_counts=True)
                p_rand.append(np.sum(c * (c - 1) / 2) / (len(S) * (len(S) - 1) / 2))

        recall = np.logical_or.accumulate(collide, axis=1).mean(axis=0)
        if recall[-1] < LSH_TARGET_RECALL:
            break
        tables = int(np.argmax(recall >= LSH_TARGET_RECALL)) + 1
        cost = tables * np.mean(p_rand) * n * (n - 1) / 2 + n * k * tables
        if best is None or cost < best[2]:
            best = (k, tables, cost)

    return best[:2] if best else (1, max_tables)


# -------------------- Clustering --------------------

def louvain(upper, n):
    """igraph Louvain on an edge list (faster than Weighted_Adjacency)."""
    ig.set_random_number_generator(random.Random(SEED))
    g = ig.Graph(n=n, edges=np.column_stack([upper.row, upper.col]))
    g.es["weight"] = upper.data.astype(np.float64)
    return np.array(g.community_multilevel(weights="weight").membership)


def check_memory(n_edges):
    needed = n_edges * LOUVAIN_BYTES_PER_EDGE
    available = psutil.virtual_memory().available
    if needed > 0.9 * available:
        raise MemoryError(f"needs ~{needed / 2**30:.1f} GB, {available / 2**30:.1f} GB available")


# -------------------- Experiment --------------------

def plan(metric, n):
    if n in SMALL_SIZES:
        return {method: ALGORITHMS for method in GRAPH_METHODS}
    todo = {}
    for m, method, algorithm in LARGE_COMBINATIONS:
        if m == metric:
            todo.setdefault(method, []).append(algorithm)
    return todo


def main():
    prepare_features()

    path = ROOT / "results" / RESULTS_FILE
    rows = list(csv.DictReader(path.open())) if path.exists() else []
    done = {(r["samples"], r["metric"], r["graph_method"], r["algorithm"]) for r in rows if r.get("step") == "cluster"}
    failed = {(r["metric"], r["graph_method"], r["algorithm"]) for r in rows
              if r.get("step") == "cluster" and r["status"] not in ("ok",) and not r["status"].startswith("skipped")}

    n_total = len(np.load(LABELS, mmap_mode="r"))
    order = [(m, n) for n in SMALL_SIZES for m in METRICS] + [(m, n) for n in LARGE_SIZES for m in METRICS]

    for metric, n in order:
        if n > n_total:
            continue

        todo = {method: [a for a in algorithms
                         if (str(n), metric, method, a) not in done and (metric, method, a) not in failed]
                for method, algorithms in plan(metric, n).items()}
        todo = {method: algorithms for method, algorithms in todo.items() if algorithms}
        if not todo:
            continue

        X, y = load_features(n)
        start = time.perf_counter()
        radius, near_a, near_b = estimate_radius(X, metric)
        k, L = tune_lsh(X, radius, metric, near_a, near_b)
        print(f"\n=== {metric} n={n:,}: r={radius:.4f}, LSH k={k} L={L} "
              f"({time.perf_counter() - start:.0f}s)", flush=True)

        for m_index, (method, algorithms) in enumerate(todo.items()):

            base = {"experiment": "large_scalability", "step": "cluster", "samples": n,
                    "metric": metric, "graph_method": method, "dimensions": N_COMPONENTS,
                    "target_degree": TARGET_DEGREE, "radius": radius, "seed": SEED, "weighted": True,
                    "lsh_hashes": k if method == "lsh_rnn" else None,
                    "lsh_tables": L if method == "lsh_rnn" else None}

            if method == "rnn":
                (graph, info), t, peak, _ = measure(build_rnn_graph, X, radius, metric)
            else:
                (graph, info), t, peak, _ = measure(build_lsh_rnn_graph, X, radius, metric,
                                                    n_hashes=k, n_tables=L, seed=SEED)
            if m_index == len(todo) - 1:
                X = None

            degrees = np.diff(graph.indptr)
            base.update({
                "graph_time": t, "graph_peak_memory_mib": peak, "edges": graph.nnz // 2,
                "average_degree": degrees.mean(), "isolated_fraction": np.mean(degrees == 0),
                "connected_components": connected_components(graph, directed=False, return_labels=False),
                "edge_recall": float(np.mean(np.asarray(graph[near_a, near_b]).ravel() > 0)),
                **info,
            })
            print(f"    {method}: graph {t:.0f}s, {graph.nnz // 2:,} edges, "
                  f"recall {base['edge_recall']:.3f}", flush=True)

            for a_index, algorithm in enumerate(algorithms):
                row = {**base, "algorithm": algorithm}
                try:
                    if algorithm == "spectral_lcc":
                        clusters, t, peak, _ = measure(spectral_largest_component, graph, N_CLUSTERS, SEED)
                    else:
                        upper, n_nodes = sp.triu(graph, k=1).tocoo(), graph.shape[0]
                        if a_index == len(algorithms) - 1:
                            graph = None
                            gc.collect()
                        check_memory(upper.nnz)
                        clusters, t, peak, _ = measure(louvain, upper, n_nodes)
                        del upper
                    row.update({"status": "ok", "clustering_time": t,
                                "clustering_peak_memory_mib": peak, **evaluate(y, clusters)})
                    print(f"    {method} + {algorithm}: {t:.0f}s, AMI {row['ami']:.3f}", flush=True)
                except MemoryError as error:
                    row["status"] = f"skipped: not enough memory: {error}"
                    print(f"    {method} + {algorithm}: {row['status']}", flush=True)
                except Exception as error:
                    row["status"] = f"error: {error}"
                    failed.add((metric, method, algorithm))
                    print(f"    {method} + {algorithm}: {row['status']}", flush=True)

                rows.append(row)
                save_results(rows, RESULTS_FILE)

            graph = None
            gc.collect()


    print(f"\nResults: {path}")


if __name__ == "__main__":
    main()
