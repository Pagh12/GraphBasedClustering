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
from sklearn.neighbors import NearestNeighbors

from src.components.algorithms import spectral_largest_component
from src.components.construct_graph import build_graph_rnn, chord
from src.components.measurement import measure
from src.components.rnn import bucket_ids, hash_codes, prepare, random_table, tile_distances
from src.pipeline import evaluate, run_pipeline, run_pipeline_rnn
from src.plot import save_results


def run_experiment(
    experiment,
    n_samples,
    n_features,
    graph_config,
    weighted,
    algorithms,
    seeds,
    all_results
):

    for seed in seeds:

        print(
            f"\n--- {experiment} | "
            f"{n_samples} samples | "
            f"{n_features} features | "
            f"{graph_config['graph_method']} | "
            f"weighted={weighted} | "
            f"seed={seed} ---"
        )

        results = run_pipeline(
            n_samples=n_samples,
            n_features=n_features,
            n_clusters=10,
            weighted=weighted,
            seed=seed,
            algorithms=algorithms,
            **graph_config
        )

        for result in results:

            result["experiment"] = experiment

            print(f"\n{result['algorithm']}")

            for name, value in result.items():
                print(f"{name}: {value}")

        all_results.extend(results)

        # Save progress after each completed pipeline
        save_results(all_results)


def main():

    all_results = []

    seeds = [42, 43, 44]

    sample_sizes = [1000, 5000, 10000, 25000]

    feature_sizes = [50, 200, 400, 784]

    graph_configs = [
        {
            "graph_method": "knn",
            "k": 20,
            "radius": None
        },
        {
            "graph_method": "rnn",
            "k": None,
            "radius": 1785.0
        }
    ]

    algorithms = [
        "spectral",
        "louvain"
    ]

    knn_config = graph_configs[0]

    # Enable or disable individual experiments
    run_sample_scalability = True
    run_dimension_scalability = True
    run_weight_comparison = True

    # -------------------- Experiment 1 --------------------
    # Sample size scalability
    # Fixed dimensionality, varying number of samples

    if run_sample_scalability:

        for n_samples in sample_sizes:

            for graph_config in graph_configs:

                run_experiment(
                    experiment="sample_scalability",
                    n_samples=n_samples,
                    n_features=784,
                    graph_config=graph_config,
                    weighted=True,
                    algorithms=algorithms,
                    seeds=seeds,
                    all_results=all_results
                )

    # -------------------- Experiment 2 --------------------
    # Dimensionality scalability
    # Fixed number of samples, varying dimensionality

    if run_dimension_scalability:

        for n_features in feature_sizes:

            run_experiment(
                experiment="dimension_scalability",
                n_samples=5000,
                n_features=n_features,
                graph_config=knn_config,
                weighted=True,
                algorithms=algorithms,
                seeds=seeds,
                all_results=all_results
            )

    # -------------------- Experiment 3 --------------------
    # Weighted vs. unweighted graphs

    if run_weight_comparison:

        for weighted in [False, True]:

            run_experiment(
                experiment="weight_comparison",
                n_samples=5000,
                n_features=784,
                graph_config=knn_config,
                weighted=weighted,
                algorithms=algorithms,
                seeds=seeds,
                all_results=all_results
            )

    # -------------------- Save results --------------------

    output_path = save_results(all_results)

    print(f"\nTotal results: {len(all_results)}")
    print(f"Results saved to: {output_path}")


# ==================== rNN and kNN experiments ====================

RNN_RESULTS_FILE = "rnn_benchmark.csv"
KNN_RESULTS_FILE = "knn_benchmark.csv"

SEEDS = [42]
RNN_ALGORITHMS = ["louvain", "spectral_lcc"]
RNN_METRICS = ["euclidean", "cosine"]

N_SAMPLES = 10000
N_FEATURES = 784
RNN_N_CLUSTERS = 10

RADII = {"euclidean": [5.5, 6.0, 6.5], "cosine": [0.15, 0.20, 0.25]}
K_VALUES = [10, 20, 50]
LSH_DEFAULT = {"euclidean": {"lsh_hashes": 4, "lsh_tables": 10},
               "cosine": {"lsh_hashes": 8, "lsh_tables": 10}}

LSH_RADIUS = {"euclidean": 6.5, "cosine": 0.20}
KNN_K = 20
LSH_HASHES = {"euclidean": [2, 4, 8], "cosine": [4, 8, 16]}
LSH_TABLES = [5, 10, 20]

SAMPLE_SIZES = [5000, 10000, 25000, 50000]
SPECTRAL_MAX_SAMPLES = None   # e.g. 25000 to run only Louvain above it
KNN_SPECTRAL_MAX_SAMPLES = 25000


def run_rnn_experiment(experiment, configs, all_results,
                       results_file=RNN_RESULTS_FILE, spectral_max_samples=SPECTRAL_MAX_SAMPLES):

    for config in configs:
        for seed in SEEDS:

            n = config.get("n_samples", N_SAMPLES)
            algorithms = RNN_ALGORITHMS
            if spectral_max_samples and n > spectral_max_samples:
                algorithms = [a for a in RNN_ALGORITHMS if not a.startswith("spectral")]

            settings = {"n_samples": N_SAMPLES, "n_features": N_FEATURES, "n_clusters": RNN_N_CLUSTERS,
                        "k": None, "algorithms": algorithms, "weighted": True, "seed": seed, **config}

            print(f"\n--- {experiment} | " + " | ".join(
                f"{key}={value}" for key, value in config.items()) + f" | seed={seed} ---")

            results = run_pipeline_rnn(**settings)

            for result in results:
                result["experiment"] = experiment
                print(f"{result['algorithm']:>12}: {result.get('status')} "
                      f"AMI={result.get('ami', float('nan')):.3f} "
                      f"clusters={result.get('clusters_found')} edges={result['edges']} "
                      f"graph={result['graph_time']:.2f}s "
                      f"cluster={result.get('clustering_time', float('nan')):.2f}s"
                      + (f" recall={result['edge_recall']:.3f}" if "edge_recall" in result else ""))

            all_results.extend(results)
            save_results(all_results, results_file)


def rnn_configs():
    return [{"graph_method": "rnn", "radius": r, "metric": m}
            for m in RNN_METRICS for r in RADII[m]]


def knn_configs():
    return [{"graph_method": "knn", "k": k, "metric": m}
            for m in RNN_METRICS for k in K_VALUES]


def lsh_radius_configs():
    return [{"graph_method": "lsh_rnn", "radius": r, "metric": m, **LSH_DEFAULT[m]}
            for m in RNN_METRICS for r in RADII[m]]


def lsh_k_configs():
    return [{"graph_method": "lsh_knn", "k": k, "radius": LSH_RADIUS[m], "metric": m, **LSH_DEFAULT[m]}
            for m in RNN_METRICS for k in K_VALUES]


def lsh_and_or_configs(method="lsh_rnn"):
    k = {"k": KNN_K} if method == "lsh_knn" else {}
    return [{"graph_method": method, **k, "radius": LSH_RADIUS[m], "metric": m,
             "lsh_hashes": h, "lsh_tables": L}
            for m in RNN_METRICS for h in LSH_HASHES[m] for L in LSH_TABLES]


def scalability_configs(methods=("rnn", "lsh_rnn")):
    k = {"k": KNN_K} if "knn" in methods else {}
    return [{"n_samples": n, "graph_method": method, **k, "radius": LSH_RADIUS[m], "metric": m,
             **(LSH_DEFAULT[m] if method.startswith("lsh") else {})}
            for n in SAMPLE_SIZES for m in RNN_METRICS for method in methods]


def main_rnn():

    all_results = []

    run_rnn_experiment("rnn_radius", rnn_configs(), all_results)
    run_rnn_experiment("lsh_radius", lsh_radius_configs(), all_results)
    run_rnn_experiment("lsh_and_or", lsh_and_or_configs(), all_results)
    run_rnn_experiment("sample_scalability", scalability_configs(), all_results)

    print(f"\nResults saved to: {save_results(all_results, RNN_RESULTS_FILE)}")


def main_knn():

    all_results = []
    settings = {"results_file": KNN_RESULTS_FILE, "spectral_max_samples": KNN_SPECTRAL_MAX_SAMPLES}

    run_rnn_experiment("knn_k", knn_configs(), all_results, **settings)
    run_rnn_experiment("lsh_knn_k", lsh_k_configs(), all_results, **settings)
    run_rnn_experiment("lsh_knn_and_or", lsh_and_or_configs("lsh_knn"), all_results, **settings)
    run_rnn_experiment("knn_sample_scalability", scalability_configs(("knn", "lsh_knn")), all_results, **settings)

    print(f"\nResults saved to: {save_results(all_results, KNN_RESULTS_FILE)}")


# ==================== Large-scale rNN and kNN on up to 8.1M images ====================

LARGE_METRICS = ["euclidean", "cosine"]
GRAPH_METHODS = ["rnn", "lsh_rnn"]
KNN_METHODS = ["knn", "lsh_knn"]
LARGE_ALGORITHMS = ["spectral_lcc", "louvain"]

SMALL_SIZES = [50_000, 100_000, 250_000]
LARGE_SIZES = [500_000, 1_000_000, 2_000_000, 4_000_000, 8_100_000]
LARGE_COMBINATIONS = [("euclidean", "lsh_rnn", "louvain"), ("cosine", "lsh_rnn", "louvain")]

N_COMPONENTS = 50
TARGET_DEGREE = 20
N_QUERIES = 1000
LSH_TARGET_RECALL = 0.9
LARGE_N_CLUSTERS = 10
SEED = 42
LOUVAIN_BYTES_PER_EDGE = 200

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "Data" / "Raw"
FEATURES = ROOT / "Data" / "Processed" / f"mnist8m_pca{N_COMPONENTS}.npy"
LABELS = ROOT / "Data" / "Processed" / "mnist8m_labels.npy"
LARGE_RESULTS_FILE = "large_benchmark.csv"
KNN_LARGE_RESULTS_FILE = "knn_large_benchmark.csv"
KNN_LARGE_SPECTRAL_MAX_SAMPLES = 50_000   # a kNN graph is connected, so spectral uses all n points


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


def knn_query_recall(graph, X, metric, k):
    """Fraction of the true k nearest neighbors of N_QUERIES query points found by the graph."""
    queries = np.sort(np.random.default_rng(SEED).choice(len(X), min(N_QUERIES, len(X)), replace=False))
    Xp = prepare(X, metric)
    _, neighbors = NearestNeighbors(n_neighbors=k + 1, algorithm="brute").fit(Xp).kneighbors(Xp[queries])
    found = [np.count_nonzero(np.asarray(graph[q, [j for j in row if j != q][:k]].todense()))
             for q, row in zip(queries, neighbors)]
    return float(np.sum(found) / (len(queries) * k))


# -------------------- Experiment --------------------

def plan(metric, n, knn=False):
    if knn:
        algorithms = [a for a in LARGE_ALGORITHMS if not (
            a.startswith("spectral") and KNN_LARGE_SPECTRAL_MAX_SAMPLES and n > KNN_LARGE_SPECTRAL_MAX_SAMPLES)]
        return {method: algorithms for method in KNN_METHODS} if n in SMALL_SIZES else {}
    if n in SMALL_SIZES:
        return {method: LARGE_ALGORITHMS for method in GRAPH_METHODS}
    todo = {}
    for m, method, algorithm in LARGE_COMBINATIONS:
        if m == metric:
            todo.setdefault(method, []).append(algorithm)
    return todo


def main_large(knn=False):
    prepare_features()

    path = ROOT / "results" / (KNN_LARGE_RESULTS_FILE if knn else LARGE_RESULTS_FILE)
    rows = list(csv.DictReader(path.open())) if path.exists() else []
    done = {(r["samples"], r["metric"], r["graph_method"], r["algorithm"]) for r in rows if r.get("step") == "cluster"}
    failed = {(r["metric"], r["graph_method"], r["algorithm"]) for r in rows
              if r.get("step") == "cluster" and r["status"] not in ("ok",) and not r["status"].startswith("skipped")}

    n_total = len(np.load(LABELS, mmap_mode="r"))
    order = [(m, n) for n in SMALL_SIZES for m in LARGE_METRICS] + [(m, n) for n in LARGE_SIZES for m in LARGE_METRICS]

    for metric, n in order:
        if n > n_total:
            continue

        todo = {method: [a for a in algorithms
                         if (str(n), metric, method, a) not in done and (metric, method, a) not in failed]
                for method, algorithms in plan(metric, n, knn).items()}
        todo = {method: algorithms for method, algorithms in todo.items() if algorithms}
        if not todo:
            continue

        X, y = load_features(n)
        start = time.perf_counter()
        radius, near_a, near_b = estimate_radius(X, metric)
        if knn:
            # LSH kNN hashes the unit-length rows with Euclidean LSH (see build_graph_rnn).
            k, L = tune_lsh(prepare(X, metric), chord(radius, metric), "euclidean", near_a, near_b)
        else:
            k, L = tune_lsh(X, radius, metric, near_a, near_b)
        print(f"\n=== {metric} n={n:,}: r={radius:.4f}, LSH k={k} L={L} "
              f"({time.perf_counter() - start:.0f}s)", flush=True)

        for m_index, (method, algorithms) in enumerate(todo.items()):

            is_lsh = method.startswith("lsh")
            base = {"experiment": "knn_large_scalability" if knn else "large_scalability", "step": "cluster",
                    "samples": n, "metric": metric, "graph_method": method, "dimensions": N_COMPONENTS,
                    "target_degree": TARGET_DEGREE,
                    **({"k": TARGET_DEGREE} if knn else {"radius": radius}),
                    "seed": SEED, "weighted": True,
                    "lsh_hashes": k if is_lsh else None,
                    "lsh_tables": L if is_lsh else None}

            (graph, info), t, peak, _ = measure(build_graph_rnn, X, method, k=TARGET_DEGREE, radius=radius,
                                                weighted=True, metric=metric,
                                                lsh_hashes=k, lsh_tables=L, seed=SEED)
            if knn:
                recall = knn_query_recall(graph, X, metric, TARGET_DEGREE)
            else:
                recall = float(np.mean(np.asarray(graph[near_a, near_b]).ravel() > 0))
            if m_index == len(todo) - 1:
                X = None

            degrees = np.diff(graph.indptr)
            base.update({
                "graph_time": t, "graph_peak_memory_mib": peak, "edges": graph.nnz // 2,
                "average_degree": degrees.mean(), "isolated_fraction": np.mean(degrees == 0),
                "connected_components": connected_components(graph, directed=False, return_labels=False),
                "edge_recall": recall,
                **info,
            })
            print(f"    {method}: graph {t:.0f}s, {graph.nnz // 2:,} edges, "
                  f"recall {base['edge_recall']:.3f}", flush=True)

            for a_index, algorithm in enumerate(algorithms):
                row = {**base, "algorithm": algorithm}
                try:
                    if algorithm == "spectral_lcc":
                        clusters, t, peak, _ = measure(spectral_largest_component, graph, LARGE_N_CLUSTERS, SEED)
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
                save_results(rows, path.name)

            graph = None
            gc.collect()


    print(f"\nResults: {path}")


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "benchmark"
    {"benchmark": main, "rnn": main_rnn, "large": main_large,
     "knn": main_knn, "knn_large": lambda: main_large(knn=True)}[mode]()
