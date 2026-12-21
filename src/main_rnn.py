from src.pipeline_rnn import run_pipeline
from src.plot import save_results

RESULTS_FILE = "rnn_benchmark.csv"

SEEDS = [42]
ALGORITHMS = ["louvain", "spectral_lcc"]
METRICS = ["euclidean", "cosine"]

N_SAMPLES = 10000
N_FEATURES = 784
N_CLUSTERS = 10

RADII = {"euclidean": [5.5, 6.0, 6.5], "cosine": [0.15, 0.20, 0.25]}
LSH_DEFAULT = {"euclidean": {"lsh_hashes": 4, "lsh_tables": 10},
               "cosine": {"lsh_hashes": 8, "lsh_tables": 10}}

LSH_RADIUS = {"euclidean": 6.5, "cosine": 0.20}
LSH_HASHES = {"euclidean": [2, 4, 8], "cosine": [4, 8, 16]}
LSH_TABLES = [5, 10, 20]

SAMPLE_SIZES = [5000, 10000, 25000, 50000]
SPECTRAL_MAX_SAMPLES = None   # e.g. 25000 to run only Louvain above it


def run_experiment(experiment, configs, all_results):

    for config in configs:
        for seed in SEEDS:

            n = config.get("n_samples", N_SAMPLES)
            algorithms = ALGORITHMS
            if SPECTRAL_MAX_SAMPLES and n > SPECTRAL_MAX_SAMPLES:
                algorithms = [a for a in ALGORITHMS if not a.startswith("spectral")]

            settings = {"n_samples": N_SAMPLES, "n_features": N_FEATURES, "n_clusters": N_CLUSTERS,
                        "k": None, "algorithms": algorithms, "weighted": True, "seed": seed, **config}

            print(f"\n--- {experiment} | " + " | ".join(
                f"{key}={value}" for key, value in config.items()) + f" | seed={seed} ---")

            results = run_pipeline(**settings)

            for result in results:
                result["experiment"] = experiment
                print(f"{result['algorithm']:>12}: {result.get('status')} "
                      f"AMI={result.get('ami', float('nan')):.3f} "
                      f"clusters={result.get('clusters_found')} edges={result['edges']} "
                      f"graph={result['graph_time']:.2f}s "
                      f"cluster={result.get('clustering_time', float('nan')):.2f}s"
                      + (f" recall={result['edge_recall']:.3f}" if "edge_recall" in result else ""))

            all_results.extend(results)
            save_results(all_results, RESULTS_FILE)


def rnn_configs():
    return [{"graph_method": "rnn", "radius": r, "metric": m}
            for m in METRICS for r in RADII[m]]


def lsh_radius_configs():
    return [{"graph_method": "lsh_rnn", "radius": r, "metric": m, **LSH_DEFAULT[m]}
            for m in METRICS for r in RADII[m]]


def lsh_and_or_configs():
    return [{"graph_method": "lsh_rnn", "radius": LSH_RADIUS[m], "metric": m,
             "lsh_hashes": k, "lsh_tables": L}
            for m in METRICS for k in LSH_HASHES[m] for L in LSH_TABLES]


def scalability_configs():
    return [{"n_samples": n, "graph_method": method, "radius": LSH_RADIUS[m], "metric": m,
             **(LSH_DEFAULT[m] if method == "lsh_rnn" else {})}
            for n in SAMPLE_SIZES for m in METRICS for method in ("rnn", "lsh_rnn")]


def main():

    all_results = []

    run_experiment("rnn_radius", rnn_configs(), all_results)
    run_experiment("lsh_radius", lsh_radius_configs(), all_results)
    run_experiment("lsh_and_or", lsh_and_or_configs(), all_results)
    run_experiment("sample_scalability", scalability_configs(), all_results)

    print(f"\nResults saved to: {save_results(all_results, RESULTS_FILE)}")


if __name__ == "__main__":
    main()
