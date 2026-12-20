from src.pipeline import run_pipeline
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
            f"search={graph_config.get('search', 'exact')} | "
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

    # Two graph rules, each with exact and approximate neighbor search.
    lsh_options = {
        "bucket_width": 5.0,
        "n_hashes": 3,
        "n_tables": 12,
        "lsh_seed": 42
    }

    knn_config = {"graph_method": "knn", "k": 20, "radius": None}
    rnn_config = {"graph_method": "rnn", "k": None, "radius": 7.0}
    graph_configs = [
        {**config, "search": search,
         **(lsh_options if search == "lsh" else {})}
        for config in (knn_config, rnn_config)
        for search in ("exact", "lsh")
    ]

    algorithms = [
        "spectral",
        "louvain",
        "label_propagation",
        "mst"
    ]

    knn_config = graph_configs[0]  # Exact baseline for dimension and weight experiments.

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

        weight_algorithms = [
            "spectral",
            "louvain",
            "label_propagation"
        ]

        for weighted in [False, True]:

            run_experiment(
                experiment="weight_comparison",
                n_samples=5000,
                n_features=784,
                graph_config=knn_config,
                weighted=weighted,
                algorithms=weight_algorithms,
                seeds=seeds,
                all_results=all_results
            )

    # -------------------- Save results --------------------

    output_path = save_results(all_results)

    print(f"\nTotal results: {len(all_results)}")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()