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
            f"search={graph_config['search']} | "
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

    sample_sizes = [1000, 5000]

    feature_sizes = [50, 200, 400, 784]

    # -------------------- LSH settings --------------------

    lsh_options = {
        "bucket_width": 5.0,
        "n_hashes": 3,
        "n_tables": 12,
        "lsh_seed": 42
    }

    # -------------------- Graph configurations --------------------

    graph_configs = [
        {
            "graph_method": "knn",
            "search": "exact",
            "k": 20,
            "radius": None
        },
        {
            "graph_method": "knn",
            "search": "lsh",
            "k": 20,
            "radius": None,
            **lsh_options
        },
        {
            "graph_method": "rnn",
            "search": "exact",
            "k": None,
            "radius": 7.0
        },
        {
            "graph_method": "rnn",
            "search": "lsh",
            "k": None,
            "radius": 7.0,
            **lsh_options
        }
    ]

    # -------------------- Clustering algorithms --------------------

    algorithms = [
        "spectral",
        "louvain"
    ]

    # Exact kNN baseline
    knn_config = graph_configs[0]

    # Enable or disable individual experiments
    run_sample_scalability = True
    run_dimension_scalability = True
    run_weight_comparison = True

    # -------------------- Experiment 1 --------------------
    # Sample size scalability
    # Compare exact and LSH search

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
    # Fixed number of samples, varying dimensions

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

    if all_results:

        output_path = save_results(all_results)

        print(f"\nTotal results: {len(all_results)}")
        print(f"Results saved to: {output_path}")

    else:

        print("No experiments were executed.")


if __name__ == "__main__":
    main()