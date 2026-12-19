
from src.pipeline import run_pipeline
from src.plot import save_results


def main():

    sample_sizes = [1000]
    all_results = []

    graph_configs = [
        {
            "graph_method": "knn",
            "k": 20,
            "radius": None
        },
        {
            "graph_method": "mutual_knn",
            "k": 50,
            "radius": None
        },
        {
            "graph_method": "rnn",
            "k": None,
            "radius": 7.0
        }
    ]

    algorithms = [
        "spectral",
        "louvain",
        "label_propagation",
        "mst"
    ]

    for n_samples in sample_sizes:

        for graph_config in graph_configs:

            results = run_pipeline(
                n_samples=n_samples,
                n_clusters=10,
                weighted=True,
                seed=42,
                algorithms=algorithms,
                **graph_config
            )

            # Collect results from the current pipeline
            all_results.extend(results)

            for result in results:

                print(
                    f"\n--- {result['graph_method']} + "
                    f"{result['algorithm']} ---"
                )

                for name, value in result.items():
                    print(f"{name}: {value}")

    # Save all results after completing every experiment
    output_path = save_results(all_results)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
